//! HTTP handlers for proxy endpoints

use super::non_streaming::handle_non_streaming;
use super::request_id::{self, RequestId};
use super::responses_convert::{convert_chat_sse_to_responses_sse, fetch_upstream_model_info};
use super::state::ProxyState;
use super::streaming::handle_streaming;
use super::url::build_backend_url_for_endpoint;
use crate::config::Config;
use crate::convert::{convert_chat_to_responses, convert_responses_to_chat};
use crate::stats::{RequestMetrics, StatsWriter};
use crate::token_counter::count_prompt_tokens;
use crate::types::*;
use axum::{
    Json,
    body::Body,
    extract::{Extension, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::json;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

// =============================================================================
// Main Axum Handler
// =============================================================================

/// Main Axum handler for POST /v1/chat/completions
pub async fn proxy_handler(
    State(state): State<Arc<ProxyState>>,
    request_id_ext: Option<Extension<RequestId>>,
    bytes: Bytes,
) -> impl IntoResponse {
    let request_id = request_id::or_generate(request_id_ext);
    let request_id = request_id.as_str();
    tracing::info!(request_id = %request_id, "Inbound chat completions request");

    if bytes.len() > 100 * 1024 * 1024 {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(json!({ "error": "Request too large, maximum 100MB allowed" })),
        )
            .into_response();
    }

    let req: OpenAIChatRequest = match serde_json::from_slice(&bytes) {
        Ok(r) => r,
        Err(e) => {
            let body_snippet = String::from_utf8_lossy(&bytes[..std::cmp::min(500, bytes.len())]);
            tracing::warn!(
                error = %e,
                body_len = bytes.len(),
                body_snippet = %body_snippet,
                "Failed to parse Chat Completions request body"
            );
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("Invalid request body: {}", e) })),
            )
                .into_response();
        }
    };

    tracing::trace!(
        model = %req.model,
        stream = ?req.stream,
        messages_count = %req.messages.len(),
        request_body = %String::from_utf8_lossy(&bytes),
        "Incoming request"
    );

    let config = state.config.load();
    let model = req.model.clone();
    let is_streaming = req.stream.unwrap_or(false);

    let candidates = config.ordered_candidates_for_model(&model);
    let Some(first) = candidates.first() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("No backend route configured for model: {}", model) })),
        )
            .into_response();
    };

    tracing::info!(
        model = %model,
        provider_type = ?first.provider_type,
        upstream = %first.upstream_label(),
        weight = first.weight,
        candidates = candidates.len(),
        "Routed request to weighted upstream"
    );

    // Parameters this provider cannot express are reported rather than silently
    // discarded; computed from the first candidate, which is what routing chose
    // for the first attempt. A failover to a differently-typed upstream would
    // change the answer, but the header still tells the caller that *something*
    // was lost, which is the point.
    let dropped = super::dropped_params::dropped_params_owned(&req, first.provider_type);
    let dropped_header = super::dropped_params::report_header(&dropped);
    if let Some((_, value)) = dropped_header.as_ref() {
        tracing::debug!(
            model = %model,
            provider = ?first.provider_type,
            dropped = %value,
            "Request carries parameters this provider cannot honour"
        );
    }

    let mut response = if is_streaming {
        // Both paths fail over across the model's other upstreams themselves.
        match handle_streaming(&state, req, &model, Some(request_id)).await {
            Ok(response) => response.into_response(),
            Err(failure) => super::failover::failure_response(failure).into_response(),
        }
    } else {
        // Non-streaming fails over across the model's other upstreams itself.
        match handle_non_streaming(&state, req, &model, Some(request_id)).await {
            Ok(response) => (StatusCode::OK, Json(response)).into_response(),
            Err(failure) => super::failover::failure_response(failure).into_response(),
        }
    };

    if let Some((name, value)) = dropped_header
        && let (Ok(name), Ok(value)) = (
            axum::http::HeaderName::try_from(name),
            axum::http::HeaderValue::try_from(value),
        )
    {
        response.headers_mut().insert(name, value);
    }

    response
}

// =============================================================================
// Responses API Handler
// =============================================================================

/// Axum handler for POST /v1/responses - OpenAI Responses API endpoint
pub async fn responses_handler(
    State(state): State<Arc<ProxyState>>,
    request_id_ext: Option<Extension<RequestId>>,
    bytes: Bytes,
) -> impl IntoResponse {
    let request_id = request_id::or_generate(request_id_ext);
    let request_id = request_id.as_str();
    tracing::info!(request_id = %request_id, "Inbound Responses API request");

    if bytes.len() > 100 * 1024 * 1024 {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(json!({ "error": "Request too large, maximum 100MB allowed" })),
        )
            .into_response();
    }

    let req: ResponsesRequest = match serde_json::from_slice(&bytes) {
        Ok(r) => r,
        Err(e) => {
            let body_snippet = String::from_utf8_lossy(&bytes[..std::cmp::min(500, bytes.len())]);
            tracing::warn!(
                error = %e,
                body_len = bytes.len(),
                body_snippet = %body_snippet,
                "Failed to parse Responses API request body"
            );
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("Invalid request body: {}", e) })),
            )
                .into_response();
        }
    };

    tracing::trace!(
        model = %req.model,
        stream = ?req.stream,
        input_type = ?req.input.as_ref().map(|i| match i {
            ResponseInput::String(_) => "string",
            ResponseInput::Messages(_) => "messages",
            ResponseInput::Raw(_) => "raw",
        }),
        "Incoming Responses API request"
    );

    let config = state.config.load();
    let model = req.model.clone();
    tracing::debug!(
        model = %model,
        bytes_len = bytes.len(),
        "Looking up backend route for model"
    );

    let Some(route) = config.pick_backend_for_model(&model) else {
        tracing::error!(
            model = %model,
            available_models = ?config.routes.iter().map(|r| &r.model_name).collect::<Vec<_>>(),
            "No backend route found for model"
        );
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("No backend route configured for model: {}", model) })),
        )
            .into_response();
    };

    tracing::info!(
        model = %model,
        provider_type = ?route.provider_type,
        upstream = %route.upstream_label(),
        weight = route.weight,
        "Routed request to weighted upstream"
    );

    tracing::debug!(
        model = %model,
        provider_type = ?route.provider_type,
        base_url = ?route.base_url,
        url = ?route.url,
        "Found route for model"
    );

    let use_native_responses = route.use_native_responses;
    let is_streaming = req.stream.unwrap_or(false);

    tracing::debug!(
        use_native_responses = %use_native_responses,
        is_streaming = %is_streaming,
        "About to check use_native_responses branch"
    );

    if use_native_responses {
        tracing::debug!("Taking use_native_responses=TRUE branch");
        let backend_url = match build_backend_url_for_endpoint(route, &model, true, is_streaming) {
            Ok(url) => url,
            Err(e) => {
                tracing::warn!(model = %model, error = %e, "Failed to build backend URL for responses API");
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": e.to_string() })),
                )
                    .into_response();
            }
        };

        let upstream_model = route.upstream_model();
        let body_str = String::from_utf8_lossy(&bytes);
        tracing::debug!(
            original_model = %model,
            upstream_model = %upstream_model,
            request_body = %body_str,
            "use_native_responses=TRUE: original request body"
        );

        let request_body = if model != upstream_model {
            match serde_json::from_slice::<serde_json::Value>(&bytes) {
                Ok(mut json) => {
                    json["model"] = serde_json::Value::String(upstream_model.to_string());
                    let replaced =
                        serde_json::to_string(&json).unwrap_or_else(|_| body_str.to_string());
                    tracing::debug!(replaced_body = %replaced, "use_native_responses=TRUE: model name replaced via JSON");
                    replaced
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed to parse request as JSON for model replacement: {}",
                        e
                    );
                    body_str.to_string()
                }
            }
        } else {
            body_str.to_string()
        };
        // Route-level reasoning_effort dialect mapping, applied to the raw JSON
        // so the native Responses passthrough honours the same per-route
        // override as the chat-completions paths.
        let request_body =
            crate::proxy::reasoning_override::apply_to_raw_json(&request_body, route);

        let request_builder = crate::proxy::auth_headers::apply_auth(
            state.client.post(&backend_url),
            route,
            Some(request_id),
        );
        let request_builder = request_builder.header("Content-Type", "application/json");

        // Estimates for statistics: the native passthrough branch used to record
        // nothing at all, so its traffic vanished from stats.jsonl. Skip the
        // work entirely when statistics are off — it is only ever used below.
        let stats_enabled = state.stats_writer.load().is_some();
        let prompt_tokens = if stats_enabled {
            count_prompt_tokens(&convert_responses_to_chat(&req)) as u32
        } else {
            0
        };
        let provider_label = format!("{:?}", route.provider_type).to_lowercase();
        let upstream_label = route.upstream_label().to_string();
        let stats_model = model.clone();
        let stats_request_id = request_id.to_string();

        if is_streaming {
            let response = request_builder.body(request_body.into_bytes()).send().await;

            tracing::debug!(
                backend_url = %backend_url,
                response = ?response.as_ref().map(|r| r.status().as_u16()),
                "use_native_responses=TRUE: backend response"
            );

            match response {
                Ok(resp) if resp.status().is_success() => {
                    let mut headers = HeaderMap::new();
                    headers.insert("Content-Type", "text/event-stream".parse().unwrap());
                    headers.insert("Cache-Control", "no-cache".parse().unwrap());
                    headers.insert("Connection", "keep-alive".parse().unwrap());

                    let upstream_stream = resp
                        .bytes_stream()
                        .map(|result| result.map_err(std::io::Error::other));
                    let instrumented = super::responses_convert::instrument_native_responses_sse(
                        upstream_stream,
                        state.clone(),
                        stats_model,
                        provider_label,
                        upstream_label,
                        prompt_tokens,
                        Some(stats_request_id),
                    );

                    (headers, Body::from_stream(instrumented)).into_response()
                }
                Ok(resp) => {
                    let status = resp.status();
                    let error_text = resp.text().await.unwrap_or_default();
                    tracing::warn!(
                        backend_url = %backend_url,
                        status = %status,
                        error_text = %error_text,
                        "use_native_responses=TRUE: backend returned error"
                    );
                    (status, Json(json!({ "error": error_text }))).into_response()
                }
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": format!("Backend request failed: {}", e) })),
                )
                    .into_response(),
            }
        } else {
            let response = request_builder.body(request_body.into_bytes()).send().await;
            let started = Instant::now();

            match response {
                Ok(resp) if resp.status().is_success() => {
                    match resp.json::<serde_json::Value>().await {
                        Ok(json_body) => {
                            // Native Responses non-streaming carries its own usage block.
                            let usage = json_body.get("usage");
                            let prompt_tokens = usage
                                .and_then(|u| u.get("input_tokens"))
                                .and_then(|v| v.as_u64())
                                .map(|v| v as u32)
                                .unwrap_or(prompt_tokens);
                            let completion_tokens = usage
                                .and_then(|u| u.get("output_tokens"))
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0) as u32;

                            if let Some(writer) = state.stats_writer.load().as_ref() {
                                let duration_ms = started.elapsed().as_millis() as u64;
                                let metric = RequestMetrics {
                                    model: stats_model.clone(),
                                    provider: provider_label.clone(),
                                    upstream: upstream_label.clone(),
                                    request_id: Some(stats_request_id.clone()),
                                    prompt_tokens: prompt_tokens as u64,
                                    completion_tokens: completion_tokens as u64,
                                    duration_ms,
                                    ttft_ms: None,
                                    tpot_ms: if completion_tokens > 0 {
                                        Some(duration_ms as f64 / completion_tokens as f64)
                                    } else {
                                        None
                                    },
                                    status: "success".to_string(),
                                    http_status: Some(200),
                                    attempt: 1,
                                };
                                if let Err(e) = writer.write_metric(metric).await {
                                    tracing::warn!(
                                        "Failed to write statistics for native Responses passthrough: {}",
                                        e
                                    );
                                }
                            }

                            (StatusCode::OK, Json(json_body)).into_response()
                        }
                        Err(e) => (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({ "error": format!("Failed to parse backend response: {}", e) }))
                        ).into_response(),
                    }
                }
                Ok(resp) => {
                    let status = resp.status();
                    let error_text = resp.text().await.unwrap_or_default();
                    tracing::warn!(
                        backend_url = %backend_url,
                        status = %status,
                        error_text = %error_text,
                        "use_native_responses=TRUE (non-streaming): backend returned error"
                    );
                    (status, Json(json!({ "error": error_text }))).into_response()
                }
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": format!("Backend request failed: {}", e) })),
                )
                    .into_response(),
            }
        }
    } else {
        tracing::debug!("Taking use_native_responses=FALSE branch");

        let chat_req = convert_responses_to_chat(&req);

        tracing::debug!(
            model = %chat_req.model,
            provider_type = ?route.provider_type,
            is_streaming = %is_streaming,
            message_count = chat_req.messages.len(),
            "Prepared chat request for the Responses API conversion path"
        );

        if is_streaming {
            tracing::debug!("Calling handle_streaming for Responses API");
            // The streaming layer picks its own upstream so it can fail over.
            match handle_streaming(&state, chat_req.clone(), &model, Some(request_id)).await {
                Ok(response) => {
                    let (parts, body) = response.into_parts();

                    let response_id = format!("resp_{}", std::process::id());
                    let created_at = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs() as i64)
                        .unwrap_or(0);
                    let model = chat_req.model.clone();
                    let prompt_tokens = count_prompt_tokens(&chat_req) as u32;

                    let transformed_stream = convert_chat_sse_to_responses_sse(
                        body,
                        response_id,
                        model,
                        created_at,
                        prompt_tokens,
                    );

                    let mut response = Response::new(Body::from_stream(transformed_stream));
                    *response.status_mut() = parts.status;
                    *response.headers_mut() = parts.headers;
                    tracing::debug!("Responses API streaming: returning transformed stream");
                    response.into_response()
                }
                Err(failure) => {
                    tracing::error!(
                        status = %failure.status_code(),
                        error = %failure.message(),
                        "handle_streaming failed for Responses API streaming"
                    );
                    super::failover::failure_response(failure).into_response()
                }
            }
        } else {
            match handle_non_streaming(&state, chat_req, &model, Some(request_id)).await {
                Ok(chat_resp) => {
                    let created_at = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs() as i64)
                        .unwrap_or(0);
                    let responses_resp = convert_chat_to_responses(&chat_resp, created_at);
                    (StatusCode::OK, Json(responses_resp)).into_response()
                }
                Err(failure) => {
                    tracing::error!(
                        error = %failure.message(),
                        "handle_non_streaming failed for Responses API"
                    );
                    super::failover::failure_response(failure).into_response()
                }
            }
        }
    }
}

// =============================================================================
// Models Handler
// =============================================================================

/// Axum handler for GET /v1/models - returns list of all enabled models
pub async fn models_handler(
    State(state): State<Arc<ProxyState>>,
    request_id_ext: Option<Extension<RequestId>>,
) -> impl IntoResponse {
    let request_id = request_id::or_generate(request_id_ext);
    // Serve from cache when fresh: listing models probes every upstream, and
    // clients poll this endpoint far more often than the list changes.
    {
        let cache = state.models_cache.lock().await;
        if let Some(cached) = super::models_cache::fresh(&cache) {
            tracing::debug!(entries = cached.data.len(), "Serving /v1/models from cache");
            return (StatusCode::OK, Json(cached)).into_response();
        }
    }

    let config = state.config.load();
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    // Deduplicate first: several routes may share a model_name (weighted
    // upstreams), and each distinct model needs exactly one probe.
    let mut seen_models = std::collections::HashSet::new();
    let unique_routes: Vec<&crate::config::RouteConfig> = config
        .routes
        .iter()
        .filter(|route| route.enabled)
        .filter(|route| seen_models.insert(route.model_name.clone()))
        .collect();

    // Probe in parallel: serially, a config with N models costs N round trips
    // end to end, which is what makes this endpoint slow in the first place.
    let probes = unique_routes.iter().map(|route| {
        let client = state.client.clone();
        let request_id = request_id.as_str();
        async move { fetch_upstream_model_info(&client, route, created, Some(request_id)).await }
    });
    let data = futures_util::future::join_all(probes).await;

    let response = OpenAIModelsListResponse {
        object: "list".to_string(),
        data,
    };

    let ttl = config
        .server
        .models_cache_ttl_secs
        .map(std::time::Duration::from_secs)
        .unwrap_or(super::models_cache::DEFAULT_TTL);
    if !ttl.is_zero() {
        let mut cache = state.models_cache.lock().await;
        *cache = Some(super::models_cache::CacheEntry::new(response.clone(), ttl));
    }

    (StatusCode::OK, Json(response)).into_response()
}

// =============================================================================
// Admin API Handlers
// =============================================================================

/// Handler for POST /v1/admin/reload-config
pub async fn reload_config_handler(State(state): State<Arc<ProxyState>>) -> impl IntoResponse {
    let new_config = match Config::load_and_validate(&state.config_path) {
        Ok(cfg) => cfg,
        Err(e) => {
            tracing::error!("Failed to reload configuration: {}", e);
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "status": "error",
                    "message": format!("Failed to reload configuration: {}", e)
                })),
            )
                .into_response();
        }
    };

    let current_config = state.config.load();

    if new_config.statistics.enabled != current_config.statistics.enabled {
        if new_config.statistics.enabled {
            match StatsWriter::new(&new_config.statistics).await {
                Ok(new_stats_writer) => {
                    new_stats_writer.start_aggregation_task();
                    state.stats_writer.store(Arc::new(Some(new_stats_writer)));
                    tracing::info!("Statistics enabled during config reload");
                }
                Err(e) => {
                    tracing::warn!("Failed to initialize statistics writer: {}", e);
                }
            }
        } else {
            state.stats_writer.store(Arc::new(None));
            tracing::info!("Statistics disabled during config reload");
        }
    }

    let mut warnings = Vec::new();
    let mut restart_required = Vec::new();
    if new_config.server.port != current_config.server.port {
        warnings.push("Server port change requires server restart to take effect".to_string());
        restart_required.push("server.port");
    }
    if new_config.server.host != current_config.server.host {
        warnings.push("Server host change requires server restart to take effect".to_string());
        restart_required.push("server.host");
    }
    if new_config.logging != current_config.logging {
        warnings.push(
            "Logging configuration changes require server restart to take effect".to_string(),
        );
        restart_required.push("logging");
    }
    if new_config.statistics.stats_file != current_config.statistics.stats_file
        || new_config.statistics.aggregation_interval_secs
            != current_config.statistics.aggregation_interval_secs
    {
        warnings
            .push("Statistics config changes require server restart to take effect.".to_string());
        restart_required.push("statistics");
    }
    if new_config.server.proxy != current_config.server.proxy {
        warnings
            .push("Proxy configuration changes require server restart to take effect".to_string());
        restart_required.push("server.proxy");
    }

    // Check for HTTP forward proxy config changes that need restart
    match (
        &current_config.http_forward_proxy,
        &new_config.http_forward_proxy,
    ) {
        (None, None) => {}
        (Some(old), Some(new))
            if old.enabled != new.enabled || old.port != new.port || old.host != new.host =>
        {
            warnings.push(
                "HTTP forward proxy configuration (host/port/enabled) changed. \
                Server restart required for changes to take effect."
                    .to_string(),
            );
        }
        (Some(_), Some(_)) => {}
        (None, Some(new)) if new.enabled => {
            warnings.push(
                "HTTP forward proxy was enabled in configuration. \
                Server restart required to start the proxy server."
                    .to_string(),
            );
        }
        (None, Some(_)) => {}
        (Some(old), None) if old.enabled => {
            warnings.push(
                "HTTP forward proxy was disabled in configuration. \
                Server restart required to stop the proxy server."
                    .to_string(),
            );
        }
        (Some(_), None) => {}
    }

    state.config.store(Arc::new(new_config));
    // The model list is derived from the config, so a reload invalidates it.
    *state.models_cache.lock().await = None;
    tracing::info!("Configuration reloaded successfully");

    if !restart_required.is_empty() {
        tracing::warn!(
            "Restart required for these config changes to take effect: {}",
            restart_required.join(", ")
        );
    }

    (
        StatusCode::OK,
        Json(json!({
            "status": "success",
            "message": "Configuration reloaded successfully",
            "warnings": warnings,
            "restart_required": restart_required
        })),
    )
        .into_response()
}

/// Handler for GET /v1/admin/config - returns current configuration (sensitive fields masked)
pub async fn get_config_handler(State(state): State<Arc<ProxyState>>) -> impl IntoResponse {
    let config = state.config.load();

    // Group routes by model_name: each model lists its weighted upstreams
    let mut routes: Vec<serde_json::Value> = Vec::new();
    let mut model_index: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for route in &config.routes {
        let upstream = json!({
            "provider_type": format!("{:?}", route.provider_type).to_lowercase(),
            "upstream": route.upstream_label(),
            "weight": route.weight,
            "enabled": route.enabled
        });
        if let Some(&idx) = model_index.get(route.model_name.as_str()) {
            routes[idx]["upstreams"]
                .as_array_mut()
                .expect("upstreams must be an array")
                .push(upstream);
        } else {
            model_index.insert(route.model_name.as_str(), routes.len());
            routes.push(json!({
                "model_name": route.model_name,
                "upstreams": [upstream]
            }));
        }
    }

    let response = json!({
        "server": {
            "host": config.server.host,
            "port": config.server.port,
            "auth_enabled": config.server.auth_token.is_some()
        },
        "logging": {
            "level": config.logging.level,
            "console_enabled": config.logging.console,
            "file_enabled": config.logging.file.as_ref().map(|f| f.enabled).unwrap_or(false)
        },
        "statistics": {
            "enabled": config.statistics.enabled
        },
        "routes": routes,
        // Which config sections ignore reloads and need a restart to apply.
        // Lets external automation decide whether a reload was enough or a
        // restart is due (ROADMAP §4.5).
        "restart_required_sections": [
            "server.host",
            "server.port",
            "logging",
            "server.proxy",
            "http_forward_proxy",
            "statistics.stats_file",
            "statistics.aggregation_interval_secs"
        ],
        "metadata": {
            "version": config.version,
            "loaded_at": config.loaded_at.to_rfc3339()
        }
    });

    (StatusCode::OK, Json(response)).into_response()
}
