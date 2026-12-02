//! OpenAI-shaped passthrough endpoints (ROADMAP §3.6)
//!
//! Three endpoints RAG pipelines, legacy SDKs and voice tools need, forwarded
//! per route **without format conversion**:
//!
//! - `POST /v1/embeddings`
//! - `POST /v1/completions` (legacy completions)
//! - `POST /v1/audio/transcriptions` (multipart upload)
//!
//! The client's body reaches the upstream byte-for-byte except for the `model`
//! field, which is rewritten to the route's `upstream_model` alias exactly as
//! the chat pipeline does. Only providers speaking the OpenAI wire format can
//! serve them — an anthropic/gemini/ollama route has no passthrough form, and
//! the proxy answers 422 naming that limit instead of delivering the upstream
//! a body it would reject. Upstream errors are likewise forwarded verbatim
//! (status and body), so SDKs see the provider's own error shape.
//!
//! Every served request lands in statistics like any other endpoint: tokens
//! come from the upstream's `usage` when it reports one, with a local estimate
//! as the fallback for request-side tokens.

use super::failover::{AttemptFailure, AttemptResult, candidates, with_failover};
use super::state::ProxyState;
use super::url::PassthroughEndpoint;
use crate::config::RouteConfig;
use crate::proxy::auth_headers::apply_auth;
use crate::stats::RequestMetrics;
use axum::{
    Json,
    body::Body,
    extract::{Extension, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use serde_json::json;
use std::sync::Arc;
use std::time::Instant;

// =============================================================================
// Shared JSON passthrough (embeddings, completions)
// =============================================================================

/// Shared handler for the JSON passthrough endpoints.
///
/// The route is picked from the body's `model` field, and the body — with the
/// model name rewritten to the route's `upstream_model` — is forwarded as-is.
/// `count_prompt` estimates request-side tokens for statistics when the
/// upstream reports no usage of its own.
async fn handle_json_passthrough(
    state: &ProxyState,
    request_id: Option<&str>,
    body: &[u8],
    endpoint: PassthroughEndpoint,
    count_prompt: impl Fn(&serde_json::Value) -> u64,
) -> Response {
    let parsed: serde_json::Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("Invalid JSON body: {}", e) })),
            )
                .into_response();
        }
    };

    let model = parsed
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or_default()
        .to_string();
    if model.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": format!("Request body must include a \"model\" string for {}", endpoint.label())
            })),
        )
            .into_response();
    }

    let config = state.config.load();
    let route_list = candidates(&config, &model);
    if route_list.is_empty() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("No backend route configured for model: {}", model) })),
        )
            .into_response();
    }

    let retry = config.retry_config();
    let prompt_hint = count_prompt(&parsed);

    let result = with_failover(state, &model, &route_list, &retry, |route| {
        let body = body.to_vec();
        async move {
            if !endpoint.supports(route.provider_type) {
                return Err(AttemptFailure::Rejected(format!(
                    "{}: provider '{}' has no OpenAI passthrough form (no format conversion)",
                    endpoint.label(),
                    format!("{:?}", route.provider_type).to_lowercase()
                )));
            }
            let Some(backend_url) = endpoint.upstream_url(&route) else {
                return Err(AttemptFailure::Rejected(format!(
                    "{}: route for model '{}' has no base_url; a chat-only `url` cannot serve {}",
                    endpoint.label(),
                    route.model_name,
                    endpoint.label()
                )));
            };

            let upstream_model = route.upstream_model().to_string();
            let body = rewrite_model(&body, &upstream_model)?;
            attempt_json_passthrough(
                state,
                body,
                endpoint,
                &route,
                &backend_url,
                prompt_hint,
                request_id,
            )
            .await
        }
    })
    .await;

    match result {
        Ok(response) => response,
        Err(failure) => super::failover::failure_response(failure).into_response(),
    }
}

/// Replace the body's `model` with the route's upstream alias; everything
/// else — including fields this proxy has never heard of — is kept as sent.
fn rewrite_model(body: &[u8], upstream_model: &str) -> AttemptResult<Vec<u8>> {
    let mut value: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| AttemptFailure::Rejected(format!("Invalid JSON body: {}", e)))?;
    let Some(object) = value.as_object_mut() else {
        return Err(AttemptFailure::Rejected(
            "Request body must be a JSON object".to_string(),
        ));
    };
    object.insert(
        "model".to_string(),
        serde_json::Value::String(upstream_model.to_string()),
    );
    serde_json::to_vec(&value)
        .map_err(|e| AttemptFailure::Malformed(format!("Failed to serialize request body: {}", e)))
}

/// One upstream attempt for a JSON passthrough endpoint.
async fn attempt_json_passthrough(
    state: &ProxyState,
    body: Vec<u8>,
    endpoint: PassthroughEndpoint,
    route: &RouteConfig,
    backend_url: &str,
    prompt_hint: u64,
    request_id: Option<&str>,
) -> AttemptResult<Response> {
    let start = Instant::now();
    let provider = format!("{:?}", route.provider_type).to_lowercase();
    let upstream = route.upstream_label().to_string();

    let request_builder = apply_auth(state.client.post(backend_url), route, request_id)
        .header("Content-Type", "application/json");

    let response = request_builder
        .body(body)
        .send()
        .await
        .map_err(|e| AttemptFailure::Transport(format!("Backend request failed: {}", e)))?;

    let status = response.status();
    if !status.is_success() {
        // Forward the upstream's error body untouched: every field of an
        // OpenAI-shaped error (type, code, param) may matter to the client,
        // and the failover layer decides whether the next upstream is worth
        // trying based on the status alone.
        let error_text = response.text().await.unwrap_or_default();
        tracing::warn!(
            endpoint = %endpoint.label(),
            upstream = %upstream,
            status = %status,
            error = %error_text,
            "Passthrough upstream returned an error"
        );
        return Err(AttemptFailure::Status(status.as_u16(), error_text));
    }

    let payload = response
        .bytes()
        .await
        .map_err(|e| AttemptFailure::Malformed(format!("Failed to read upstream body: {}", e)))?;
    let duration_ms = start.elapsed().as_millis() as u64;

    // Upstream usage wins when present (whisper-style verbose_json and the
    // newer transcribe usage blocks); otherwise fall back to the estimate.
    let usage: (u64, u64) = serde_json::from_slice::<serde_json::Value>(&payload)
        .ok()
        .and_then(|v| {
            let usage = v.get("usage")?;
            let prompt = usage
                .get("prompt_tokens")
                .or_else(|| usage.get("input_tokens"))
                .and_then(|t| t.as_u64())
                .unwrap_or(0);
            let completion = usage
                .get("completion_tokens")
                .and_then(|t| t.as_u64())
                .unwrap_or(0);
            Some((prompt, completion))
        })
        .map(|(p, c)| (if p == 0 { prompt_hint } else { p }, c))
        .unwrap_or((prompt_hint, 0));

    write_passthrough_metric(
        state,
        endpoint.label(),
        &provider,
        &upstream,
        usage.0,
        usage.1,
        duration_ms,
        request_id,
    )
    .await;

    tracing::info!(
        endpoint = %endpoint.label(),
        provider = %provider,
        upstream = %upstream,
        prompt_tokens = usage.0,
        completion_tokens = usage.1,
        duration_ms = %duration_ms,
        "Completed passthrough request"
    );

    let mut headers = HeaderMap::new();
    headers.insert("content-type", "application/json".parse().unwrap());
    let mut response = (StatusCode::OK, payload).into_response();
    *response.headers_mut() = headers;
    Ok(response)
}

/// Record one metric for a passthrough request, mirroring what the chat paths
/// write. A no-op when statistics are disabled.
#[allow(clippy::too_many_arguments)]
async fn write_passthrough_metric(
    state: &ProxyState,
    model: &str,
    provider: &str,
    upstream: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
    duration_ms: u64,
    request_id: Option<&str>,
) {
    let writer = state.stats_writer.load();
    let Some(writer) = writer.as_ref() else {
        return;
    };
    let metric = RequestMetrics {
        model: model.to_string(),
        provider: provider.to_string(),
        upstream: upstream.to_string(),
        request_id: request_id.map(|s| s.to_string()),
        prompt_tokens,
        completion_tokens,
        duration_ms,
        ttft_ms: None,
        tpot_ms: None,
        status: "success".to_string(),
        http_status: Some(200),
        attempt: 1,
    };
    if let Err(e) = writer.write_metric(metric).await {
        tracing::warn!("Failed to write statistics for passthrough request: {}", e);
    }
}

// =============================================================================
// Handlers
// =============================================================================

/// Axum handler for POST /v1/embeddings — RAG/tooling workhorse, pure passthrough.
pub async fn embeddings_handler(
    State(state): State<Arc<ProxyState>>,
    request_id_ext: Option<Extension<crate::proxy::request_id::RequestId>>,
    bytes: Bytes,
) -> Response {
    let request_id = crate::proxy::request_id::or_generate(request_id_ext);
    handle_json_passthrough(
        &state,
        Some(&request_id),
        &bytes,
        PassthroughEndpoint::Embeddings,
        count_json_prompt,
    )
    .await
}

/// Axum handler for POST /v1/completions — legacy SDK compatibility, pure passthrough.
pub async fn completions_handler(
    State(state): State<Arc<ProxyState>>,
    request_id_ext: Option<Extension<crate::proxy::request_id::RequestId>>,
    bytes: Bytes,
) -> Response {
    let request_id = crate::proxy::request_id::or_generate(request_id_ext);
    handle_json_passthrough(
        &state,
        Some(&request_id),
        &bytes,
        PassthroughEndpoint::Completions,
        count_json_prompt,
    )
    .await
}

/// Estimate request-side tokens for statistics: embeddings count their `input`
/// (string or array of strings), legacy completions their `prompt`. Only a
/// fallback — the upstream's own usage wins when it reports one.
fn count_json_prompt(value: &serde_json::Value) -> u64 {
    let text = value.get("input").or_else(|| value.get("prompt"));
    let Some(text) = text else {
        return 0;
    };
    match text {
        serde_json::Value::String(s) => crate::token_counter::count_text_tokens(s) as u64,
        serde_json::Value::Array(items) => items
            .iter()
            .filter_map(|i| i.as_str())
            .map(|s| crate::token_counter::count_text_tokens(s) as u64)
            .sum(),
        _ => 0,
    }
}

// =============================================================================
// POST /v1/audio/transcriptions (multipart, streamed)
// =============================================================================

// =============================================================================
// POST /v1/audio/transcriptions (multipart)
// =============================================================================

/// Multipart bodies are buffered up to this many bytes before the request is
/// rejected with an explicit error; the cap bounds what one upload can pin in
/// memory and sits above every OpenAI-compatible audio API's own file limit
/// (25 MB for OpenAI's transcription endpoints).
///
/// True streaming is not possible here for a routing reason, not a parsing
/// one: the route is picked from the body's `model` form field, and SDKs
/// (httpx/openai-python) place the file part *before* the model field — the
/// bytes that must be routed are already flowing before the routing input
/// arrives. A bounded buffer is the lightest correct answer: model-first
/// bodies (curl-style) are tiny anyway, and anything larger than the cap gets
/// a named 422 instead of unbounded buffering.
const MULTIPART_SCAN_LIMIT: usize = 64 * 1024 * 1024;

/// Axum handler for POST /v1/audio/transcriptions — multipart passthrough.
///
/// The multipart body is forwarded verbatim (including the file part's binary
/// content); only the `model` form field is rewritten when the route renames
/// the model. The upstream's response (its own JSON or error) is returned as
/// received.
pub async fn audio_transcriptions_handler(
    State(state): State<Arc<ProxyState>>,
    request_id_ext: Option<Extension<crate::proxy::request_id::RequestId>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let request_id = crate::proxy::request_id::or_generate(request_id_ext);
    let content_type = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    if !content_type.starts_with("multipart/form-data") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": "/v1/audio/transcriptions expects a multipart/form-data body"
            })),
        )
            .into_response();
    }

    let bytes = match axum::body::to_bytes(body, MULTIPART_SCAN_LIMIT).await {
        Ok(b) => b,
        Err(_) => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({
                    "error": format!(
                        "Multipart body exceeds the {} MB passthrough limit",
                        MULTIPART_SCAN_LIMIT / (1024 * 1024)
                    )
                })),
            )
                .into_response();
        }
    };

    let Some(model) = extract_multipart_field(&bytes, "model") else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({
                "error": "No \"model\" form field found in the multipart body"
            })),
        )
            .into_response();
    };

    let config = state.config.load();
    let route_list = candidates(&config, &model);
    if route_list.is_empty() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("No backend route configured for model: {}", model) })),
        )
            .into_response();
    }

    let retry = config.retry_config();
    let state_ref: &ProxyState = &state;

    let result = with_failover(state_ref, &model, &route_list, &retry, |route| {
        let bytes = bytes.clone();
        let model = model.clone();
        let content_type = content_type.clone();
        let request_id = request_id.clone();
        async move {
            if !PassthroughEndpoint::AudioTranscriptions.supports(route.provider_type) {
                return Err(AttemptFailure::Rejected(format!(
                    "/v1/audio/transcriptions: provider '{}' has no OpenAI passthrough form (no format conversion)",
                    format!("{:?}", route.provider_type).to_lowercase()
                )));
            }
            let Some(backend_url) = PassthroughEndpoint::AudioTranscriptions.upstream_url(&route)
            else {
                return Err(AttemptFailure::Rejected(format!(
                    "/v1/audio/transcriptions: route for model '{}' has no base_url to forward to",
                    route.model_name
                )));
            };

            attempt_audio_passthrough(
                state_ref,
                bytes,
                &route,
                &backend_url,
                &content_type,
                &model,
                Some(&request_id),
            )
            .await
        }
    })
    .await;

    match result {
        Ok(response) => response,
        Err(failure) => super::failover::failure_response(failure).into_response(),
    }
}

/// One upstream attempt for the audio endpoint.
///
/// The body is forwarded verbatim; when the route renames the model, the
/// `model` field inside the multipart body is rewritten in place (its value
/// is plain text bounded by CRLFs, so the rewrite is exact and cannot touch
/// the binary file part).
async fn attempt_audio_passthrough(
    state: &ProxyState,
    body: Bytes,
    route: &RouteConfig,
    backend_url: &str,
    content_type: &str,
    model: &str,
    request_id: Option<&str>,
) -> AttemptResult<Response> {
    let start = Instant::now();

    let upstream_model = route.upstream_model().to_string();
    let body = if model != upstream_model {
        rewrite_multipart_field(&body, "model", &upstream_model)
            .map_err(AttemptFailure::Malformed)?
    } else {
        body.to_vec()
    };

    let request_builder = apply_auth(
        state
            .client
            .post(backend_url)
            .header("Content-Type", content_type),
        route,
        request_id,
    );

    let response = request_builder
        .body(body)
        .send()
        .await
        .map_err(|e| AttemptFailure::Transport(format!("Backend request failed: {}", e)))?;

    let status = response.status();
    if !status.is_success() {
        let error_text = response.text().await.unwrap_or_default();
        tracing::warn!(
            endpoint = "/v1/audio/transcriptions",
            upstream = %route.upstream_label(),
            status = %status,
            error_text = %error_text,
            "Passthrough upstream returned an error"
        );
        return Err(AttemptFailure::Status(status.as_u16(), error_text));
    }

    let payload = response.bytes().await.map_err(|e| {
        AttemptFailure::Malformed(format!("Failed to read upstream response: {}", e))
    })?;
    let duration_ms = start.elapsed().as_millis() as u64;

    // Transcription responses carry usage only in verbose/gpt-4o-transcribe
    // modes; a plain `{text: ...}` body records zero tokens, which is the
    // honest number.
    let (prompt_tokens, completion_tokens) = serde_json::from_slice::<serde_json::Value>(&payload)
        .ok()
        .and_then(|v| {
            let usage = v.get("usage")?;
            let input = usage
                .get("input_tokens")
                .or_else(|| usage.get("prompt_tokens"))
                .and_then(|t| t.as_u64())
                .unwrap_or(0);
            let output = usage
                .get("output_tokens")
                .and_then(|t| t.as_u64())
                .unwrap_or(0);
            Some((input, output))
        })
        .unwrap_or((0, 0));

    let provider = format!("{:?}", route.provider_type).to_lowercase();
    write_passthrough_metric(
        state,
        model,
        &provider,
        route.upstream_label(),
        prompt_tokens,
        completion_tokens,
        duration_ms,
        request_id,
    )
    .await;

    let mut headers = HeaderMap::new();
    headers.insert("content-type", "application/json".parse().unwrap());
    let mut response = (StatusCode::OK, payload.to_vec()).into_response();
    *response.headers_mut() = headers;
    Ok(response)
}

/// Find the value of a simple `form-data` field in a multipart body.
///
/// Matches the part header context (`form-data; name="model"` — quoted or not)
/// and reads the value up to the next CRLF. A bounded-context match, not a
/// full multipart parser: the proxy does not interpret the form, it only needs
/// one routing-relevant field.
fn extract_multipart_field(body: &[u8], field: &str) -> Option<String> {
    let needle = format!("form-data; name=\"{}\"", field);
    let pos = body
        .windows(needle.len())
        .position(|w| w == needle.as_bytes())
        // Tolerate unquoted names too (`name=model`).
        .or_else(|| {
            let bare = format!("form-data; name={}", field);
            body.windows(bare.len()).position(|w| w == bare.as_bytes())
        })?;

    // The part's body starts after the header block's blank line.
    let rest = &body[pos..];
    let sep = find_subslice(rest, b"\r\n\r\n")?;
    let value_start = pos + sep + 4;
    if value_start > body.len() {
        return None;
    }
    let value_end = body[value_start..]
        .windows(2)
        .position(|w| w == b"\r\n")
        .map(|end| value_start + end)
        .unwrap_or(body.len());
    Some(String::from_utf8_lossy(&body[value_start..value_end]).to_string())
}

/// Replace a simple field's value in the buffered multipart head.
///
/// Values are plain text bounded by CRLFs, so the replacement is exact and
/// cannot touch neighbouring (binary) parts.
fn rewrite_multipart_field(body: &[u8], field: &str, new_value: &str) -> Result<Vec<u8>, String> {
    let needle = format!("form-data; name=\"{}\"", field);
    let Some(pos) = body
        .windows(needle.len())
        .position(|w| w == needle.as_bytes())
        .or_else(|| {
            let bare = format!("form-data; name={}", field);
            body.windows(bare.len()).position(|w| w == bare.as_bytes())
        })
    else {
        // The client omitted the field from the rewritten copy — send as-is.
        return Ok(body.to_vec());
    };

    let rest = &body[pos..];
    let Some(sep) = find_subslice(rest, b"\r\n\r\n") else {
        return Ok(body.to_vec());
    };
    let value_start = pos + sep + 4;
    let value_end = body[value_start..]
        .windows(2)
        .position(|w| w == b"\r\n")
        .map(|end| value_start + end)
        .unwrap_or(body.len());

    let mut out = Vec::with_capacity(body.len());
    out.extend_from_slice(&body[..value_start]);
    out.extend_from_slice(new_value.as_bytes());
    out.extend_from_slice(&body[value_end..]);
    Ok(out)
}

/// First offset of `needle` in `haystack`.
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipart_field_is_extracted_before_a_binary_part() {
        // Field ordering mirrors openai-python, which sends the file part
        // first and `model` after it.
        let mut body = Vec::new();
        body.extend_from_slice(b"--X\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\nContent-Type: audio/mpeg\r\n\r\n");
        body.extend_from_slice(&[0xFF, 0xFB, 0x00, b'\r', b'\n', 0x01]);
        body.extend_from_slice(b"\r\n--X\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--X--\r\n");

        assert_eq!(
            extract_multipart_field(&body, "model"),
            Some("whisper-1".to_string())
        );
    }

    #[test]
    fn multipart_field_rewrite_only_touches_the_field_value() {
        let body = b"--X\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nalias\r\n--X\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\r\nBINARY\r\nDATA\r\n--X--\r\n";
        let rewritten = rewrite_multipart_field(body, "model", "whisper-1").unwrap();
        let extracted = extract_multipart_field(&rewritten, "model").unwrap();
        assert_eq!(extracted, "whisper-1");
        // The binary part survives untouched, including its CRLF bytes.
        assert!(rewritten.windows(6).any(|w| w == b"BINARY"));
        assert_eq!(
            rewritten.len(),
            body.len() - "alias".len() + "whisper-1".len()
        );
    }

    #[test]
    fn multipart_field_extraction_misses_absent_fields() {
        assert!(extract_multipart_field(b"--X\r\n\r\nnothing\r\n", "model").is_none());
        assert!(extract_multipart_field(b"", "model").is_none());
    }
}
