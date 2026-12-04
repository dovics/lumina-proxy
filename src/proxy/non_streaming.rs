//! Non-streaming request handling

use super::failover::{AttemptFailure, AttemptResult};
use super::state::ProxyState;
use crate::config::{ProviderType, RouteConfig};
use crate::convert::*;
use crate::stats::RequestMetrics;
use crate::token_counter::*;
use crate::types::*;

// =============================================================================
// Non-streaming Request Handling
// =============================================================================

/// Handle a non-streaming chat completion request, failing over across the
/// model's other upstreams when one fails.
///
/// Returns `Err` only when nothing was sent to the client, which is what makes
/// the request safe to retry against another upstream.
pub async fn handle_non_streaming(
    state: &ProxyState,
    req: OpenAIChatRequest,
    model: &str,
    request_id: Option<&str>,
) -> AttemptResult<OpenAIChatResponse> {
    let config = state.config.load();
    let route_list = crate::proxy::failover::candidates(&config, model);
    if route_list.is_empty() {
        return Err(AttemptFailure::Transport(format!(
            "No backend route configured for model: {model}"
        )));
    }
    let retry = config.retry_config();

    crate::proxy::failover::with_failover(state, model, &route_list, &retry, |route| {
        let req = req.clone();
        async move {
            let backend_url = crate::proxy::url::build_backend_url(&route, model, false)
                .map_err(|e| AttemptFailure::Transport(e.to_string()))?;
            attempt_non_streaming(state, req, &route, backend_url, request_id).await
        }
    })
    .await
}

/// One upstream attempt. Must not write to the client before returning `Err`.
async fn attempt_non_streaming(
    state: &ProxyState,
    req: OpenAIChatRequest,
    route: &RouteConfig,
    backend_url: String,
    request_id: Option<&str>,
) -> AttemptResult<OpenAIChatResponse> {
    let model = req.model.clone();
    let start_time = std::time::Instant::now();

    let mut outgoing_req = req;
    let upstream_model = route.upstream_model().to_string();
    outgoing_req.model = upstream_model;
    crate::proxy::reasoning_override::apply_reasoning_effort_override(&mut outgoing_req, route);
    // Tool-result image policy for THIS attempt: demote promoted/inline images
    // to placeholders when this route's provider cannot express them. Runs
    // before token counting so the estimate reflects what is actually sent.
    crate::proxy::tool_image::apply_tool_image_fallback(&mut outgoing_req, route)
        .map_err(AttemptFailure::unsupported)?;

    let prompt_tokens = count_prompt_tokens(&outgoing_req);

    let request_builder = crate::proxy::auth_headers::apply_auth(
        state.client.post(backend_url.clone()),
        route,
        request_id,
    );
    let request_builder = request_builder.header("Content-Type", "application/json");

    let body = match route.provider_type {
        ProviderType::Ollama => convert_openai_to_ollama(&outgoing_req, route.tool_image_fallback)
            .map_err(AttemptFailure::unsupported)
            .and_then(|outgoing| {
                serde_json::to_vec(&outgoing).map_err(|e| {
                    AttemptFailure::Malformed(format!("Failed to serialize Ollama request: {}", e))
                })
            }),

        ProviderType::Anthropic => {
            convert_openai_to_anthropic(&outgoing_req, route.tool_image_fallback)
                .map_err(AttemptFailure::unsupported)
                .and_then(|outgoing| {
                    serde_json::to_vec(&outgoing).map_err(|e| {
                        AttemptFailure::Malformed(format!(
                            "Failed to serialize Anthropic request: {}",
                            e
                        ))
                    })
                })
        }

        ProviderType::Gemini => convert_openai_to_gemini(&outgoing_req, route.tool_image_fallback)
            .map_err(AttemptFailure::unsupported)
            .and_then(|outgoing| {
                serde_json::to_vec(&outgoing).map_err(|e| {
                    AttemptFailure::Malformed(format!("Failed to serialize Gemini request: {}", e))
                })
            }),

        ProviderType::OpenAi | ProviderType::OpenAiCompatible => serde_json::to_vec(&outgoing_req)
            .map_err(|e| {
                AttemptFailure::Malformed(format!("Failed to serialize OpenAI request: {}", e))
            }),
    };

    let body = match body {
        Ok(b) => b,
        Err(e) => return Err(e),
    };

    // Debug logging for OpenAI-compatible backends
    if matches!(route.provider_type, ProviderType::OpenAiCompatible)
        && let Ok(body_str) = String::from_utf8(body.clone())
    {
        tracing::debug!(
            "OpenAI-compatible request body: {}",
            if body_str.len() > 2000 {
                // Find a safe char boundary at or before 2000 bytes
                let truncate_at = body_str
                    .char_indices()
                    .find(|(i, _)| *i >= 2000)
                    .map(|(i, _)| i)
                    .unwrap_or(2000);
                format!("{}...", &body_str[..truncate_at])
            } else {
                body_str
            }
        );
    }

    let response = request_builder
        .body(body)
        .send()
        .await
        .map_err(|e| AttemptFailure::Transport(e.to_string()))?;

    if !response.status().is_success() {
        let status = response.status();
        let error_text = response.text().await.unwrap_or_default();
        tracing::error!(
            backend_url = %backend_url,
            status = %status,
            error_response = %error_text,
            "Backend returned error"
        );
        return Err(AttemptFailure::Status(status.as_u16(), error_text));
    }

    let (openai_resp, completion_tokens) = match route.provider_type {
        ProviderType::Ollama => {
            let ollama_resp: OllamaChatResponse = response.json().await.map_err(|e| {
                AttemptFailure::Malformed(format!("Failed to parse Ollama response: {}", e))
            })?;
            let resp = convert_ollama_to_openai(&ollama_resp, &model);
            let tokens = resp.usage.completion_tokens as usize;
            (resp, tokens)
        }

        ProviderType::Anthropic => {
            let anthropic_resp: AnthropicChatResponse = response.json().await.map_err(|e| {
                AttemptFailure::Malformed(format!("Failed to parse Anthropic response: {}", e))
            })?;
            let resp = convert_anthropic_to_openai(&anthropic_resp, &model);
            let tokens = resp.usage.completion_tokens as usize;
            (resp, tokens)
        }

        ProviderType::Gemini => {
            let gemini_resp: GeminiChatResponse = response.json().await.map_err(|e| {
                AttemptFailure::Malformed(format!("Failed to parse Gemini response: {}", e))
            })?;
            let created = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let resp = convert_gemini_to_openai(&gemini_resp, &model, created);
            let tokens = resp.usage.completion_tokens as usize;
            (resp, tokens)
        }

        ProviderType::OpenAi | ProviderType::OpenAiCompatible => {
            let status = response.status();
            let body_text = response.text().await.unwrap_or_default();

            tracing::debug!(
                status = %status,
                provider = ?route.provider_type,
                body_len = %body_text.len(),
                "Received upstream response body"
            );

            let mut openai_resp: OpenAIChatResponse =
                serde_json::from_str(&body_text).map_err(|e| {
                    tracing::warn!(
                        status = %status,
                        provider = ?route.provider_type,
                        body_preview = %body_text.chars().take(500).collect::<String>(),
                        "Failed to parse OpenAI response: {}", e
                    );
                    AttemptFailure::Malformed(format!("Failed to parse OpenAI response: {}", e))
                })?;
            let tokens = openai_resp.usage.completion_tokens as usize;
            openai_resp.model = model.clone();

            // Normalize content: convert null to empty string for better client compatibility
            // Some providers return content: null when there's no text output (e.g., token limit reached)
            for choice in &mut openai_resp.choices {
                if let Some(ref mut message) = choice.message
                    && message.content.is_none()
                {
                    message.content = Some(MessageContent::String(String::new()));
                }
            }

            (openai_resp, tokens)
        }
    };

    // Prefer the upstream's own token accounting: for every non-OpenAI provider
    // the response carries real prompt tokens, and for OpenAI it is authoritative.
    // The local tiktoken estimate is only a fallback for providers that report
    // nothing (and it disagreed with the upstream by 10x in testing).
    let reported = &openai_resp.usage;
    let prompt_tokens = if reported.prompt_tokens > 0 {
        reported.prompt_tokens as usize
    } else {
        prompt_tokens
    };
    let completion_tokens = if reported.completion_tokens > 0 {
        reported.completion_tokens as usize
    } else {
        completion_tokens
    };

    let total_tokens = prompt_tokens + completion_tokens;
    let duration_ms = start_time.elapsed().as_millis() as u64;

    let stats_writer = state.stats_writer.load();
    if let Some(stats_writer) = stats_writer.as_ref() {
        let metric = RequestMetrics {
            model: model.clone(),
            provider: format!("{:?}", route.provider_type).to_lowercase(),
            upstream: route.upstream_label().to_string(),
            request_id: request_id.map(|s| s.to_string()),
            prompt_tokens: prompt_tokens as u64,
            completion_tokens: completion_tokens as u64,
            duration_ms,
            ttft_ms: None,
            tpot_ms: None,
            status: "success".to_string(),
            http_status: Some(200),
            attempt: 1,
        };
        if let Err(e) = stats_writer.write_metric(metric).await {
            tracing::warn!("Failed to write statistics: {}", e);
        }
    }

    tracing::info!(
        model = %model,
        provider = %format!("{:?}", route.provider_type),
        prompt_tokens = %prompt_tokens,
        completion_tokens = %completion_tokens,
        total_tokens = %total_tokens,
        duration_ms = %duration_ms,
        request_id = %request_id.unwrap_or("-"),
        "Completed non-streaming request"
    );

    for choice in &openai_resp.choices {
        if let Some(reason) = &choice.finish_reason
            && reason == "length"
        {
            tracing::warn!(
                model = %openai_resp.model,
                finish_reason = %reason,
                "Response was truncated due to token limit (max_tokens or model limit)"
            );
        }
        if let Some(msg) = &choice.message
            && (msg.content.is_none()
                || msg.content.as_ref().map(|c| c.is_empty()).unwrap_or(false))
        {
            tracing::warn!(
                model = %openai_resp.model,
                finish_reason = %choice.finish_reason.clone().unwrap_or_default(),
                "Response has no content"
            );
        }
    }

    tracing::trace!(
        model = %openai_resp.model,
        response_body = %serde_json::to_string(&openai_resp).unwrap_or_default(),
        "Non-streaming response"
    );

    Ok(openai_resp)
}
