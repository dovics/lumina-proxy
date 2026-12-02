//! Anthropic Messages API endpoints (inbound)
//!
//! Lets Anthropic SDK clients (Claude Code, Anthropic Python/TS SDK, curl with
//! `x-api-key`) talk to this proxy unchanged:
//! - `POST /v1/messages`
//! - `POST /v1/messages/count_tokens`
//!
//! Requests are translated to the internal OpenAI format, routed through the
//! existing pipeline, and responses translated back to Anthropic format.

use super::failover::AttemptFailure;
use super::non_streaming::handle_non_streaming;
use super::request_id::{self, RequestId};
use super::state::ProxyState;
use super::streaming::handle_streaming;
use crate::convert::{
    convert_anthropic_messages_to_chat, convert_chat_to_anthropic_messages,
    map_finish_reason_to_stop_reason,
};
use crate::token_counter::{IncrementalTokenCounter, count_prompt_tokens};
use crate::types::*;
use axum::{
    Json,
    body::Body,
    extract::{Extension, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::json;
use std::sync::Arc;

// =============================================================================
// Error Helpers
// =============================================================================

/// Build an Anthropic-shaped error body
fn anthropic_error(status: StatusCode, error_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": error_type,
                "message": message.into()
            }
        })),
    )
        .into_response()
}

fn map_status_to_error_type(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::REQUEST_TIMEOUT => "timeout_error",
        s if s.is_server_error() => "api_error",
        _ => "api_error",
    }
}

// =============================================================================
// POST /v1/messages
// =============================================================================

/// Axum handler for POST /v1/messages (Anthropic Messages API)
pub async fn messages_handler(
    State(state): State<Arc<ProxyState>>,
    request_id_ext: Option<Extension<RequestId>>,
    bytes: Bytes,
) -> Response {
    let request_id = request_id::or_generate(request_id_ext);
    let request_id = request_id.as_str();
    tracing::info!(request_id = %request_id, "Inbound Anthropic Messages request");

    if bytes.len() > 100 * 1024 * 1024 {
        return anthropic_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "Request too large, maximum 100MB allowed",
        );
    }

    let req: AnthropicMessagesRequest = match serde_json::from_slice(&bytes) {
        Ok(r) => r,
        Err(e) => {
            let body_snippet = String::from_utf8_lossy(&bytes[..std::cmp::min(500, bytes.len())]);
            tracing::warn!(
                error = %e,
                body_len = bytes.len(),
                body_snippet = %body_snippet,
                "Failed to parse Anthropic Messages request body"
            );
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("Invalid request body: {}", e),
            );
        }
    };

    if req.messages.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages: at least one message is required",
        );
    }

    tracing::trace!(
        model = %req.model,
        stream = ?req.stream,
        messages_count = %req.messages.len(),
        "Incoming Anthropic Messages request"
    );

    let config = state.config.load();
    let model = req.model.clone();

    let Some(route) = config.pick_backend_for_model(&model) else {
        return anthropic_error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            format!("No backend route configured for model: {}", model),
        );
    };

    tracing::info!(
        model = %model,
        provider_type = ?route.provider_type,
        upstream = %route.upstream_label(),
        weight = route.weight,
        "Routed Anthropic Messages request to weighted upstream"
    );

    let mut chat_req = match convert_anthropic_messages_to_chat(&req) {
        Ok(r) => r,
        Err(e) => {
            return match e {
                ProxyError::UnsupportedContent(msg) => {
                    tracing::warn!(
                        model = %model,
                        error = %msg,
                        "Anthropic Messages request carries content this proxy cannot forward"
                    );
                    anthropic_error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "invalid_request_error",
                        msg,
                    )
                }
                other => anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    other.to_string(),
                ),
            };
        }
    };
    let is_streaming = req.stream.unwrap_or(false);
    chat_req.stream = Some(is_streaming);

    if is_streaming {
        let prompt_tokens = count_prompt_tokens(&chat_req) as u32;
        match handle_streaming(&state, chat_req, &model, Some(request_id)).await {
            Ok(response) => {
                let (parts, body) = response.into_parts();
                let message_id = format!(
                    "msg_{}",
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0)
                );

                let stream = convert_chat_sse_to_anthropic_sse(
                    body,
                    message_id,
                    model.clone(),
                    prompt_tokens,
                );
                let mut response = Response::new(Body::from_stream(stream));
                *response.status_mut() = parts.status;
                *response.headers_mut() = parts.headers;
                // The request-id middleware echoes the header on every
                // response; nothing to add here — the old hardcoded
                // `req_{pid}` (one ID per process, useless for correlating
                // anything) is gone.
                response
            }
            Err(failure) => {
                let status = failure.status_code();
                tracing::error!(
                    status = %status,
                    error = %failure.message(),
                    "handle_streaming failed for Anthropic Messages API"
                );
                if let AttemptFailure::Rejected(msg) = &failure {
                    return anthropic_error(status, "invalid_request_error", msg.clone());
                }
                anthropic_error(status, map_status_to_error_type(status), failure.message())
            }
        }
    } else {
        match handle_non_streaming(&state, chat_req, &model, Some(request_id)).await {
            Ok(chat_resp) => {
                let mut resp = convert_chat_to_anthropic_messages(&chat_resp);
                resp.model = model;
                (StatusCode::OK, Json(resp)).into_response()
            }
            Err(failure) => {
                let status = failure.status_code();
                tracing::error!(
                    status = %status,
                    error = %failure.message(),
                    "handle_non_streaming failed for Anthropic Messages API"
                );
                if let AttemptFailure::Rejected(msg) = &failure {
                    return anthropic_error(status, "invalid_request_error", msg.clone());
                }
                anthropic_error(status, map_status_to_error_type(status), failure.message())
            }
        }
    }
}

// =============================================================================
// POST /v1/messages/count_tokens
// =============================================================================

/// Axum handler for POST /v1/messages/count_tokens
pub async fn count_tokens_handler(bytes: Bytes) -> Response {
    let req: AnthropicMessagesRequest = match serde_json::from_slice(&bytes) {
        Ok(r) => r,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("Invalid request body: {}", e),
            );
        }
    };

    let chat_req = match convert_anthropic_messages_to_chat(&req) {
        Ok(r) => r,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            );
        }
    };
    let input_tokens = count_prompt_tokens(&chat_req);

    (
        StatusCode::OK,
        Json(json!({ "input_tokens": input_tokens })),
    )
        .into_response()
}

// =============================================================================
// Chat Completions SSE → Anthropic SSE
// =============================================================================

/// An open content block in the outgoing Anthropic stream
#[derive(Debug, Clone)]
struct OpenBlock {
    /// Anthropic content block index
    index: u32,
    /// Which OpenAI tool_call index this block mirrors (`None` for text)
    tool_call_index: Option<u32>,
}

/// State carried through the SSE transformation
struct SseState {
    bytes_stream:
        std::pin::Pin<Box<dyn futures_util::Stream<Item = Result<Bytes, axum::Error>> + Send>>,
    buffer: String,
    message_id: String,
    model: String,
    input_tokens: u32,
    started: bool,
    text_block: Option<u32>,
    tool_blocks: Vec<OpenBlock>,
    /// Index of the currently open `thinking` block, if any.
    thinking_block: Option<u32>,
    next_index: u32,
    stop_reason: Option<String>,
    counter: Arc<IncrementalTokenCounter>,
    finished: bool,
}

fn anthropic_event(event_type: &str, data: serde_json::Value) -> String {
    format!(
        "event: {}\ndata: {}\n\n",
        event_type,
        serde_json::to_string(&data).unwrap_or_else(|_| "{}".to_string())
    )
}

fn open_block_event(state: &mut SseState, block_type: &str, extra: serde_json::Value) -> String {
    let index = state.next_index;
    state.next_index += 1;
    let mut block = extra;
    if let Some(obj) = block.as_object_mut() {
        obj.insert(
            "type".to_string(),
            serde_json::Value::String(block_type.to_string()),
        );
    }
    anthropic_event(
        "content_block_start",
        json!({ "type": "content_block_start", "index": index, "content_block": block }),
    )
}

/// Convert an OpenAI Chat Completions SSE body into an Anthropic Messages SSE body
pub fn convert_chat_sse_to_anthropic_sse(
    body: Body,
    message_id: String,
    model: String,
    input_tokens: u32,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> {
    let bytes_stream = body.into_data_stream();

    let initial = SseState {
        bytes_stream: Box::pin(bytes_stream),
        buffer: String::new(),
        message_id,
        model,
        input_tokens,
        started: false,
        text_block: None,
        tool_blocks: Vec::new(),
        thinking_block: None,
        next_index: 0,
        stop_reason: None,
        counter: Arc::new(IncrementalTokenCounter::new()),
        finished: false,
    };

    futures_util::stream::unfold(initial, |mut state| async move {
        if state.finished {
            return None;
        }

        // Emit `message_start` before touching the upstream stream
        if !state.started {
            state.started = true;
            let start = anthropic_event(
                "message_start",
                json!({
                    "type": "message_start",
                    "message": {
                        "id": state.message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": state.model,
                        "content": [],
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": {
                            "input_tokens": state.input_tokens,
                            "output_tokens": 1
                        }
                    }
                }),
            );
            return Some((Ok(Bytes::from(start)), state));
        }

        loop {
            let mut out = String::new();

            while let Some(pos) = state.buffer.find('\n') {
                let line = state.buffer[0..pos].trim().to_string();
                state.buffer = state.buffer[pos + 1..].to_string();

                if line.is_empty() || !line.starts_with("data: ") {
                    continue;
                }

                let data = &line["data: ".len()..];
                if data.trim() == "[DONE]" {
                    continue;
                }

                let Ok(chunk) = serde_json::from_str::<OpenAIStreamChunk>(data) else {
                    tracing::trace!("Skipping non-chunk SSE payload for Anthropic stream");
                    continue;
                };

                for choice in &chunk.choices {
                    // Reasoning deltas (thinking upstreams) surface as
                    // Anthropic `thinking_delta` inside their own block, before
                    // any text block: an Anthropic client reads the reasoning
                    // the same way it would from a native stream.
                    if let Some(reasoning) = &choice.delta.reasoning
                        && !reasoning.is_empty()
                    {
                        state.counter.add_delta(reasoning);
                        let index = match state.thinking_block {
                            Some(i) => i,
                            None => {
                                let opening = open_block_event(
                                    &mut state,
                                    "thinking",
                                    json!({ "thinking": "" }),
                                );
                                out.push_str(&opening);
                                let i = state.next_index - 1;
                                state.thinking_block = Some(i);
                                i
                            }
                        };
                        out.push_str(&anthropic_event(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": index,
                                "delta": { "type": "thinking_delta", "thinking": reasoning }
                            }),
                        ));
                    }

                    if let Some(text) = &choice.delta.content
                        && !text.is_empty()
                    {
                        state.counter.add_delta(text);
                        let index = match state.text_block {
                            Some(i) => i,
                            None => {
                                let opening =
                                    open_block_event(&mut state, "text", json!({ "text": "" }));
                                out.push_str(&opening);
                                let i = state.next_index - 1;
                                state.text_block = Some(i);
                                i
                            }
                        };
                        out.push_str(&anthropic_event(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": index,
                                "delta": { "type": "text_delta", "text": text }
                            }),
                        ));
                    }

                    if let Some(tool_calls) = &choice.delta.tool_calls {
                        for tc in tool_calls {
                            let call_index = tc.index.unwrap_or(0);
                            let function = tc.function.as_ref();
                            let name = function.and_then(|f| f.name.clone()).unwrap_or_default();
                            let arguments = function
                                .and_then(|f| f.arguments.clone())
                                .unwrap_or_default();

                            if name.is_empty() && arguments.is_empty() {
                                continue;
                            }

                            let existing = state
                                .tool_blocks
                                .iter()
                                .find(|b| b.tool_call_index == Some(call_index))
                                .map(|b| b.index);

                            let index = match existing {
                                Some(i) => i,
                                None => {
                                    let opening = open_block_event(
                                        &mut state,
                                        "tool_use",
                                        json!({
                                            "id": tc.id.clone().unwrap_or_else(|| format!(
                                                "toolu_{}",
                                                std::time::SystemTime::now()
                                                    .duration_since(std::time::UNIX_EPOCH)
                                                    .map(|d| d.as_nanos())
                                                    .unwrap_or(0)
                                            )),
                                            "name": name,
                                            "input": {}
                                        }),
                                    );
                                    out.push_str(&opening);
                                    let i = state.next_index - 1;
                                    state.tool_blocks.push(OpenBlock {
                                        index: i,
                                        tool_call_index: Some(call_index),
                                    });
                                    i
                                }
                            };

                            if !arguments.is_empty() {
                                state.counter.add_delta(&arguments);
                                out.push_str(&anthropic_event(
                                    "content_block_delta",
                                    json!({
                                        "type": "content_block_delta",
                                        "index": index,
                                        "delta": {
                                            "type": "input_json_delta",
                                            "partial_json": arguments
                                        }
                                    }),
                                ));
                            }
                        }
                    }

                    if let Some(reason) = &choice.finish_reason {
                        state.stop_reason = Some(map_finish_reason_to_stop_reason(Some(reason)));
                    }
                }
            }

            if !out.is_empty() {
                return Some((Ok(Bytes::from(out)), state));
            }

            match state.bytes_stream.next().await {
                Some(Ok(bytes)) => match String::from_utf8(bytes.to_vec()) {
                    Ok(s) => state.buffer.push_str(&s),
                    Err(_) => tracing::warn!("Received invalid UTF-8 in stream"),
                },
                Some(Err(e)) => {
                    tracing::error!("Stream error while converting to Anthropic SSE: {}", e);
                    state.finished = true;
                    let err = anthropic_event(
                        "error",
                        json!({
                            "type": "error",
                            "error": { "type": "api_error", "message": e.to_string() }
                        }),
                    );
                    return Some((Ok(Bytes::from(err)), state));
                }
                None => {
                    let mut closing = String::new();

                    if let Some(index) = state.text_block {
                        closing.push_str(&anthropic_event(
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": index }),
                        ));
                    }
                    for block in &state.tool_blocks {
                        closing.push_str(&anthropic_event(
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": block.index }),
                        ));
                    }
                    if let Some(index) = state.thinking_block {
                        closing.push_str(&anthropic_event(
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": index }),
                        ));
                    }

                    let stop_reason = state
                        .stop_reason
                        .clone()
                        .unwrap_or_else(|| "end_turn".to_string());
                    let output_tokens = state.counter.total() as u32;

                    closing.push_str(&anthropic_event(
                        "message_delta",
                        json!({
                            "type": "message_delta",
                            "delta": {
                                "stop_reason": stop_reason,
                                "stop_sequence": null
                            },
                            "usage": { "output_tokens": output_tokens }
                        }),
                    ));
                    closing.push_str(&anthropic_event(
                        "message_stop",
                        json!({ "type": "message_stop" }),
                    ));

                    state.finished = true;
                    return Some((Ok(Bytes::from(closing)), state));
                }
            }
        }
    })
}
