//! Tests for the inbound Anthropic Messages API endpoint helpers

use axum::body::Body;
use bytes::Bytes;
use futures_util::StreamExt;
use lumina::proxy::messages::convert_chat_sse_to_anthropic_sse;

async fn collect(
    stream: impl futures_util::Stream<Item = Result<Bytes, std::io::Error>>,
) -> String {
    let mut out = String::new();
    let mut stream = Box::pin(stream);
    while let Some(chunk) = stream.next().await {
        out.push_str(&String::from_utf8_lossy(&chunk.unwrap()));
    }
    out
}

#[tokio::test]
async fn test_chat_sse_converted_to_anthropic_sse_text() {
    let chunk1 = serde_json::json!({
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o",
        "choices": [{ "index": 0, "delta": { "role": "assistant", "content": "Hel" }, "finish_reason": null }]
    });
    let chunk2 = serde_json::json!({
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o",
        "choices": [{ "index": 0, "delta": { "content": "lo" }, "finish_reason": "stop" }]
    });
    let body_text = format!("data: {}\n\ndata: {}\n\ndata: [DONE]\n\n", chunk1, chunk2);

    let body = Body::from(body_text);
    let out = collect(convert_chat_sse_to_anthropic_sse(
        body,
        "msg_1".to_string(),
        "gpt-4o".to_string(),
        7,
    ))
    .await;

    assert!(out.contains("event: message_start"));
    assert!(out.contains("\"input_tokens\":7"));
    assert!(out.contains("event: content_block_start"));
    assert!(out.contains("\"type\":\"text_delta\""));
    assert!(out.contains("\"text\":\"Hel\""));
    assert!(out.contains("\"text\":\"lo\""));
    assert!(out.contains("event: content_block_stop"));
    assert!(out.contains("event: message_delta"));
    assert!(out.contains("\"stop_reason\":\"end_turn\""));
    assert!(out.contains("event: message_stop"));
}

#[tokio::test]
async fn test_chat_sse_converted_to_anthropic_sse_tool_use() {
    let chunk1 = serde_json::json!({
        "id": "chatcmpl-2",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "delta": { "tool_calls": [{
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": { "name": "get_weather", "arguments": "" }
            }]},
            "finish_reason": null
        }]
    });
    let chunk2 = serde_json::json!({
        "id": "chatcmpl-2",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "delta": { "tool_calls": [{ "index": 0, "function": { "arguments": "{\"city\":\"Paris\"}" } }] },
            "finish_reason": "tool_calls"
        }]
    });
    let body_text = format!("data: {}\n\ndata: {}\n\n", chunk1, chunk2);

    let out = collect(convert_chat_sse_to_anthropic_sse(
        Body::from(body_text),
        "msg_2".to_string(),
        "gpt-4o".to_string(),
        3,
    ))
    .await;

    assert!(out.contains("\"type\":\"tool_use\""));
    assert!(out.contains("\"name\":\"get_weather\""));
    assert!(out.contains("\"type\":\"input_json_delta\""));
    assert!(out.contains("partial_json"));
    assert!(out.contains("\"stop_reason\":\"tool_use\""));
}

#[tokio::test]
async fn test_anthropic_messages_request_parsing_with_string_content() {
    use lumina::types::AnthropicMessagesRequest;

    let raw = serde_json::json!({
        "model": "claude-3-haiku",
        "max_tokens": 100,
        "system": "Be brief.",
        "messages": [{ "role": "user", "content": "Hi" }]
    });
    let req: AnthropicMessagesRequest = serde_json::from_value(raw).unwrap();
    assert_eq!(
        req.system.as_ref().map(|s| s.as_text()),
        Some("Be brief.".to_string())
    );
}
