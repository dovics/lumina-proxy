//! Tool-result image fallback tests (per-route `tool_image_fallback`).
//!
//! A `tool_result` can carry images (Claude Code screenshots, Read-image
//! results, MCP tools). OpenAI-shaped tool messages cannot express them, so
//! the historical behaviour was a hard 422 that killed the conversation.
//! These tests pin the per-route policy on the *wire* — what the upstream
//! actually receives — for each configuration value:
//!
//! | config            | tool_result 带图            |
//! |-------------------|-----------------------------|
//! | absent / `reject` | 422, upstream sees nothing  |
//! | `placeholder`     | placeholder text in the tool message, 200 |
//! | `prefer_promote`  | tool message (text) + following user message with the image |
//!
//! Plus the failover contract: each upstream attempt applies its own route's
//! policy, so a promote route that lands on a text-only upstream degrades
//! that attempt to the placeholder while a vision upstream receives the
//! image. Streaming and non-streaming paths must behave identically.

mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};

/// A tiny valid PNG (1x1 transparent pixel), base64-encoded.
const PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

/// A Claude Code style `/v1/messages` conversation whose tool result carries
/// a base64 image.
fn tool_image_body(model: &str) -> Value {
    json!({
        "model": model,
        "max_tokens": 256,
        "messages": [
            { "role": "user", "content": "take a screenshot" },
            { "role": "assistant", "content": [
                { "type": "tool_use", "id": "toolu_1", "name": "screenshot", "input": {} }
            ]},
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "toolu_1", "content": [
                    { "type": "text", "text": "captured:" },
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": PNG_B64 } }
                ]}
            ]}
        ]
    })
}

async fn messages_chat(server: &TestServer, body: Value) -> (StatusCode, Value) {
    let resp = server
        .client
        .post(server.url("/v1/messages"))
        .json(&body)
        .send()
        .await
        .unwrap();
    let status = resp.status();
    let value: Value = resp.json().await.unwrap_or(Value::Null);
    (status, value)
}

// =============================================================================
// Default (absent config): prefer_promote — the tool message keeps its text,
// the image rides a user message right after it (image_url data URL part)
// =============================================================================

#[tokio::test]
async fn default_config_promotes_tool_result_image_after_the_tool_message() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("unused", 1, 1))).await;
    let (server, _) = TestServer::start(
        &compat_route_placeholder("via-messages", &upstream.url, None),
        "",
    )
    .await;

    let (status, resp) = messages_chat(&server, tool_image_body("via-messages")).await;
    assert_eq!(status, 200, "body: {resp}");

    let msgs = hit_messages(&upstream, "/v1/chat/completions").await;
    let tool_idx = msgs
        .iter()
        .position(|m| m["role"] == "tool")
        .expect("tool message forwarded");
    assert_eq!(
        msgs[tool_idx]["content"], "captured:",
        "the tool message keeps only its text"
    );
    let lift = &msgs[tool_idx + 1];
    assert_eq!(lift["role"], "user", "the lift follows the tool message");
    let parts = lift["content"].as_array().expect("array content");
    assert_eq!(parts[0]["type"], "image_url");
    let url = parts[0]["image_url"]["url"].as_str().expect("data url");
    assert!(
        url.starts_with("data:image/png;base64,") && url.contains(PNG_B64),
        "the image must reach the upstream as a data URL: {url}"
    );
    assert!(
        parts[1]["text"]
            .as_str()
            .unwrap_or_default()
            .contains("tool_result toolu_1"),
        "the lift carries a traceable marker: {parts:?}"
    );
    assert!(
        !serde_json::to_string(&msgs)
            .unwrap()
            .contains("\n[image omitted"),
        "no placeholder on a promote route"
    );
}

#[tokio::test]
async fn reject_config_still_422s_tool_result_images() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("unused", 1, 1))).await;
    let (server, _) = TestServer::start(
        &compat_route_placeholder("via-messages", &upstream.url, Some("reject")),
        "",
    )
    .await;

    let (status, resp) = messages_chat(&server, tool_image_body("via-messages")).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "body: {resp}");
    let message = resp["error"]["message"].as_str().expect("message");
    assert!(message.contains("tool_result"), "{message}");
    assert!(
        upstream.recorded().is_empty(),
        "the request must not reach the upstream"
    );
}

#[tokio::test]
async fn vision_false_route_degrades_to_placeholder_on_first_request() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("unused", 1, 1))).await;
    let (server, _) = TestServer::start(
        &format!(
            r#"routes:
  - model_name: "via-messages"
    provider_type: "openai-compatible"
    url: "{upstream}/v1/chat/completions"
    api_key: "test-key"
    vision: false
    enabled: true"#,
            upstream = upstream.url
        ),
        "",
    )
    .await;

    let (status, resp) = messages_chat(&server, tool_image_body("via-messages")).await;
    assert_eq!(status, 200, "body: {resp}");

    let msgs = hit_messages(&upstream, "/v1/chat/completions").await;
    assert!(
        msgs.iter().any(|m| m["role"] == "user"),
        "a lift message must not survive"
    );
    let tool = msgs.iter().find(|m| m["role"] == "tool").expect("tool msg");
    let text = tool["content"].as_str().expect("string");
    assert!(
        text.contains("captured:") && text.contains("[image omitted"),
        "text-only route gets text + placeholder inline: {text}"
    );
    assert!(
        !serde_json::to_string(&msgs).unwrap().contains(PNG_B64),
        "the image must not reach a vision: false upstream"
    );
}

// =============================================================================
// placeholder: visible downgrade, conversation continues
// =============================================================================

#[tokio::test]
async fn placeholder_config_forwards_tool_result_image_as_placeholder_text() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("got it", 5, 2))).await;
    let (server, _) = TestServer::start(
        &compat_route_placeholder("via-messages", &upstream.url, Some("placeholder")),
        "",
    )
    .await;

    let (status, resp) = messages_chat(&server, tool_image_body("via-messages")).await;
    assert_eq!(status, 200, "body: {resp}");
    assert_eq!(resp["content"][0]["text"], "got it");

    let hit = upstream.only_request_at("/v1/chat/completions");
    let tool_msg = hit.body["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("a tool message must be forwarded");
    let text = tool_msg["content"].as_str().expect("string content");
    assert!(text.contains("captured:"), "text must survive: {text}");
    assert!(
        text.contains("[image omitted") && text.contains("cannot view images"),
        "a visible placeholder must replace the image: {text}"
    );
    assert!(
        !serde_json::to_string(&hit.body).unwrap().contains(PNG_B64),
        "the raw image data must not reach a text-only upstream"
    );
}

#[tokio::test]
async fn placeholder_config_reports_degradation_in_dropped_params_header() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 1, 1))).await;
    let (server, _) = TestServer::start(
        &compat_route_placeholder("via-messages", &upstream.url, Some("placeholder")),
        "",
    )
    .await;

    let resp = server
        .client
        .post(server.url("/v1/messages"))
        .json(&tool_image_body("via-messages"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let header = resp
        .headers()
        .get("X-Lumina-Dropped-Params")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(
        header.contains("tool_result.image"),
        "degradation must be reported in X-Lumina-Dropped-Params, got: {header}"
    );
}

#[tokio::test]
async fn placeholder_config_streaming_path_behaves_identically() {
    let upstream = MockUpstream::with_reply(openai_sse(&["ok"], 5, 2)).await;
    let (server, _) = TestServer::start(
        &compat_route_placeholder("via-messages", &upstream.url, Some("placeholder")),
        "",
    )
    .await;

    let mut body = tool_image_body("via-messages");
    body["stream"] = json!(true);
    let resp = server
        .client
        .post(server.url("/v1/messages"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = resp.text().await.unwrap();
    assert!(
        text.contains("event: message_stop"),
        "the conversation must continue: {text}"
    );

    let hit = upstream.only_request_at("/v1/chat/completions");
    let tool_msg = hit.body["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("tool message");
    assert!(
        tool_msg["content"]
            .as_str()
            .unwrap_or_default()
            .contains("[image omitted"),
        "placeholder must be on the streaming wire too: {}",
        tool_msg["content"]
    );
}

// =============================================================================
// prefer_promote → openai-compatible: the vision upstream receives the image
// =============================================================================

#[tokio::test]
async fn prefer_promote_lifts_tool_result_image_into_following_user_message() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("a red pixel", 9, 4))).await;
    let (server, _) = TestServer::start(
        &compat_route_placeholder("via-messages", &upstream.url, Some("prefer_promote")),
        "",
    )
    .await;

    let (status, resp) = messages_chat(&server, tool_image_body("via-messages")).await;
    assert_eq!(status, 200, "body: {resp}");

    let messages = hit_messages(&upstream, "/v1/chat/completions").await;
    // Tool message first (text only), then the user message carrying the lift.
    let tool_idx = messages
        .iter()
        .position(|m| m["role"] == "tool")
        .expect("tool message");
    let tool = &messages[tool_idx];
    assert_eq!(
        tool["content"].as_str().expect("tool text"),
        "captured:",
        "tool message keeps only its text"
    );
    let lift = &messages[tool_idx + 1];
    assert_eq!(lift["role"], "user", "the image rides a user message");
    let parts = lift["content"].as_array().expect("array content");
    assert_eq!(parts[0]["type"], "image_url");
    assert_eq!(
        parts[0]["image_url"]["url"],
        format!("data:image/png;base64,{PNG_B64}")
    );
    assert!(
        parts[1]["text"]
            .as_str()
            .unwrap_or_default()
            .contains("[image returned by tool_result toolu_1]"),
        "the lift must be traceable to its tool_result: {parts:?}"
    );
}

#[tokio::test]
async fn prefer_promote_multi_turn_role_order_stays_legal() {
    // tool → user(lift) → assistant → user must survive as a valid OpenAI
    // sequence, and the model's answer flows back through /v1/messages.
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("done", 5, 2))).await;
    let (server, _) = TestServer::start(
        &compat_route_placeholder("via-messages", &upstream.url, Some("prefer_promote")),
        "",
    )
    .await;

    let mut body = tool_image_body("via-messages");
    body["messages"].as_array_mut().unwrap().push(json!({
        "role": "user",
        "content": "what did you see?"
    }));

    let (status, resp) = messages_chat(&server, body).await;
    assert_eq!(status, 200, "body: {resp}");

    let messages = hit_messages(&upstream, "/v1/chat/completions").await;
    let roles: Vec<&str> = messages
        .iter()
        .map(|m| m["role"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(
        roles,
        vec!["user", "assistant", "tool", "user", "user"],
        "role order must stay legal (tool before its image user message): {roles:?}"
    );
}

// =============================================================================
// prefer_promote → anthropic upstream: image block after the tool_result
// =============================================================================

#[tokio::test]
async fn prefer_promote_to_anthropic_upstream_yields_image_block_after_tool_result() {
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("seen", 5, 2))).await;
    let routes = format!(
        r#"routes:
  - model_name: "via-messages"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    tool_image_fallback: "prefer_promote"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, resp) = messages_chat(&server, tool_image_body("via-messages")).await;
    assert_eq!(status, 200, "body: {resp}");

    let hit = upstream.only_request_at("/v1/messages");
    let messages = hit.body["messages"].as_array().expect("messages");
    let result_msg = messages
        .iter()
        .find(|m| {
            m["content"]
                .as_array()
                .map(|c| c.iter().any(|b| b["type"] == "tool_result"))
                .unwrap_or(false)
        })
        .expect("tool_result message");
    let blocks = result_msg["content"].as_array().expect("blocks");
    assert_eq!(blocks[0]["type"], "tool_result");
    assert_eq!(blocks[0]["tool_use_id"], "toolu_1");
    assert_eq!(
        blocks[1]["type"], "image",
        "promoted image block must follow"
    );
    assert_eq!(blocks[1]["source"]["type"], "base64");
    assert_eq!(blocks[1]["source"]["data"], PNG_B64);
}

// =============================================================================
// placeholder → anthropic upstream: placeholder inside tool_result content
// =============================================================================

#[tokio::test]
async fn placeholder_to_anthropic_upstream_keeps_placeholder_inside_tool_result() {
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("ok", 5, 2))).await;
    let routes = format!(
        r#"routes:
  - model_name: "via-messages"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    tool_image_fallback: "placeholder"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, resp) = messages_chat(&server, tool_image_body("via-messages")).await;
    assert_eq!(status, 200, "body: {resp}");

    let hit = upstream.only_request_at("/v1/messages");
    let messages = hit.body["messages"].as_array().expect("messages");
    let result_msg = messages
        .iter()
        .find(|m| {
            m["content"]
                .as_array()
                .map(|c| c.iter().any(|b| b["type"] == "tool_result"))
                .unwrap_or(false)
        })
        .expect("tool_result message");
    let content = &result_msg["content"][0]["content"];
    let rendered = serde_json::to_string(content).unwrap();
    assert!(
        rendered.contains("[image omitted"),
        "placeholder must sit inside the tool_result: {rendered}"
    );
    assert!(
        !rendered.contains(PNG_B64),
        "no raw image data may reach the text-only upstream: {rendered}"
    );
}

// =============================================================================
// failover: each candidate applies its own route's policy
// =============================================================================

#[tokio::test]
async fn failover_from_text_only_placeholder_to_vision_promote_upstream() {
    // First candidate: openai-compatible, placeholder policy, and the mock
    // fails with 503 so the request fails over to the second candidate.
    // Second candidate: openai-compatible with prefer_promote.
    let first =
        MockUpstream::with_reply(Reply::Error(StatusCode::SERVICE_UNAVAILABLE, "down".into()))
            .await;
    let second = MockUpstream::with_reply(Reply::Json(openai_reply("saw it", 5, 2))).await;

    let routes = format!(
        r#"routes:
  - model_name: "multi"
    provider_type: "openai-compatible"
    url: "{first}/v1/chat/completions"
    api_key: "k"
    tool_image_fallback: "placeholder"
    weight: 99
    enabled: true
  - model_name: "multi"
    provider_type: "openai-compatible"
    url: "{second}/v1/chat/completions"
    api_key: "k"
    tool_image_fallback: "prefer_promote"
    weight: 1
    enabled: true"#,
        first = first.url,
        second = second.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, resp) = messages_chat(&server, tool_image_body("multi")).await;
    assert_eq!(
        status, 200,
        "the failover must land on the vision upstream: {resp}"
    );

    // The first upstream saw the placeholder shape; the second received the
    // promoted image.
    let first_hit = first.only_request_at("/v1/chat/completions");
    let first_tool = first_hit.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("tool message");
    assert!(
        first_tool["content"]
            .as_str()
            .unwrap_or_default()
            .contains("[image omitted"),
        "first attempt must degrade to the placeholder: {}",
        first_tool["content"]
    );

    let second_messages = hit_messages(&second, "/v1/chat/completions").await;
    let tool_idx = second_messages
        .iter()
        .position(|m| m["role"] == "tool")
        .expect("tool message");
    let lift = &second_messages[tool_idx + 1];
    assert_eq!(
        lift["content"][0]["type"], "image_url",
        "second attempt must receive the promoted image"
    );
}

// =============================================================================
// OpenAI-side inbound (tool message with image_url parts) → Anthropic upstream
// =============================================================================

#[tokio::test]
async fn openai_inbound_tool_message_image_reaches_anthropic_upstream_promoted() {
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("seen", 5, 2))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    tool_image_fallback: "prefer_promote"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "m",
        "messages": [
            { "role": "user", "content": "screenshot please" },
            { "role": "assistant", "content": null, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": { "name": "shot", "arguments": "{}" }
            }]},
            { "role": "tool", "tool_call_id": "call_1", "content": [
                { "type": "text", "text": "captured:" },
                { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{PNG_B64}") } }
            ]},
            { "role": "user", "content": "what is it?" }
        ]
    });

    let (status, resp) = server.chat(body).await;
    assert_eq!(status, 200, "body: {resp}");

    let hit = upstream.only_request_at("/v1/messages");
    let messages = hit.body["messages"].as_array().expect("messages");
    let result_idx = messages
        .iter()
        .position(|m| {
            m["content"]
                .as_array()
                .map(|c| c.iter().any(|b| b["type"] == "tool_result"))
                .unwrap_or(false)
        })
        .expect("tool_result");
    let blocks = messages[result_idx]["content"].as_array().expect("blocks");
    assert_eq!(blocks[0]["type"], "tool_result");
    assert_eq!(blocks[1]["type"], "image", "image block after tool_result");
    assert_eq!(blocks[1]["source"]["data"], PNG_B64);
    // The following user turn must come after, as its own message.
    assert_eq!(messages[result_idx + 1]["role"], "user");
}

#[tokio::test]
async fn openai_inbound_tool_message_image_placeholder_keeps_tool_result_text_only() {
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("ok", 5, 2))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    tool_image_fallback: "placeholder"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "m",
        "messages": [
            { "role": "user", "content": "screenshot please" },
            { "role": "assistant", "content": null, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": { "name": "shot", "arguments": "{}" }
            }]},
            { "role": "tool", "tool_call_id": "call_1", "content": [
                { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{PNG_B64}") } }
            ]}
        ]
    });

    let (status, resp) = server.chat(body).await;
    assert_eq!(status, 200, "body: {resp}");

    let hit = upstream.only_request_at("/v1/messages");
    let rendered = serde_json::to_string(&hit.body).unwrap();
    assert!(rendered.contains("[image omitted"), "{rendered}");
    assert!(!rendered.contains(PNG_B64), "{rendered}");
}

#[tokio::test]
async fn openai_inbound_tool_message_image_promotes_on_anthropic_by_default() {
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("unused", 1, 1))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "m",
        "messages": [
            { "role": "user", "content": "screenshot please" },
            { "role": "assistant", "content": null, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": { "name": "shot", "arguments": "{}" }
            }]},
            { "role": "tool", "tool_call_id": "call_1", "content": [
                { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{PNG_B64}") } }
            ]}
        ]
    });

    let (status, resp) = server.chat(body).await;
    assert_eq!(status, 200, "body: {resp}");

    let hit = upstream.only_request_at("/v1/messages");
    let msgs = hit.body["messages"].as_array().expect("messages");
    let tool_msg = msgs
        .iter()
        .find(|m| {
            m["content"]
                .as_array()
                .map(|c| c.iter().any(|b| b["type"] == "tool_result"))
                .unwrap_or(false)
        })
        .expect("tool_result message");
    let blocks = tool_msg["content"].as_array().expect("blocks");
    assert_eq!(blocks[0]["type"], "tool_result");
    assert_eq!(blocks[1]["type"], "image");
    assert_eq!(blocks[1]["source"]["data"], PNG_B64);
}

#[tokio::test]
async fn openai_inbound_url_tool_image_degrades_on_anthropic_without_reject() {
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("unused", 1, 1))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "m",
        "messages": [
            { "role": "user", "content": "screenshot please" },
            { "role": "assistant", "content": null, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": { "name": "shot", "arguments": "{}" }
            }]},
            { "role": "tool", "tool_call_id": "call_1", "content": [
                { "type": "image_url", "image_url": { "url": "https://example.com/shot.png" } }
            ]}
        ]
    });

    // Anthropic's wire cannot take a URL image; a degrading policy turns it
    // into the placeholder instead of 422ing the conversation.
    let (status, resp) = server.chat(body).await;
    assert_eq!(status, 200, "body: {resp}");
    let rendered = serde_json::to_string(&upstream.only_request_at("/v1/messages").body).unwrap();
    assert!(rendered.contains("[image omitted"), "{rendered}");
    assert!(!rendered.contains("example.com/shot.png"), "{rendered}");
}

#[tokio::test]
async fn openai_inbound_tool_message_image_reject_config_422s_on_anthropic() {
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("unused", 1, 1))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    tool_image_fallback: "reject"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "m",
        "messages": [
            { "role": "user", "content": "screenshot please" },
            { "role": "assistant", "content": null, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": { "name": "shot", "arguments": "{}" }
            }]},
            { "role": "tool", "tool_call_id": "call_1", "content": [
                { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{PNG_B64}") } }
            ]}
        ]
    });

    let (status, resp) = server.chat(body).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "body: {resp}");
    assert!(upstream.recorded().is_empty());
}

// =============================================================================
// Helpers
// =============================================================================

/// A compat route with optional `tool_image_fallback`.
fn compat_route_placeholder(model: &str, upstream: &str, fallback: Option<&str>) -> String {
    let fallback_line = match fallback {
        Some(f) => format!("    tool_image_fallback: \"{f}\"\n"),
        None => String::new(),
    };
    format!(
        r#"routes:
  - model_name: "{model}"
    provider_type: "openai-compatible"
    url: "{upstream}/v1/chat/completions"
    api_key: "test-key"
{fallback_line}    enabled: true"#,
        upstream = upstream
    )
}

/// The recorded request's message array, asserted to be exactly one request.
async fn hit_messages(upstream: &MockUpstream, needle: &str) -> Vec<Value> {
    let hit = upstream.only_request_at(needle);
    hit.body["messages"].as_array().cloned().expect("messages")
}
