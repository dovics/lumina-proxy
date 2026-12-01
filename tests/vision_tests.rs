//! Vision / multi-modal tests (ROADMAP §3.4).
//!
//! The historical bug: `MessageContent::as_string()` took only the `text`
//! parts of an array, so an `image_url` block vanished without a trace and a
//! question about a picture got answered as if no picture existed. Every test
//! here pins one direction of that fix:
//!
//! 1. A request with an image must reach the upstream in *that provider's*
//!    wire format (asserted on the recorded upstream request, not on
//!    intermediate structs).
//! 2. A provider that cannot express the image must make the loss visible —
//!    an explicit 422 from the proxy, never a silently narrowed request.

mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};

/// A tiny valid PNG (1x1 transparent pixel), base64-encoded.
const PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

/// A user message carrying text and an OpenAI-style base64 image part.
fn vision_body(model: &str) -> Value {
    json!({
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "What is in this image?" },
                {
                    "type": "image_url",
                    "image_url": { "url": format!("data:image/png;base64,{PNG_B64}") }
                }
            ]
        }]
    })
}

// =============================================================================
// openai-compatible: the passthrough provider must receive the parts verbatim
// =============================================================================

#[tokio::test]
async fn openai_compatible_receives_image_parts_intact() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("a red square", 9, 4))).await;
    let server = TestServer::single_route("vision", &upstream.url).await;

    let (status, body) = server.chat(vision_body("vision")).await;
    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["choices"][0]["message"]["content"], "a red square");

    // Passthrough: the content array must arrive exactly as the client sent
    // it — text and image parts, in order, untouched.
    let hit = upstream.only_request_at("/v1/chat/completions");
    let content = hit.body["messages"][0]["content"]
        .as_array()
        .expect("array");
    assert_eq!(content[0]["type"], "text");
    assert_eq!(content[0]["text"], "What is in this image?");
    assert_eq!(content[1]["type"], "image_url");
    assert_eq!(
        content[1]["image_url"]["url"],
        format!("data:image/png;base64,{PNG_B64}")
    );
}

// =============================================================================
// anthropic upstream: base64 data URL must become an image source block
// =============================================================================

#[tokio::test]
async fn anthropic_upstream_receives_base64_image_source_block() {
    let upstream =
        MockUpstream::with_reply(Reply::Json(anthropic_reply("it is a pixel", 12, 5))).await;

    let routes = format!(
        r#"routes:
  - model_name: "claude-vision"
    upstream_model: "claude-sonnet-4-5"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, body) = server.chat(vision_body("claude-vision")).await;
    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["choices"][0]["message"]["content"], "it is a pixel");

    let hit = upstream.only_request_at("/v1/messages");
    let content = hit.body["messages"][0]["content"]
        .as_array()
        .expect("blocks");
    assert_eq!(content[0]["type"], "text");
    assert_eq!(content[0]["text"], "What is in this image?");
    assert_eq!(content[1]["type"], "image");
    assert_eq!(content[1]["source"]["type"], "base64");
    assert_eq!(content[1]["source"]["media_type"], "image/png");
    assert_eq!(content[1]["source"]["data"], PNG_B64);
}

// =============================================================================
// anthropic upstream: plain http(s) URLs cannot be represented → explicit 422
// =============================================================================

#[tokio::test]
async fn anthropic_upstream_rejects_url_images_instead_of_dropping_them() {
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("unused", 1, 1))).await;

    let routes = format!(
        r#"routes:
  - model_name: "claude-vision"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "claude-vision",
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "describe" },
                { "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } }
            ]
        }]
    });

    let (status, resp) = server.chat(body).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "body: {resp}");
    let message = resp["error"].as_str().expect("error message");
    assert!(
        message.contains("Anthropic"),
        "error should name the provider limit: {message}"
    );

    // The failure is ours, not the upstream's: the request must never have
    // been forwarded, because forwarding it would have meant dropping the
    // image and pretending everything was fine.
    assert!(
        upstream.recorded().is_empty(),
        "the request must not be forwarded to the upstream"
    );
}

// =============================================================================
// gemini upstream: base64 data URL must become inlineData
// =============================================================================

#[tokio::test]
async fn gemini_upstream_receives_inline_data_part() {
    let upstream = MockUpstream::with_reply(Reply::Json(gemini_reply("a tiny dot", 8, 3))).await;

    let routes = format!(
        r#"routes:
  - model_name: "gemini-vision"
    upstream_model: "gemini-2.5-flash"
    provider_type: "gemini"
    base_url: "{url}"
    api_key: "g-key"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, body) = server.chat(vision_body("gemini-vision")).await;
    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["choices"][0]["message"]["content"], "a tiny dot");

    let hit = upstream.only_request_at(":generateContent");
    let parts = hit.body["contents"][0]["parts"].as_array().expect("parts");
    assert_eq!(parts[0]["text"], "What is in this image?");
    assert_eq!(parts[1]["inlineData"]["mimeType"], "image/png");
    assert_eq!(parts[1]["inlineData"]["data"], PNG_B64);
}

// =============================================================================
// gemini upstream: http(s) URLs map to fileData (Gemini fetches them itself)
// =============================================================================

#[tokio::test]
async fn gemini_upstream_receives_url_images_as_file_data() {
    let upstream = MockUpstream::with_reply(Reply::Json(gemini_reply("a cat", 8, 3))).await;

    let routes = format!(
        r#"routes:
  - model_name: "gemini-vision"
    provider_type: "gemini"
    base_url: "{url}"
    api_key: "g-key"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "gemini-vision",
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "describe" },
                { "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } }
            ]
        }]
    });

    let (status, resp) = server.chat(body).await;
    assert_eq!(status, 200, "body: {resp}");

    let hit = upstream.only_request_at(":generateContent");
    let parts = hit.body["contents"][0]["parts"].as_array().expect("parts");
    assert_eq!(parts[0]["text"], "describe");
    assert_eq!(
        parts[1]["fileData"]["fileUri"],
        "https://example.com/cat.png"
    );
}

// =============================================================================
// ollama upstream: images array carries base64; URL images are rejected
// =============================================================================

#[tokio::test]
async fn ollama_upstream_receives_base64_image_in_images_array() {
    let upstream = MockUpstream::with_reply(Reply::Json(ollama_reply("a red square", 10, 2))).await;

    let routes = format!(
        r#"routes:
  - model_name: "local-vision"
    provider_type: "ollama"
    base_url: "{url}"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, body) = server.chat(vision_body("local-vision")).await;
    assert_eq!(status, 200, "body: {body}");

    let hit = upstream.only_request_at("/api/chat");
    let message = &hit.body["messages"][0];
    assert_eq!(message["content"], "What is in this image?");
    let images = message["images"].as_array().expect("images array");
    assert_eq!(images.len(), 1);
    assert_eq!(images[0], PNG_B64);
}

#[tokio::test]
async fn ollama_upstream_rejects_url_images_instead_of_dropping_them() {
    let upstream = MockUpstream::with_reply(Reply::Json(ollama_reply("unused", 1, 1))).await;

    let routes = format!(
        r#"routes:
  - model_name: "local-vision"
    provider_type: "ollama"
    base_url: "{url}"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "local-vision",
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "describe" },
                { "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } }
            ]
        }]
    });

    let (status, resp) = server.chat(body).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "body: {resp}");
    let message = resp["error"].as_str().expect("error message");
    assert!(
        message.contains("Ollama"),
        "error should name the provider limit: {message}"
    );
    assert!(
        upstream.recorded().is_empty(),
        "the request must not be forwarded to the upstream"
    );
}

// =============================================================================
// Anthropic Messages API inbound: "image" blocks must be parsed, not ignored
// =============================================================================

/// POST an Anthropic Messages request to `/v1/messages`.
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

#[tokio::test]
async fn anthropic_inbound_image_block_reaches_openai_upstream() {
    let upstream =
        MockUpstream::with_reply(Reply::Json(openai_reply("claude saw a dot", 9, 4))).await;

    let routes = format!(
        r#"routes:
  - model_name: "via-messages"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "test-key"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    // A Claude Code style request: Anthropic Messages API with an image block.
    let body = json!({
        "model": "via-messages",
        "max_tokens": 256,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "What is this?" },
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": PNG_B64
                    }
                }
            ]
        }]
    });

    let (status, resp) = messages_chat(&server, body).await;
    assert_eq!(status, 200, "body: {resp}");

    // The image must arrive at the OpenAI upstream as a proper image_url part
    // (a data URL), not be flattened away.
    let hit = upstream.only_request_at("/v1/chat/completions");
    let content = hit.body["messages"][0]["content"]
        .as_array()
        .expect("parts");
    assert_eq!(content[0]["type"], "text");
    assert_eq!(content[0]["text"], "What is this?");
    assert_eq!(content[1]["type"], "image_url");
    assert_eq!(
        content[1]["image_url"]["url"],
        format!("data:image/png;base64,{PNG_B64}")
    );
}

#[tokio::test]
async fn anthropic_inbound_image_reaches_anthropic_upstream_unchanged() {
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("seen", 5, 2))).await;

    let routes = format!(
        r#"routes:
  - model_name: "via-messages"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "via-messages",
        "max_tokens": 256,
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "describe" },
                {
                    "type": "image",
                    "source": { "type": "base64", "media_type": "image/jpeg", "data": "anJwZw==" }
                }
            ]
        }]
    });

    let (status, resp) = messages_chat(&server, body).await;
    assert_eq!(status, 200, "body: {resp}");

    let hit = upstream.only_request_at("/v1/messages");
    let content = hit.body["messages"][0]["content"]
        .as_array()
        .expect("blocks");
    assert_eq!(content[0]["type"], "text");
    assert_eq!(content[1]["type"], "image");
    assert_eq!(content[1]["source"]["type"], "base64");
    assert_eq!(content[1]["source"]["media_type"], "image/jpeg");
    assert_eq!(content[1]["source"]["data"], "anJwZw==");
}

#[tokio::test]
async fn anthropic_inbound_image_inside_tool_result_is_rejected_not_dropped() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("unused", 1, 1))).await;

    let routes = format!(
        r#"routes:
  - model_name: "via-messages"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "test-key"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "via-messages",
        "max_tokens": 256,
        "messages": [
            { "role": "user", "content": "take a screenshot" },
            { "role": "assistant", "content": [
                { "type": "tool_use", "id": "toolu_1", "name": "screenshot", "input": {} }
            ]},
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "toolu_1", "content": [
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": PNG_B64 } }
                ]}
            ]}
        ]
    });

    let (status, resp) = messages_chat(&server, body).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "body: {resp}");
    let message = resp["error"]["message"].as_str().expect("error message");
    assert!(
        message.contains("tool_result"),
        "error should name the tool_result limit: {message}"
    );
    assert!(
        upstream.recorded().is_empty(),
        "the request must not be forwarded to the upstream"
    );
}

// =============================================================================
// Responses API inbound: input_image parts must survive the conversion
// =============================================================================

#[tokio::test]
async fn responses_api_input_image_reaches_openai_upstream() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("a red square", 9, 4))).await;
    let server = TestServer::single_route("vision", &upstream.url).await;

    let body = json!({
        "model": "vision",
        "input": [
            {
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "What is in this image?" },
                    { "type": "input_image", "image_url": format!("data:image/png;base64,{PNG_B64}") }
                ]
            }
        ]
    });

    let resp = server
        .client
        .post(server.url("/v1/responses"))
        .json(&body)
        .send()
        .await
        .unwrap();
    let status = resp.status();
    let resp_body: Value = resp.json().await.unwrap_or(Value::Null);
    assert_eq!(status, 200, "body: {resp_body}");

    let hit = upstream.only_request_at("/v1/chat/completions");
    let content = hit.body["messages"][0]["content"]
        .as_array()
        .expect("parts");
    assert_eq!(content[0]["type"], "text");
    assert_eq!(content[0]["text"], "What is in this image?");
    assert_eq!(content[1]["type"], "image_url");
    assert_eq!(
        content[1]["image_url"]["url"],
        format!("data:image/png;base64,{PNG_B64}")
    );
}

// =============================================================================
// Streaming: vision requests must work on the streaming path too
// =============================================================================

#[tokio::test]
async fn anthropic_upstream_streaming_with_image() {
    let upstream = MockUpstream::with_reply(anthropic_sse(&["a red", " square"], 12, 5)).await;

    let routes = format!(
        r#"routes:
  - model_name: "claude-vision"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-test"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let mut body = vision_body("claude-vision");
    body["stream"] = json!(true);

    let (status, text) = server.stream(body).await;
    assert_eq!(status, StatusCode::OK, "body: {text}");
    assert!(text.contains("\"content\":\"a red\""), "body was: {text}");
    assert!(text.contains("\"content\":\" square\""), "body was: {text}");
    assert!(text.contains("data: [DONE]"), "body was: {text}");

    let hit = upstream.only_request_at("/v1/messages");
    let content = hit.body["messages"][0]["content"]
        .as_array()
        .expect("blocks");
    assert_eq!(content[1]["type"], "image", "image must be on the wire");
    assert_eq!(content[1]["source"]["data"], PNG_B64);
}

// =============================================================================
// Failover: a provider that cannot express the image must not kill the request
// when the model's other upstream can
// =============================================================================

#[tokio::test]
async fn image_fails_over_from_text_only_to_vision_upstream() {
    // First candidate is anthropic (cannot represent an http URL image); the
    // second is openai-compatible (forwards it). The request must succeed.
    let anthropic_upstream =
        MockUpstream::with_reply(Reply::Json(anthropic_reply("unused", 1, 1))).await;
    let openai_upstream = MockUpstream::with_reply(Reply::Json(openai_reply("saw it", 5, 2))).await;

    let routes = format!(
        r#"routes:
  - model_name: "multi"
    provider_type: "anthropic"
    base_url: "{anthropic}"
    api_key: "sk-ant"
    weight: 1
    enabled: true
  - model_name: "multi"
    provider_type: "openai-compatible"
    url: "{openai}/v1/chat/completions"
    api_key: "test-key"
    weight: 1
    enabled: true"#,
        anthropic = anthropic_upstream.url,
        openai = openai_upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "multi",
        "messages": [{
            "role": "user",
            "content": [
                { "type": "text", "text": "describe" },
                { "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } }
            ]
        }]
    });

    let (status, resp) = server.chat(body).await;
    assert_eq!(status, 200, "body: {resp}");
    assert_eq!(resp["choices"][0]["message"]["content"], "saw it");

    // The anthropic upstream must never have seen the request.
    assert!(anthropic_upstream.recorded().is_empty());
    let hit = openai_upstream.only_request_at("/v1/chat/completions");
    assert_eq!(
        hit.body["messages"][0]["content"][1]["image_url"]["url"],
        "https://example.com/cat.png"
    );
}
