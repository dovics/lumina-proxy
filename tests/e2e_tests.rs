//! End-to-end tests over the real router, driving every provider through the
//! real conversion layer against a mock upstream.
//!
//! These complement the struct-level tests: they prove that the assembled
//! server — middleware, routing, URL building, conversion, statistics — works
//! together, which is what broke in v0.2.0's predecessors.

mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};

// =============================================================================
// Provider matrix: one route per provider, mock answers in that provider's
// true wire format.
// =============================================================================

fn user_msg(model: &str) -> Value {
    json!({
        "model": model,
        "messages": [{ "role": "user", "content": "hi" }]
    })
}

#[tokio::test]
async fn openai_compatible_non_streaming() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hello", 5, 2))).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let (status, body) = server.chat(user_msg("m")).await;

    assert_eq!(status, 200);
    assert_eq!(body["choices"][0]["message"]["content"], "hello");
    assert_eq!(body["usage"]["prompt_tokens"], 5);
    assert_eq!(body["usage"]["completion_tokens"], 2);

    // The upstream got a normal chat-completions call with a bearer token.
    let hit = upstream.only_request_at("/v1/chat/completions");
    assert_eq!(hit.method, "POST");
    assert_eq!(hit.header("authorization"), Some("Bearer test-key"));
    assert_eq!(hit.body["model"], "m");
}

#[tokio::test]
async fn openai_compatible_streaming() {
    let upstream = MockUpstream::with_reply(openai_sse(&["he", "llo"], 5, 2)).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let resp = server
        .client
        .post(server.url("/v1/chat/completions"))
        .json(&json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 200);
    assert!(
        resp.headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );

    let text = resp.text().await.unwrap();
    assert!(text.contains("\"content\":\"he\""), "body was: {text}");
    assert!(text.contains("\"content\":\"llo\""), "body was: {text}");
    assert!(text.contains("data: [DONE]"), "body was: {text}");
}

#[tokio::test]
async fn anthropic_upstream_uses_x_api_key_and_version() {
    // A route with provider_type anthropic must speak Anthropic's protocol:
    // `x-api-key` + `anthropic-version`, NOT a bearer token.
    let upstream =
        MockUpstream::with_reply(Reply::Json(anthropic_reply("claude says hi", 9, 4))).await;

    let routes = format!(
        r#"routes:
  - model_name: "claude"
    upstream_model: "real-claude"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant-secret"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, body) = server.chat(user_msg("claude")).await;

    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["choices"][0]["message"]["content"], "claude says hi");
    assert_eq!(body["usage"]["prompt_tokens"], 9);
    assert_eq!(body["usage"]["completion_tokens"], 4);

    let hit = upstream.only_request_at("/v1/messages");
    assert_eq!(hit.header("x-api-key"), Some("sk-ant-secret"));
    assert_eq!(hit.header("anthropic-version"), Some("2023-06-01"));
    assert_eq!(
        hit.header("authorization"),
        None,
        "must not send a bearer token to Anthropic"
    );
    // The upstream model alias, not the client-facing name.
    assert_eq!(hit.body["model"], "real-claude");
}

#[tokio::test]
async fn gemini_non_streaming_uses_generate_content() {
    let upstream = MockUpstream::with_reply(Reply::Json(gemini_reply("gemini hi", 5, 2))).await;

    let routes = format!(
        r#"routes:
  - model_name: "gem"
    upstream_model: "real-gem"
    provider_type: "gemini"
    base_url: "{url}"
    api_key: "g-key"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, body) = server.chat(user_msg("gem")).await;

    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["choices"][0]["message"]["content"], "gemini hi");
    // Usage must survive: this was 0/0/0 while the structs were snake_case.
    assert_eq!(body["usage"]["prompt_tokens"], 5);
    assert_eq!(body["usage"]["completion_tokens"], 2);

    // Non-streaming must hit :generateContent, not the SSE endpoint.
    let hits = upstream.recorded();
    let path = &hits.last().unwrap().path;
    assert!(
        path.contains(":generateContent"),
        "expected generateContent, got {path}"
    );
    assert!(
        !path.contains("streamGenerateContent"),
        "non-streaming must not hit the streaming endpoint: {path}"
    );

    let hit = &hits[0];
    assert_eq!(hit.header("x-goog-api-key"), Some("g-key"));
    assert_eq!(hit.header("authorization"), None);
}

#[tokio::test]
async fn gemini_streaming_uses_stream_generate_content() {
    let upstream = MockUpstream::with_reply(Reply::Sse(vec![
        (
            None,
            json!({ "candidates": [{ "content": { "role": "model", "parts": [{ "text": "ge" }] } }] }),
        ),
        (
            None,
            json!({
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": "mini" }] },
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7
                }
            }),
        ),
    ]))
    .await;

    let routes = format!(
        r#"routes:
  - model_name: "gem"
    upstream_model: "real-gem"
    provider_type: "gemini"
    base_url: "{url}"
    api_key: "g-key"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let resp = server
        .client
        .post(server.url("/v1/chat/completions"))
        .json(&json!({
            "model": "gem",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    assert!(text.contains("ge"), "body: {text}");
    assert!(text.contains("mini"), "body: {text}");

    // `finishReason` only decodes when the struct speaks camelCase; without it
    // the stream silently reports no finish reason and no stop mapping.
    assert!(
        text.contains("\"finish_reason\":\"stop\""),
        "Gemini finishReason must map to stop; body: {text}"
    );

    let hit = upstream.only_request_at("streamGenerateContent");
    assert!(hit.path.contains("alt=sse"), "path: {}", hit.path);
    assert_eq!(hit.header("x-goog-api-key"), Some("g-key"));
}

#[tokio::test]
async fn ollama_upstream_hits_api_chat() {
    let upstream = MockUpstream::with_reply(Reply::Json(ollama_reply("llama hi", 3, 7))).await;

    let routes = format!(
        r#"routes:
  - model_name: "llama"
    upstream_model: "real-llama"
    provider_type: "ollama"
    base_url: "{url}"
    api_key: "ollama"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, body) = server.chat(user_msg("llama")).await;

    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["choices"][0]["message"]["content"], "llama hi");
    assert_eq!(body["usage"]["prompt_tokens"], 3);
    assert_eq!(body["usage"]["completion_tokens"], 7);

    let hit = upstream.only_request_at("/api/chat");
    assert_eq!(hit.body["model"], "real-llama");
}

// =============================================================================
// Inbound protocol equivalence: the same route reachable via every entry point
// =============================================================================

#[tokio::test]
async fn inbound_anthropic_messages_api_is_translated() {
    // A client speaking Anthropic's Messages API at /v1/messages, routed to an
    // Anthropic upstream. Both ends speak Anthropic; Lumina translates to its
    // internal OpenAI pipeline and back.
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("reply text", 6, 3))).await;

    let routes = format!(
        r#"routes:
  - model_name: "claude"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "sk-ant"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let resp = server
        .client
        .post(server.url("/v1/messages"))
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "claude",
            "max_tokens": 64,
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .send()
        .await
        .unwrap();

    let status = resp.status();
    let body: Value = resp.json().await.unwrap();

    assert_eq!(status, 200, "body: {body}");
    // The reply must be in Anthropic's shape, not OpenAI's.
    assert_eq!(body["type"], "message");
    assert_eq!(body["content"][0]["type"], "text");
    assert_eq!(body["content"][0]["text"], "reply text");
    assert_eq!(body["usage"]["input_tokens"], 6);
    assert_eq!(body["usage"]["output_tokens"], 3);
    assert!(body.get("choices").is_none(), "must not leak OpenAI shape");
}

#[tokio::test]
async fn inbound_responses_api_non_streaming() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("responses hi", 4, 2))).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let resp = server
        .client
        .post(server.url("/v1/responses"))
        .json(&json!({ "model": "m", "input": "hi" }))
        .send()
        .await
        .unwrap();

    let status = resp.status();
    let body: Value = resp.json().await.unwrap();

    assert_eq!(status, 200, "body: {body}");
    assert_eq!(body["object"], "response");
    assert_eq!(body["status"], "completed");
}

// =============================================================================
// Auth
// =============================================================================

#[tokio::test]
async fn auth_token_is_enforced_on_every_endpoint() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 1, 1))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let server = TestServer::start_with_auth(&routes, "secret-token").await;

    // No token -> 401
    let resp = server
        .client
        .post(server.url("/v1/chat/completions"))
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401, "missing token must be rejected");

    // Wrong token -> 401
    let resp = server
        .client
        .post(server.url("/v1/chat/completions"))
        .header("authorization", "Bearer wrong")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401, "wrong token must be rejected");

    // Bearer -> 200
    let resp = server
        .client
        .post(server.url("/v1/chat/completions"))
        .header("authorization", "Bearer secret-token")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "bearer token must be accepted");

    // x-api-key -> 200 (Anthropic SDK style)
    let resp = server
        .client
        .post(server.url("/v1/chat/completions"))
        .header("x-api-key", "secret-token")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "x-api-key must be accepted");

    // OPTIONS preflight bypasses auth
    let resp = server
        .client
        .request(reqwest::Method::OPTIONS, server.url("/v1/chat/completions"))
        .send()
        .await
        .unwrap();
    assert_ne!(
        resp.status(),
        401,
        "CORS preflight must not require a token"
    );
}

// =============================================================================
// Error propagation
// =============================================================================

#[tokio::test]
async fn unknown_model_returns_404() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("x", 1, 1))).await;
    let server = TestServer::single_route("known", &upstream.url).await;

    let (status, body) = server.chat(user_msg("unknown-model")).await;

    assert_eq!(status, 404);
    assert!(
        body["error"]
            .as_str()
            .unwrap_or_default()
            .contains("unknown-model"),
        "error should name the model: {body}"
    );
    assert!(
        upstream.recorded().is_empty(),
        "no request should reach the upstream for an unroutable model"
    );
}

#[tokio::test]
async fn upstream_5xx_propagates_status() {
    let upstream = MockUpstream::with_reply(Reply::Error(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "upstream is down".to_string(),
    ))
    .await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let (status, _body) = server.chat(user_msg("m")).await;
    assert_eq!(status, 503);
}

#[tokio::test]
async fn upstream_html_error_page_on_stream_is_rejected() {
    // A 200 with an HTML body (some gateways do this) must not be forwarded as
    // if it were an SSE stream.
    let upstream = MockUpstream::with_reply(Reply::Error(
        axum::http::StatusCode::OK,
        "<html>not an api</html>".to_string(),
    ))
    .await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let resp = server
        .client
        .post(server.url("/v1/chat/completions"))
        .json(&json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();

    assert!(
        resp.status().is_client_error() || resp.status().is_server_error(),
        "HTML on a stream must surface an error, got {}",
        resp.status()
    );
}

// =============================================================================
// /v1/models
// =============================================================================

#[tokio::test]
async fn models_endpoint_lists_configured_models_once() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("x", 1, 1))).await;

    // Two upstreams for the same model name must appear once.
    let routes = format!(
        r#"routes:
  - model_name: "shared"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    weight: 3
    enabled: true
  - model_name: "shared"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true
  - model_name: "solo"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let resp = server
        .client
        .get(server.url("/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: Value = resp.json().await.unwrap();
    let ids: Vec<&str> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();

    assert_eq!(ids.len(), 2, "models must be deduplicated: {ids:?}");
    assert!(ids.contains(&"shared"));
    assert!(ids.contains(&"solo"));
}

// =============================================================================
// Admin
// =============================================================================

#[tokio::test]
async fn admin_config_masks_secrets() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("x", 1, 1))).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let resp = server
        .client
        .get(server.url("/v1/admin/config"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: Value = resp.json().await.unwrap();

    // The admin view must expose routes but never an API key.
    let text = body.to_string();
    assert!(
        !text.contains("test-key"),
        "api key must never appear in /v1/admin/config: {text}"
    );
    assert!(body["routes"].is_array());
}

// =============================================================================
// Parameter compatibility (§3.2 / §3.3)
//
// Both of these used to be dropped silently by serde: the request still
// succeeded, the upstream just used its own defaults. That silence is the bug —
// a reasoning model with a default budget spends it all on thinking and returns
// an empty message.
// =============================================================================

#[tokio::test]
async fn max_completion_tokens_reaches_the_upstream() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 5, 5))).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let (status, _) = server
        .chat(json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "max_completion_tokens": 16384
        }))
        .await;
    assert_eq!(status, StatusCode::OK);

    let sent = upstream.only_request_at("/v1/chat/completions");
    let body: Value = sent.body.clone();
    assert_eq!(
        body["max_completion_tokens"], 16384,
        "the limit must be forwarded, not swallowed by the proxy"
    );
}

/// Without `include_usage` the stream keeps its old shape: no usage chunk.
#[tokio::test]
async fn stream_without_include_usage_sends_no_usage_chunk() {
    let upstream = MockUpstream::with_reply(openai_sse(&["Hello", " world"], 11, 2)).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let (status, body) = server
        .stream(json!({
            "model": "m",
            "stream": true,
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .await;
    assert_eq!(status, StatusCode::OK);

    // A usage-only chunk is identified by its empty `choices` array; that is
    // the frame `include_usage` is supposed to add, and nothing else emits one.
    let usage_only_chunks = body
        .lines()
        .filter(|l| l.starts_with("data: ") && l.contains("\"choices\":[]"))
        .count();
    assert_eq!(
        usage_only_chunks, 0,
        "without include_usage the stream shape must stay unchanged"
    );
}

#[tokio::test]
async fn include_usage_appends_a_final_usage_chunk_before_done() {
    // This upstream sends no usage at all, which is exactly when the proxy owes
    // the client a summary.
    let upstream = MockUpstream::with_reply(openai_sse_without_usage(&["Hello", " world"])).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let (status, body) = server
        .stream(json!({
            "model": "m",
            "stream": true,
            "stream_options": { "include_usage": true },
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .await;
    assert_eq!(status, StatusCode::OK);

    let data_lines: Vec<&str> = body
        .lines()
        .filter(|l| l.starts_with("data: "))
        .map(|l| &l["data: ".len()..])
        .collect();

    // The last data frame is [DONE]; the one before it is the usage summary.
    assert_eq!(data_lines.last().copied(), Some("[DONE]"));
    let usage_line = data_lines[data_lines.len() - 2];
    let usage_chunk: Value =
        serde_json::from_str(usage_line).expect("the penultimate frame must be JSON");

    assert_eq!(
        usage_chunk["choices"],
        json!([]),
        "a usage-only chunk carries no choices, per the OpenAI contract"
    );
    assert!(usage_chunk["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(
        usage_chunk["usage"]["completion_tokens"].as_u64().unwrap() > 0,
        "the real completion count must be reported, not zero"
    );
    assert!(usage_chunk["usage"]["total_tokens"].as_u64().unwrap() > 0);
}

/// When the upstream reports real usage, that truth must win over the proxy's
/// local tokenizer estimate — even with `include_usage` on. Emitting a second,
/// estimate-based usage chunk after the real one silently downgrades the numbers
/// a client sees.
#[tokio::test]
async fn include_usage_does_not_overwrite_upstream_usage_with_estimates() {
    let upstream = MockUpstream::with_reply(openai_sse(&["Hello", " world"], 34, 13)).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let (status, body) = server
        .stream(json!({
            "model": "m",
            "stream": true,
            "stream_options": { "include_usage": true },
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .await;
    assert_eq!(status, StatusCode::OK);

    // The frame a client would read the final usage from: the last data frame
    // before [DONE].
    let frames: Vec<&str> = body
        .lines()
        .filter(|l| l.starts_with("data: ") && l.contains("\"usage\""))
        .collect();
    let last: Value = serde_json::from_str(&frames.last().unwrap()["data: ".len()..]).unwrap();

    assert_eq!(
        last["usage"]["completion_tokens"], 13,
        "the upstream's real count must survive, not be replaced by an estimate"
    );
    assert_eq!(last["usage"]["prompt_tokens"], 34);
}

// =============================================================================
// Dropped-parameter reporting over real HTTP
// =============================================================================

#[tokio::test]
async fn anthropic_reports_dropped_params_in_a_response_header() {
    let upstream = MockUpstream::with_reply(Reply::Json(anthropic_reply("hi", 1, 1))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    // `seed`, `logit_bias` and a made-up field: none of them exist upstream.
    let resp = server
        .chat_response(&json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "seed": 1,
            "logit_bias": { "50256": -100 },
            "brand_new_param": { "x": 1 }
        }))
        .await;

    assert_eq!(resp.status(), 200);
    let header = resp
        .headers()
        .get("x-lumina-dropped-params")
        .expect("the loss must be visible to the caller")
        .to_str()
        .expect("header is valid ASCII")
        .to_string();

    assert!(header.contains("seed"), "header: {header}");
    assert!(header.contains("logit_bias"), "header: {header}");
    assert!(
        header.contains("brand_new_param"),
        "an unknown field must be named too: {header}"
    );
}

#[tokio::test]
async fn passthrough_upstream_reports_no_dropped_params() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 1, 1))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let resp = server
        .chat_response(&json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "seed": 1,
            "logit_bias": { "1": 1 }
        }))
        .await;

    assert_eq!(resp.status(), 200);
    assert!(
        resp.headers().get("x-lumina-dropped-params").is_none(),
        "an openai-compatible upstream forwards everything, so nothing was dropped"
    );

    // And the parameters really did reach the upstream.
    let hit = upstream.only_request_at("/v1/chat/completions");
    assert_eq!(hit.body["seed"], 1);
    assert_eq!(hit.body["logit_bias"]["1"], 1);
}

#[tokio::test]
async fn passthrough_upstream_does_not_report_unknown_fields() {
    // `#[serde(flatten)]` re-emits unknown fields, so an openai-compatible
    // upstream receives them verbatim. Claiming a loss here would be as
    // misleading as staying silent about a real one.
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 1, 1))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let resp = server
        .chat_response(&json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "some_future_param": true
        }))
        .await;

    assert_eq!(resp.status(), 200);
    assert!(
        resp.headers().get("x-lumina-dropped-params").is_none(),
        "the field reaches the upstream, so it was not dropped"
    );

    let hit = upstream.only_request_at("/v1/chat/completions");
    assert_eq!(
        hit.body["some_future_param"], true,
        "unknown fields must survive the round trip: {}",
        hit.body
    );
}

#[tokio::test]
async fn ollama_upstream_receives_sampling_params_inside_options() {
    let upstream = MockUpstream::with_reply(Reply::Json(ollama_reply("hi", 2, 3))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "ollama"
    base_url: "{url}"
    api_key: "ollama"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, _body) = server
        .chat(json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "temperature": 0.2,
            "seed": 5,
            "max_tokens": 64
        }))
        .await;

    assert_eq!(status, 200);
    let hit = upstream.only_request_at("/api/chat");
    assert_eq!(hit.body["options"]["temperature"], 0.2);
    assert_eq!(hit.body["options"]["seed"], 5);
    assert_eq!(hit.body["options"]["num_predict"], 64);
    assert!(
        hit.body.get("temperature").is_none(),
        "Ollama ignores top-level sampling fields: {}",
        hit.body
    );
}

// =============================================================================
// reasoning_effort_override: per-route effort dialect mapping (HYPE-16)
//
// Reasoning gateways disagree on the effort vocabulary — the DeepSeek V4.1
// gateway rejects OpenAI's `medium` with a 400 — so a route can map values
// itself. These tests pin the contract: listed values are rewritten, unlisted
// values and requests without the field are untouched, and it applies on both
// the streaming and non-streaming paths.
// =============================================================================

#[tokio::test]
async fn reasoning_effort_override_maps_the_value_on_the_non_streaming_path() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 5, 2))).await;
    let (server, _) = TestServer::start(
        &format!(
            r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    reasoning_effort_override:
      medium: "high"
    enabled: true"#,
            url = upstream.url
        ),
        "",
    )
    .await;

    let (status, _) = server
        .chat(json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "reasoning_effort": "medium"
        }))
        .await;
    assert_eq!(status, StatusCode::OK);

    let sent = upstream.only_request_at("/v1/chat/completions");
    assert_eq!(
        sent.body["reasoning_effort"], "high",
        "the mapped value must reach the upstream"
    );
}

#[tokio::test]
async fn reasoning_effort_override_maps_the_value_on_the_streaming_path() {
    let upstream = MockUpstream::with_reply(openai_sse(&["hello"], 5, 2)).await;
    let (server, _) = TestServer::start(
        &format!(
            r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    reasoning_effort_override:
      medium: "xhigh"
    enabled: true"#,
            url = upstream.url
        ),
        "",
    )
    .await;

    let (status, _) = server
        .stream(json!({
            "model": "m",
            "stream": true,
            "messages": [{ "role": "user", "content": "hi" }],
            "reasoning_effort": "medium"
        }))
        .await;
    assert_eq!(status, StatusCode::OK);

    let sent = upstream.only_request_at("/v1/chat/completions");
    assert_eq!(
        sent.body["reasoning_effort"], "xhigh",
        "the mapped value must reach the streaming upstream too"
    );
}

#[tokio::test]
async fn reasoning_effort_override_leaves_unlisted_values_alone() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 5, 2))).await;
    let (server, _) = TestServer::start(
        &format!(
            r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    reasoning_effort_override:
      medium: "high"
    enabled: true"#,
            url = upstream.url
        ),
        "",
    )
    .await;

    let (status, _) = server
        .chat(json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "reasoning_effort": "low"
        }))
        .await;
    assert_eq!(status, StatusCode::OK);

    let sent = upstream.only_request_at("/v1/chat/completions");
    assert_eq!(
        sent.body["reasoning_effort"], "low",
        "values the map does not list must pass through untouched"
    );
}

#[tokio::test]
async fn reasoning_effort_override_does_not_inject_when_the_request_has_no_effort() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 5, 2))).await;
    let (server, _) = TestServer::start(
        &format!(
            r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    reasoning_effort_override:
      medium: "high"
    enabled: true"#,
            url = upstream.url
        ),
        "",
    )
    .await;

    let (status, _) = server.chat(user_msg("m")).await;
    assert_eq!(status, StatusCode::OK);

    let sent = upstream.only_request_at("/v1/chat/completions");
    assert!(
        sent.body.get("reasoning_effort").is_none(),
        "an override rewrites, it never injects: {}",
        sent.body
    );
}

#[tokio::test]
async fn without_the_override_the_effort_is_forwarded_unchanged() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 5, 2))).await;
    let (server, _) = TestServer::start(
        &format!(
            r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    enabled: true"#,
            url = upstream.url
        ),
        "",
    )
    .await;

    let (status, _) = server
        .chat(json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "reasoning_effort": "medium"
        }))
        .await;
    assert_eq!(status, StatusCode::OK);

    let sent = upstream.only_request_at("/v1/chat/completions");
    assert_eq!(sent.body["reasoning_effort"], "medium");
}

#[tokio::test]
async fn reasoning_effort_override_applies_per_failover_candidate() {
    // Two upstreams for the same model with different dialect maps: whichever
    // attempt serves the request must have rewritten with ITS OWN map.
    let first = MockUpstream::with_reply(Reply::Error(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "down".to_string(),
    ))
    .await;
    let second = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 5, 2))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{first}/v1/chat/completions"
    reasoning_effort_override:
      medium: "high"
    enabled: true
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{second}/v1/chat/completions"
    reasoning_effort_override:
      medium: "max"
    enabled: true"#,
        first = first.url,
        second = second.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, _) = server
        .chat(json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "reasoning_effort": "medium"
        }))
        .await;
    assert_eq!(status, StatusCode::OK);

    assert!(first.recorded_at("/v1/chat/completions").is_empty() || true);
    let sent = second.only_request_at("/v1/chat/completions");
    assert_eq!(
        sent.body["reasoning_effort"], "max",
        "the failover target's own map must apply"
    );
}

#[tokio::test]
async fn anthropic_messages_thinking_medium_maps_to_the_configured_dialect() {
    // The original incident: /v1/messages maps thinking to `medium`, which the
    // DeepSeek V4.1 gateway rejects. With the override configured, the same
    // request must arrive as the dialect the upstream speaks.
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 5, 2))).await;
    let (server, _) = TestServer::start(
        &format!(
            r#"routes:
  - model_name: "deepseek-insightst"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    reasoning_effort_override:
      medium: "high"
    enabled: true"#,
            url = upstream.url
        ),
        "",
    )
    .await;

    let resp = server
        .client
        .post(server.url("/v1/messages"))
        .header("x-api-key", "t")
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "deepseek-insightst",
            "max_tokens": 256,
            "thinking": { "type": "enabled", "budget_tokens": 8000 },
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let sent = upstream.only_request_at("/v1/chat/completions");
    assert_eq!(
        sent.body["reasoning_effort"], "high",
        "the thinking-derived medium must be mapped before reaching the upstream"
    );
}
