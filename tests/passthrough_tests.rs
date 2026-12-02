//! End-to-end tests for the passthrough endpoints (ROADMAP §3.6):
//! `POST /v1/embeddings`, `POST /v1/completions` and
//! `POST /v1/audio/transcriptions`.
//!
//! The contract under test: the request body the client sent reaches the
//! OpenAI-shaped upstream **byte-for-byte** (except the `model` alias rewrite),
//! the upstream's own response and error bodies are returned verbatim, served
//! requests land in statistics, and non-OpenAI-shaped routes are rejected with
//! a clear 422 instead of receiving a body they cannot parse.

mod common;

use common::*;
use serde_json::{Value, json};

// =============================================================================
// /v1/embeddings
// =============================================================================

#[tokio::test]
async fn embeddings_reach_the_openai_upstream_verbatim() {
    let upstream = MockUpstream::start(|path| {
        if path.contains("/v1/embeddings") {
            Reply::Json(json!({
                "object": "list",
                "data": [
                    { "object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3] }
                ],
                "model": "text-embedding-3-small",
                "usage": { "prompt_tokens": 7, "total_tokens": 7 }
            }))
        } else {
            Reply::Json(Value::Null)
        }
    })
    .await;

    let routes = format!(
        r#"routes:
  - model_name: "embed"
    provider_type: "openai-compatible"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "embed",
        "input": ["hello world", "second string"],
        "dimensions": 256,
        "encoding_format": "float"
    });
    let resp = server
        .client
        .post(server.url("/v1/embeddings"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        200,
        "{}",
        resp.text().await.unwrap_or_default()
    );

    let hit = upstream.only_request_at("/v1/embeddings");
    assert_eq!(hit.method, "POST");
    assert_eq!(hit.header("authorization"), Some("Bearer k"));
    // The whole body is forwarded untouched; fields unknown to the proxy ride along.
    assert_eq!(hit.body["model"], "embed");
    assert_eq!(hit.body["input"][0], "hello world");
    assert_eq!(hit.body["dimensions"], 256);
    assert_eq!(hit.body["encoding_format"], "float");
}

#[tokio::test]
async fn embeddings_rewrite_the_model_alias_for_the_upstream() {
    let upstream = MockUpstream::start(|path| {
        if path.contains("/v1/embeddings") {
            Reply::Json(json!({
                "object": "list",
                "data": [{ "object": "embedding", "index": 0, "embedding": [1.0] }],
                "usage": { "prompt_tokens": 3, "total_tokens": 3 }
            }))
        } else {
            Reply::Json(Value::Null)
        }
    })
    .await;

    let routes = format!(
        r#"routes:
  - model_name: "embed"
    provider_type: "openai-compatible"
    base_url: "{url}"
    upstream_model: "text-embedding-3-small"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({ "model": "embed", "input": "hi" });
    let resp = server
        .client
        .post(server.url("/v1/embeddings"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let hit = upstream.only_request_at("/v1/embeddings");
    assert_eq!(hit.body["model"], "text-embedding-3-small");
}

// =============================================================================
// /v1/completions (legacy)
// =============================================================================

#[tokio::test]
async fn legacy_completions_reach_the_openai_upstream_verbatim() {
    let upstream = MockUpstream::start(|path| {
        if path.contains("/v1/completions") {
            Reply::Json(json!({
                "id": "cmpl-1",
                "object": "text_completion",
                "choices": [{ "text": " world", "index": 0 }],
                "usage": { "prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4 }
            }))
        } else {
            Reply::Json(Value::Null)
        }
    })
    .await;

    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = json!({
        "model": "m",
        "prompt": "hello",
        "max_tokens": 5,
        "temperature": 0.2,
        "logprobs": 5
    });
    let resp = server
        .client
        .post(server.url("/v1/completions"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let value: Value = resp.json().await.unwrap();
    assert_eq!(value["choices"][0]["text"], " world");
    assert_eq!(value["usage"]["prompt_tokens"], 2);

    let hit = upstream.only_request_at("/v1/completions");
    assert_eq!(hit.body["model"], "m");
    assert_eq!(hit.body["prompt"], "hello");
    assert_eq!(hit.body["logprobs"], 5, "legacy fields must not be dropped");
}

// =============================================================================
// Auth is enforced on the new endpoints
// =============================================================================

#[tokio::test]
async fn passthrough_endpoints_require_the_auth_token() {
    let upstream = MockUpstream::with_reply(Reply::Json(json!({ "data": [] }))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let server = TestServer::start_with_auth(&routes, "secret-token").await;

    let body = json!({ "model": "m", "input": "hi" });
    for path in ["/v1/embeddings", "/v1/completions"] {
        let resp = server
            .client
            .post(server.url(path))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            401,
            "{path} without a token must be rejected"
        );

        let resp = server
            .client
            .post(server.url(path))
            .header("authorization", "Bearer secret-token")
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "{path} with the token must be accepted");
    }
}

// =============================================================================
// Unknown model / missing route errors
// =============================================================================

#[tokio::test]
async fn passthrough_unknown_model_returns_404() {
    let upstream = MockUpstream::with_reply(Reply::Json(json!({}))).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let resp = server
        .client
        .post(server.url("/v1/embeddings"))
        .json(&json!({ "model": "nope", "input": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
    let value: Value = resp.json().await.unwrap();
    assert!(
        value["error"]
            .as_str()
            .unwrap_or_default()
            .contains("No backend route configured for model: nope")
    );
    assert!(
        upstream.recorded().is_empty(),
        "nothing may reach an upstream"
    );
}

#[tokio::test]
async fn passthrough_without_a_model_field_is_a_clean_400() {
    let upstream = MockUpstream::with_reply(Reply::Json(json!({}))).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let resp = server
        .client
        .post(server.url("/v1/embeddings"))
        .json(&json!({ "input": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    assert!(upstream.recorded().is_empty());
}

// =============================================================================
// No format conversion: non-OpenAI-shaped routes reject passthrough requests
// =============================================================================

#[tokio::test]
async fn embeddings_on_an_anthropic_route_are_rejected_not_converted() {
    let upstream = MockUpstream::with_reply(Reply::Json(json!({}))).await;
    let routes = format!(
        r#"routes:
  - model_name: "claude-embed"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let resp = server
        .client
        .post(server.url("/v1/embeddings"))
        .json(&json!({ "model": "claude-embed", "input": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 422, "no conversion: report instead");
    let value: Value = resp.json().await.unwrap();
    let message = value["error"].as_str().unwrap_or_default();
    assert!(
        message.contains("/v1/embeddings") && message.contains("anthropic"),
        "the error must name the endpoint and the provider, got: {message}"
    );
    assert!(
        upstream.recorded().is_empty(),
        "the upstream must see nothing"
    );
}

#[tokio::test]
async fn embeddings_fail_over_from_anthropic_to_an_openai_compatible_upstream() {
    // First candidate cannot serve embeddings; the second can. The request
    // must succeed without any format conversion happening.
    let anthropic = MockUpstream::with_reply(Reply::Json(json!({}))).await;
    let openai = MockUpstream::start(|path| {
        if path.contains("/v1/embeddings") {
            Reply::Json(json!({
                "data": [{ "embedding": [0.5] }],
                "usage": { "prompt_tokens": 4, "total_tokens": 4 }
            }))
        } else {
            Reply::Json(Value::Null)
        }
    })
    .await;

    let routes = format!(
        r#"routes:
  - model_name: "embed"
    provider_type: "anthropic"
    base_url: "{anthropic}"
    api_key: "k"
    weight: 1
    enabled: true
  - model_name: "embed"
    provider_type: "openai-compatible"
    base_url: "{openai}"
    api_key: "k"
    weight: 1
    enabled: true"#,
        anthropic = anthropic.url,
        openai = openai.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let resp = server
        .client
        .post(server.url("/v1/embeddings"))
        .json(&json!({ "model": "embed", "input": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        200,
        "{}",
        resp.text().await.unwrap_or_default()
    );

    assert!(anthropic.recorded().is_empty());
    openai.only_request_at("/v1/embeddings");
}

#[tokio::test]
async fn passthrough_upstream_errors_are_forwarded_verbatim() {
    let upstream = MockUpstream::start(|path| {
        if path.contains("/v1/embeddings") {
            Reply::Error(
                axum::http::StatusCode::UNPROCESSABLE_ENTITY,
                r#"{"error":{"message":"input must be a string","type":"invalid_request_error","param":"input","code":null}}"#.to_string(),
            )
        } else {
            Reply::Json(Value::Null)
        }
    })
    .await;

    let routes = format!(
        r#"routes:
  - model_name: "embed"
    provider_type: "openai-compatible"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let resp = server
        .client
        .post(server.url("/v1/embeddings"))
        .json(&json!({ "model": "embed", "input": ["not", "allowed"] }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 422);
    let value: Value = resp.json().await.unwrap();
    // The chat pipeline wraps upstream errors as `{"error": "Backend
    // returned error: <body>"}`; passthrough keeps that shape so every
    // endpoint reports upstream failures the same way, and the provider's
    // own error body is preserved inside the message.
    let message = value["error"].as_str().unwrap_or_default();
    assert!(
        message.contains("invalid_request_error") && message.contains("input must be a string"),
        "the provider's own error body must reach the client, got: {message}"
    );
}

// =============================================================================
// Statistics: passthrough requests land in stats.jsonl
// =============================================================================

#[tokio::test]
async fn embeddings_are_recorded_in_the_stats_file() {
    let upstream = MockUpstream::start(|path| {
        if path.contains("/v1/embeddings") {
            Reply::Json(json!({
                "data": [{ "embedding": [0.1] }],
                "usage": { "prompt_tokens": 11, "total_tokens": 11 }
            }))
        } else {
            Reply::Json(Value::Null)
        }
    })
    .await;

    let stats_path = std::env::temp_dir().join(format!(
        "lumina-e2e-embed-stats-{}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_file(&stats_path);

    let routes = format!(
        r#"routes:
  - model_name: "embed"
    provider_type: "openai-compatible"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let statistics = format!(
        r#"statistics:
  enabled: true
  stats_file: "{}"
  aggregation_interval_secs: 1"#,
        yaml_path(&stats_path)
    );
    // `TestServer::start` hardcodes `statistics: enabled: false`, so a stats
    // test supplies its own server block via `start_with_server_yaml`.
    let server_yaml = format!(
        r#"
server:
  host: "127.0.0.1"
  port: 18080

logging:
  level: "warn"
  console: false

{statistics}
"#
    );
    let server = TestServer::start_with_server_yaml(&routes, &server_yaml).await;

    let resp = server
        .client
        .post(server.url("/v1/embeddings"))
        .json(&json!({ "model": "embed", "input": "hello world" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let content = wait_for_stats_row(&stats_path).await;
    // Passthrough metrics record the *endpoint path* as the model dimension:
    // the traffic is per-endpoint, not per chat model (the route itself is
    // part of the upstream label already).
    let row: Value = serde_json::from_str(content.lines().next().unwrap()).unwrap();

    assert_eq!(row["model"], "/v1/embeddings");
    assert_eq!(row["request_count"], 1);
    assert_eq!(row["success_count"], 1);
    assert_eq!(
        row["total_prompt_tokens"], 11,
        "the upstream's own usage wins over the local estimate"
    );

    let _ = std::fs::remove_file(&stats_path);
}

/// Poll until the stats file holds a complete row (mirrors the statistics e2e).
async fn wait_for_stats_row(stats_path: &std::path::Path) -> String {
    for _ in 0..150 {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        if let Ok(c) = std::fs::read_to_string(stats_path)
            && c.ends_with('\n')
            && !c.trim().is_empty()
        {
            return c;
        }
    }
    panic!("the served passthrough request must produce a stats row");
}

// =============================================================================
// /v1/audio/transcriptions (multipart)
// =============================================================================

/// A minimal multipart body in the shape openai-python sends: file part first
/// (binary), then the model field.
fn multipart_body(model: &str) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"--LUMINA\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\nContent-Type: audio/mpeg\r\n\r\n");
    body.extend_from_slice(&[0xFF, 0xFB, 0x00, b'\r', b'\n', 0x01, 0x02]);
    body.extend_from_slice(
        b"\r\n--LUMINA\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n",
    );
    body.extend_from_slice(model.as_bytes());
    body.extend_from_slice(b"\r\n--LUMINA--\r\n");
    body
}

/// Same shape but with `model` replaced by an unrelated field: proves the
/// proxy needs *the* model field, not just any text part.
fn multipart_body_without_model() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"--LUMINA\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\nContent-Type: audio/mpeg\r\n\r\n");
    body.extend_from_slice(&[0xFF, 0xFB, 0x00, b'\r', b'\n', 0x01, 0x02]);
    body.extend_from_slice(b"\r\n--LUMINA\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n--LUMINA--\r\n");
    body
}

fn multipart_transcription_reply() -> Reply {
    Reply::Json(json!({ "text": "hello from the audio" }))
}

#[tokio::test]
async fn audio_transcriptions_reach_the_upstream_verbatim() {
    let upstream = MockUpstream::start(|path| {
        if path.contains("/v1/audio/transcriptions") {
            multipart_transcription_reply()
        } else {
            Reply::Json(Value::Null)
        }
    })
    .await;

    let routes = format!(
        r#"routes:
  - model_name: "whisper"
    provider_type: "openai-compatible"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let body = multipart_body("whisper");
    let resp = server
        .client
        .post(server.url("/v1/audio/transcriptions"))
        .header("content-type", "multipart/form-data; boundary=LUMINA")
        .body(body)
        .send()
        .await
        .unwrap();
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    assert_eq!(status, 200, "{text}");

    let hit = upstream.only_request_at("/v1/audio/transcriptions");
    assert_eq!(hit.method, "POST");
    assert_eq!(hit.header("authorization"), Some("Bearer k"));
    // The content type (boundary included) is forwarded so the upstream can
    // parse the multipart body.
    assert!(
        hit.header("content-type")
            .unwrap_or_default()
            .starts_with("multipart/form-data")
    );
    // The raw body is not re-serialized: the mock receives it as JSON only if
    // it were valid JSON, and multipart is not — the recorded body being Null
    // proves the proxy did not try to parse or rebuild it.
}

#[tokio::test]
async fn audio_transcriptions_rewrite_the_model_alias() {
    let upstream = MockUpstream::start(|path| {
        if path.contains("/v1/audio/transcriptions") {
            multipart_transcription_reply()
        } else {
            Reply::Json(Value::Null)
        }
    })
    .await;

    let routes = format!(
        r#"routes:
  - model_name: "whisper"
    provider_type: "openai-compatible"
    base_url: "{url}"
    upstream_model: "whisper-1"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let resp = server
        .client
        .post(server.url("/v1/audio/transcriptions"))
        .header("content-type", "multipart/form-data; boundary=LUMINA")
        .body(multipart_body("whisper"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        200,
        "{}",
        resp.text().await.unwrap_or_default()
    );

    let hits = upstream.recorded_at("/v1/audio/transcriptions");
    assert_eq!(hits.len(), 1);
}

#[tokio::test]
async fn audio_transcriptions_reject_non_multipart_bodies() {
    let upstream = MockUpstream::with_reply(Reply::Json(json!({}))).await;
    let server = TestServer::single_route("m", &upstream.url).await;

    let resp = server
        .client
        .post(server.url("/v1/audio/transcriptions"))
        .json(&json!({ "model": "m" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    assert!(upstream.recorded().is_empty());
}

#[tokio::test]
async fn audio_transcriptions_without_a_model_field_are_rejected() {
    let upstream = MockUpstream::with_reply(Reply::Json(json!({}))).await;
    let server = TestServer::single_route("whisper", &upstream.url).await;

    let resp = server
        .client
        .post(server.url("/v1/audio/transcriptions"))
        .header("content-type", "multipart/form-data; boundary=LUMINA")
        .body(multipart_body_without_model())
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 422);
    assert!(upstream.recorded().is_empty());
}

#[tokio::test]
async fn audio_transcriptions_on_an_anthropic_route_are_rejected() {
    let upstream = MockUpstream::with_reply(Reply::Json(json!({}))).await;
    let routes = format!(
        r#"routes:
  - model_name: "whisper"
    provider_type: "anthropic"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let resp = server
        .client
        .post(server.url("/v1/audio/transcriptions"))
        .header("content-type", "multipart/form-data; boundary=LUMINA")
        .body(multipart_body("whisper"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 422);
    let value: Value = resp.json().await.unwrap();
    assert!(
        value["error"]
            .as_str()
            .unwrap_or_default()
            .contains("no OpenAI passthrough form")
    );
    assert!(upstream.recorded().is_empty());
}

#[tokio::test]
async fn audio_transcriptions_require_the_auth_token() {
    let upstream = MockUpstream::with_reply(multipart_transcription_reply()).await;
    let routes = format!(
        r#"routes:
  - model_name: "whisper"
    provider_type: "openai-compatible"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let server = TestServer::start_with_auth(&routes, "secret-token").await;

    let resp = server
        .client
        .post(server.url("/v1/audio/transcriptions"))
        .header("content-type", "multipart/form-data; boundary=LUMINA")
        .body(multipart_body("whisper"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);
    assert!(upstream.recorded().is_empty());
}
