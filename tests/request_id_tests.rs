//! End-to-end tests for request-ID propagation (ROADMAP §4.3).
//!
//! The contract: one request, one ID, visible everywhere. The client's
//! `x-request-id` is echoed back and forwarded upstream; without one, the
//! proxy generates an ID that is (a) unique per request, (b) stable across
//! the whole chain — response header, upstream header, stats row — and
//! (c) never collides between two requests in one process, which is what the
//! old hardcoded `req_{pid}` failed at.

mod common;

use common::*;
use serde_json::{Value, json};
use std::time::Duration;

fn user_msg(model: &str) -> Value {
    json!({
        "model": model,
        "messages": [{ "role": "user", "content": "hi" }]
    })
}

async fn test_server() -> (MockUpstream, TestServer) {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 5, 2))).await;
    let server = TestServer::single_route("m", &upstream.url).await;
    (upstream, server)
}

/// The client's ID is echoed verbatim and forwarded to the upstream.
#[tokio::test]
async fn client_supplied_id_is_echoed_and_forwarded() {
    let (upstream, server) = test_server().await;

    let resp = server
        .client
        .post(server.url("/v1/chat/completions"))
        .header("x-request-id", "my-trace-42")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();

    assert_eq!(
        resp.headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok()),
        Some("my-trace-42"),
        "the client's ID must come back unchanged"
    );

    // The mock's Recorded lowercases header names.
    let upstream_id = upstream
        .only_request_at("/v1/chat/completions")
        .header("x-request-id")
        .map(|s| s.to_string());
    assert_eq!(
        upstream_id.as_deref(),
        Some("my-trace-42"),
        "the client's ID must reach the upstream"
    );
}

/// Without a client header, one generated ID serves the whole chain, and two
/// requests never share one (the `req_{pid}` bug).
#[tokio::test]
async fn generated_id_is_consistent_across_response_upstream_and_stats() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 5, 2))).await;

    let stats_path = std::env::temp_dir().join(format!(
        "lumina-reqid-stats-{}.jsonl",
        common::unique_suffix()
    ));
    let _ = std::fs::remove_file(&stats_path);

    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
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
    let yaml = format!(
        r#"
server:
  host: "127.0.0.1"
  port: 18080

logging:
  level: "warn"
  console: false

{routes}
{statistics}
"#
    );

    let path =
        std::env::temp_dir().join(format!("lumina-reqid-cfg-{}.yaml", common::unique_suffix()));
    std::fs::write(&path, &yaml).unwrap();

    let config = lumina::config::Config::load_and_validate(path.to_str().unwrap())
        .expect("generated test config must be valid");
    let shared = std::sync::Arc::new(arc_swap::ArcSwap::from_pointee(config));
    let state = lumina::server::build_state(shared, path.to_string_lossy().to_string())
        .await
        .unwrap();
    let router = lumina::server::build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // Two requests without an ID: each must get its own.
    let mut ids = Vec::new();
    for _ in 0..2 {
        let resp = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&user_msg("m"))
            .send()
            .await
            .unwrap();
        let id = resp
            .headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string())
            .expect("every response carries an x-request-id");
        assert_ne!(
            ids.last().map(|last: &String| last.as_str()),
            Some(id.as_str()),
            "two requests in one process must not share a generated ID"
        );
        ids.push(id);
    }

    // The upstream saw exactly the IDs the responses carried.
    let recorded = upstream.recorded_at("/v1/chat/completions");
    let seen_ids: Vec<&str> = recorded
        .iter()
        .filter_map(|r| r.header("x-request-id"))
        .collect();
    assert_eq!(
        seen_ids,
        ids.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
        "the IDs forwarded upstream must match the ones echoed to the client"
    );

    // And the stats flush carries the most recent request's ID.
    let mut row: Option<String> = None;
    for _ in 0..30 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if let Ok(content) = std::fs::read_to_string(&stats_path)
            && content.ends_with('\n')
            && !content.trim().is_empty()
        {
            row = content.lines().next().map(|l| l.to_string());
            if row.is_some() {
                break;
            }
        }
    }
    let row: Value =
        serde_json::from_str(&row.expect("stats row must be flushed for the request-id test"))
            .unwrap();
    assert_eq!(
        row["last_request_id"].as_str(),
        Some(ids[1].as_str()),
        "the stats row must carry the same request ID as the response and the upstream call"
    );

    let _ = std::fs::remove_file(&stats_path);
}

/// The echo also covers the Anthropic inbound path, replacing its old
/// hardcoded `req_{pid}`.
#[tokio::test]
async fn anthropic_endpoint_echoes_and_forwards_the_id() {
    // Anthropic inbound converts to the OpenAI chat shape, so the upstream
    // is an OpenAI-compatible mock answering the chat pipeline.
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 5, 2))).await;

    let routes = format!(
        r#"routes:
  - model_name: "claude-m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let server = TestServer::start(&routes, "").await.0;

    let resp = server
        .client
        .post(server.url("/v1/messages"))
        .header("x-request-id", "anthropic-req-7")
        .header("x-api-key", "not-checked") // no auth configured; header ignored
        .json(&json!({
            "model": "claude-m",
            "max_tokens": 16,
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(
        resp.headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok()),
        Some("anthropic-req-7"),
        "the client's ID must be echoed on the Anthropic endpoint too"
    );
    let seen = upstream.only_request_at("/v1/chat/completions");
    assert_eq!(seen.header("x-request-id"), Some("anthropic-req-7"));
}
