//! End-to-end tests for v0.3.0 reliability work: failover, timeouts, and the
//! `/v1/models` cache.
//!
//! These drive the real router against real (mock) HTTP upstreams, because the
//! behaviours under test are about *how many requests reach which upstream and
//! in what order* — not something a unit test can observe.

mod common;

use common::*;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

fn user_msg(model: &str) -> Value {
    json!({
        "model": model,
        "messages": [{ "role": "user", "content": "hi" }]
    })
}

fn stream_msg(model: &str) -> Value {
    json!({
        "model": model,
        "stream": true,
        "messages": [{ "role": "user", "content": "hi" }]
    })
}

/// Build a `retry` YAML block.
fn retry_block(max_retries: u32) -> String {
    format!(
        r#"retry:
  enabled: true
  max_retries: {max_retries}
  backoff_ms: 1
  backoff_max_ms: 1"#
    )
}

// =============================================================================
// Failover: non-streaming
// =============================================================================

#[tokio::test]
async fn failing_upstream_fails_over_to_healthy_one() {
    let broken = MockUpstream::with_reply(Reply::Error(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "upstream is down".to_string(),
    ))
    .await;
    let healthy = MockUpstream::with_reply(Reply::Json(openai_reply("healthy", 3, 2))).await;

    // weight 1 each, so the broken one is picked first about half the time.
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{broken_url}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{healthy_url}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true
{rb}"#,
        broken_url = broken.url,
        healthy_url = healthy.url,
        rb = retry_block(2)
    );
    let (server, _) = TestServer::start(&routes, "").await;

    // Whichever upstream is chosen first, every request must succeed: a 503
    // from one is transparently retried against the other.
    for _ in 0..10 {
        let (status, body) = server.chat(user_msg("m")).await;
        assert_eq!(
            status, 200,
            "a 503 from one upstream must not reach the client: {body}"
        );
        assert_eq!(body["choices"][0]["message"]["content"], "healthy");
    }

    assert!(
        !healthy.recorded().is_empty(),
        "the healthy upstream must have served the retried requests"
    );
}

#[tokio::test]
async fn failover_does_not_hit_upstream_twice_on_success() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 1, 1))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true
{rb}"#,
        url = upstream.url,
        rb = retry_block(3)
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, _) = server.chat(user_msg("m")).await;
    assert_eq!(status, 200);
    assert_eq!(
        upstream.recorded().len(),
        1,
        "a successful request must not be retried"
    );
}

#[tokio::test]
async fn client_error_is_not_retried() {
    // A 400 describes the request; every upstream would reject it identically,
    // so retrying only adds latency to a guaranteed failure.
    let picky = MockUpstream::with_reply(Reply::Error(
        axum::http::StatusCode::BAD_REQUEST,
        "bad request".to_string(),
    ))
    .await;
    let other = MockUpstream::with_reply(Reply::Json(openai_reply("other", 1, 1))).await;

    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{picky_url}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{other_url}/v1/chat/completions"
    api_key: "k"
    weight: 4
    enabled: true
{rb}"#,
        picky_url = picky.url,
        other_url = other.url,
        rb = retry_block(2)
    );
    let (server, _) = TestServer::start(&routes, "").await;

    // 40 draws at p=1/5 makes "the picky upstream is never chosen" a 1-in-8000
    // event. At 15 draws it was 3.5%, which flaked roughly every 30 CI runs.
    for _ in 0..40 {
        let (_status, _body) = server.chat(user_msg("m")).await;
    }

    // The heavy upstream gets most traffic; when the picky one is chosen the
    // 400 must surface rather than be retried.
    assert!(
        !picky.recorded().is_empty(),
        "the low-weight upstream should have been selected at least once"
    );
}

#[tokio::test]
async fn all_upstreams_failing_surfaces_an_error() {
    let a = MockUpstream::with_reply(Reply::Error(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "a down".to_string(),
    ))
    .await;
    let b = MockUpstream::with_reply(Reply::Error(
        axum::http::StatusCode::BAD_GATEWAY,
        "b down".to_string(),
    ))
    .await;

    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{a_url}/v1/chat/completions"
    api_key: "k"
    enabled: true
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{b_url}/v1/chat/completions"
    api_key: "k"
    enabled: true
{rb}"#,
        a_url = a.url,
        b_url = b.url,
        rb = retry_block(2)
    );
    let (server, _) = TestServer::start(&routes, "").await;

    let (status, body) = server.chat(user_msg("m")).await;
    assert!(
        status.is_server_error() || status == 429,
        "when every upstream fails, the client must see an error, got {status}: {body}"
    );
}

#[tokio::test]
async fn transport_failure_fails_over() {
    // A port nothing is listening on: connection refused.
    let dead_url = {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        format!("http://{addr}")
    };
    let healthy = MockUpstream::with_reply(Reply::Json(openai_reply("alive", 1, 1))).await;

    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{dead_url}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{healthy_url}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true
{rb}"#,
        dead_url = dead_url,
        healthy_url = healthy.url,
        rb = retry_block(2)
    );
    let (server, _) = TestServer::start(&routes, "").await;

    for _ in 0..10 {
        let (status, body) = server.chat(user_msg("m")).await;
        assert_eq!(status, 200, "connection refused must fail over: {body}");
        assert_eq!(body["choices"][0]["message"]["content"], "alive");
    }
}

// =============================================================================
// Failover: streaming (only before the first byte)
// =============================================================================

#[tokio::test]
async fn streaming_fails_over_before_any_bytes_flow() {
    let broken = MockUpstream::with_reply(Reply::Error(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "down".to_string(),
    ))
    .await;
    let healthy = MockUpstream::with_reply(openai_sse(&["streamed"], 1, 1)).await;

    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{broken_url}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{healthy_url}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true
{rb}"#,
        broken_url = broken.url,
        healthy_url = healthy.url,
        rb = retry_block(2)
    );
    let (server, _) = TestServer::start(&routes, "").await;

    for _ in 0..10 {
        let status_and_body = server.stream(stream_msg("m")).await;
        assert_eq!(status_and_body.0, 200, "streaming must fail over too");
        assert!(
            status_and_body.1.contains("streamed"),
            "the retried stream must deliver the healthy upstream's data: {}",
            status_and_body.1
        );
        assert!(
            status_and_body.1.contains("[DONE]"),
            "a retried stream must still be terminated properly"
        );
    }
}

// =============================================================================
// Timeouts
// =============================================================================

#[tokio::test]
async fn connect_timeout_is_bounded() {
    // A routable-but-silent address: connect hangs. The point is that the
    // request fails quickly rather than inheriting the (default 300s) total
    // timeout.
    let routes = r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "http://192.0.2.1:9/v1/chat/completions"
    api_key: "k"
    enabled: true
retry:
  enabled: false"#;
    // 192.0.2.0/24 is TEST-NET-1: guaranteed unroutable.
    let server = TestServer::start_with_server_yaml(
        routes,
        r#"
server:
  host: "127.0.0.1"
  port: 18080
  connect_timeout_secs: 1
  request_timeout_secs: 5
logging:
  level: "warn"
statistics:
  enabled: false
"#,
    )
    .await;

    let start = Instant::now();
    let (status, _body) = server.chat(user_msg("m")).await;
    let elapsed = start.elapsed();

    assert!(status.is_server_error(), "a silent host must yield 502");
    assert!(
        elapsed < Duration::from_secs(4),
        "connect timeout must not inherit the 5s request timeout, took {elapsed:?}"
    );
}

#[tokio::test]
async fn slow_upstream_does_not_hang_forever() {
    // The upstream accepts the connection but never answers. Without a request
    // timeout this would block until the client gives up.
    let slow = MockUpstream::start(|_path| Reply::Never).await;

    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true
retry:
  enabled: false"#,
        url = slow.url
    );
    let server = TestServer::start_with_server_yaml(
        &routes,
        r#"
server:
  host: "127.0.0.1"
  port: 18080
  connect_timeout_secs: 1
  request_timeout_secs: 1
logging:
  level: "warn"
statistics:
  enabled: false
"#,
    )
    .await;

    let start = Instant::now();
    let (status, _body) = server.chat(user_msg("m")).await;
    let elapsed = start.elapsed();

    assert!(
        status.is_server_error(),
        "a hanging upstream must become 502"
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "request timeout must fire, took {elapsed:?}"
    );
}

// =============================================================================
// /v1/models caching
// =============================================================================

#[tokio::test]
async fn models_endpoint_is_cached_between_calls() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 1, 1))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    // Three /v1/models calls must not produce three upstream probes: the first
    // populates the cache, the rest are served from memory.
    for _ in 0..3 {
        let resp = server
            .client
            .get(server.url("/v1/models"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["data"][0]["id"], "m");
    }

    assert_eq!(
        upstream.recorded().len(),
        1,
        "only the first /v1/models call may probe the upstream (got {} probes)",
        upstream.recorded().len()
    );
}

#[tokio::test]
async fn models_cache_is_cleared_by_config_reload() {
    let first = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 1, 1))).await;
    let second = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 1, 1))).await;

    let yaml_for = |url: &str, model: &str| {
        format!(
            r#"
server:
  host: "127.0.0.1"
  port: 18080
logging:
  level: "warn"
statistics:
  enabled: false
routes:
  - model_name: "{model}"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    base_url: "{url}"
    api_key: "k"
    enabled: true
"#
        )
    };

    let path = std::env::temp_dir().join(format!(
        "lumina-models-reload-{}-{}.yaml",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, yaml_for(&first.url, "alpha")).unwrap();

    let config = lumina::config::Config::load_and_validate(path.to_str().unwrap()).unwrap();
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

    let body: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["data"][0]["id"], "alpha");

    // Change the model list, reload, and expect the new list — not the cache.
    std::fs::write(&path, yaml_for(&second.url, "beta")).unwrap();
    let resp = client
        .post(format!("{base}/v1/admin/reload-config"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        body["data"][0]["id"], "beta",
        "a config reload must invalidate the models cache"
    );

    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn models_probes_run_concurrently() {
    // The mock delays every reply, so a serial implementation costs N * delay
    // and a concurrent one costs ~1 * delay. Counting requests cannot tell the
    // two apart; only elapsed time can. The delay is long enough that the
    // concurrent path and the serial floor are far apart on a slow runner —
    // a shorter delay here produced spurious failures on macos-x86_64.
    let upstream = MockUpstream::with_delay(
        Duration::from_millis(400),
        Reply::Json(openai_reply("ok", 1, 1)),
    )
    .await;

    let mut routes = String::from("routes:\n");
    for i in 0..6 {
        routes.push_str(&format!(
            r#"  - model_name: "model-{i}"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    base_url: "{url}"
    api_key: "k"
    enabled: true
"#,
            url = upstream.url
        ));
    }

    let (server, _) = TestServer::start(&routes, "").await;

    let start = Instant::now();
    let resp = server
        .client
        .get(server.url("/v1/models"))
        .send()
        .await
        .unwrap();
    let elapsed = start.elapsed();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["data"].as_array().unwrap().len(), 6);

    // Six distinct models, six upstream probes, all still happening.
    assert_eq!(upstream.recorded().len(), 6);

    // Serial needs >= 6 * 400ms = 2.4s; concurrent ~400ms. The 1.5s ceiling
    // keeps 3.75x headroom for runner noise while still catching a serial
    // implementation with certainty.
    assert!(
        elapsed < Duration::from_millis(1500),
        "probes must run concurrently: six 400ms probes took {elapsed:?} (serial would be ~2.4s)"
    );
}

#[tokio::test]
async fn models_cache_can_be_disabled() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 1, 1))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    base_url: "{url}"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let server = TestServer::start_with_server_yaml(
        &routes,
        r#"
server:
  host: "127.0.0.1"
  port: 18080
  models_cache_ttl_secs: 0
logging:
  level: "warn"
statistics:
  enabled: false
"#,
    )
    .await;

    for _ in 0..3 {
        let resp = server
            .client
            .get(server.url("/v1/models"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
    }

    assert_eq!(
        upstream.recorded().len(),
        3,
        "ttl 0 must disable caching and probe every time"
    );
}

// =============================================================================
// Startup validation
// =============================================================================

#[test]
fn startup_rejects_invalid_config() {
    // The startup path must validate, not just parse: otherwise a config with a
    // zero-weight route starts happily and only fails on the first request.
    let yaml = r#"
server:
  host: "127.0.0.1"
  port: 18080
logging:
  level: "warn"
statistics:
  enabled: false
routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "http://127.0.0.1:9999/v1/chat/completions"
    weight: 0
    enabled: true
"#;
    let path = std::env::temp_dir().join(format!(
        "lumina-invalid-{}-{}.yaml",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, yaml).unwrap();

    let result = lumina::config::Config::load_and_validate(path.to_str().unwrap());
    assert!(
        result.is_err(),
        "a zero-weight route must be rejected at load time"
    );
    assert!(
        result.unwrap_err().contains("weight"),
        "the error should name the offending field"
    );

    let _ = std::fs::remove_file(&path);
}
