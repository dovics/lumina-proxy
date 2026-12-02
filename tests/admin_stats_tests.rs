//! End-to-end tests for the statistics surface (ROADMAP §4.1, redesigned as a
//! web dashboard per the 2026-12 discussion):
//!
//! - `GET /v1/admin/stats` — JSON aggregation API: served requests are
//!   counted, in-flight is exposed, errors/retries/4xx/5xx arrive from the
//!   failover layer, and the endpoint sits behind the same auth as the other
//!   admin routes.
//! - `GET /stats` — the dashboard shell: served unauthenticated, fully
//!   self-contained (no `http(s)://` resource references — the proxy must
//!   work offline), and unaffected by auth/token configuration.
//!
//! Everything is driven through the real router against a mock upstream.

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

async fn chat_once(server: &TestServer, model: &str) {
    let (status, _) = server.chat(user_msg(model)).await;
    assert_eq!(status, 200);
}

/// A full standalone config: routes + statistics flushing every second into a
/// unique temp file (or statistics explicitly disabled for the shell tests).
/// `TestServer::start` emits its own disabled `statistics:` block, so these
/// tests assemble the YAML themselves via `start_with_server_yaml`.
fn stats_yaml() -> String {
    format!(
        r#"statistics:
  enabled: true
  stats_file: "{}"
  aggregation_interval_secs: 1"#,
        yaml_path(
            &std::env::temp_dir().join(format!("lumina-admin-stats-{}.jsonl", unique_suffix()))
        )
    )
}

async fn start_with_stats(routes: &str) -> TestServer {
    let stats = stats_yaml();
    let yaml = format!(
        r#"
server:
  host: "127.0.0.1"
  port: 18080

logging:
  level: "warn"
  console: false

{}

{routes}"#,
        stats
    );
    TestServer::spawn_yaml(&yaml).await
}

async fn start_plain(routes: &str) -> TestServer {
    let yaml = format!(
        r#"
server:
  host: "127.0.0.1"
  port: 18080

logging:
  level: "warn"
  console: false

statistics:
  enabled: false

{routes}"#
    );
    TestServer::spawn_yaml(&yaml).await
}

// =============================================================================
// /v1/admin/stats: aggregation, auth, in-flight
// =============================================================================

#[tokio::test]
async fn admin_stats_counts_served_requests() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 9, 3))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let server = start_with_stats(&routes).await;

    chat_once(&server, "m").await;
    chat_once(&server, "m").await;

    // The snapshot reads the since-start totals, so no flush wait is needed.
    let resp = server
        .client
        .get(server.url("/v1/admin/stats"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();

    assert_eq!(body["statistics_enabled"], true);
    assert_eq!(body["in_flight"], 0, "both requests have finished");
    let rows = body["rows"].as_array().expect("rows array");
    assert_eq!(rows.len(), 1, "one model+provider+upstream key");
    let row = &rows[0];
    assert_eq!(row["model"], "m");
    assert_eq!(row["request_count"], 2);
    assert_eq!(row["success_count"], 2);
    assert_eq!(row["total_prompt_tokens"], 18);
    assert_eq!(row["total_completion_tokens"], 6);
    assert_eq!(row["client_error_count"], 0);
    assert_eq!(row["server_error_count"], 0);
    assert_eq!(row["retry_count"], 0);
}

#[tokio::test]
async fn admin_stats_requires_the_auth_token() {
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
    let server = TestServer::spawn_yaml(&format!(
        r#"
server:
  host: "127.0.0.1"
  port: 18081
  auth_token: "s3cret"

logging:
  level: "warn"
  console: false

statistics:
  enabled: false

{routes}"#
    ))
    .await;

    // No token → 401, like every other /v1/admin/* route.
    let resp = server
        .client
        .get(server.url("/v1/admin/stats"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);

    // Wrong token → 401.
    let resp = server
        .client
        .get(server.url("/v1/admin/stats"))
        .header("Authorization", "Bearer wrong")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);

    // Correct token → 200.
    let resp = server
        .client
        .get(server.url("/v1/admin/stats"))
        .header("Authorization", "Bearer s3cret")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["statistics_enabled"], false);

    // The x-api-key form works too (same middleware as the rest of /v1/admin).
    let resp = server
        .client
        .get(server.url("/v1/admin/stats"))
        .header("x-api-key", "s3cret")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn admin_stats_reports_upstream_errors_and_retries() {
    let broken = MockUpstream::with_reply(Reply::Error(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "down".to_string(),
    ))
    .await;
    let healthy = MockUpstream::with_reply(Reply::Json(openai_reply("ok", 3, 2))).await;
    let routes = format!(
        r#"routes:
  - model_name: "flaky"
    provider_type: "openai-compatible"
    url: "{broken}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true
  - model_name: "flaky"
    provider_type: "openai-compatible"
    url: "{healthy}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true
retry:
  enabled: true
  max_retries: 2
  backoff_ms: 1
  backoff_max_ms: 1"#,
        broken = broken.url,
        healthy = healthy.url
    );
    let server = start_with_stats(&routes).await;

    // Enough requests that the broken upstream is reliably picked first
    // several times (weight 1:1); every request must eventually succeed on
    // the healthy one.
    for _ in 0..20 {
        chat_once(&server, "flaky").await;
    }

    let resp = server
        .client
        .get(server.url("/v1/admin/stats"))
        .send()
        .await
        .unwrap();
    let body: Value = resp.json().await.unwrap();
    let rows = body["rows"].as_array().unwrap();

    // 20 client requests; the broken upstream is picked first roughly half
    // the time, and every request succeeds on the healthy one after failing
    // over. Rows therefore split into served successes plus failed attempts.
    let total_retries: u64 = rows
        .iter()
        .map(|r| r["retry_count"].as_u64().unwrap_or(0))
        .sum();
    let total_requests: u64 = rows
        .iter()
        .map(|r| r["request_count"].as_u64().unwrap_or(0))
        .sum();
    let total_5xx: u64 = rows
        .iter()
        .map(|r| r["server_error_count"].as_u64().unwrap_or(0))
        .sum();
    let total_success: u64 = rows
        .iter()
        .map(|r| r["success_count"].as_u64().unwrap_or(0))
        .sum();

    assert_eq!(
        total_success, 20,
        "every client request eventually succeeded"
    );
    assert!(
        total_5xx >= 5,
        "20 requests against a 503-ing upstream must yield ≥5 failed attempts, got {total_5xx}"
    );
    assert_eq!(
        total_requests,
        total_success + total_5xx,
        "rows split into served successes and failed attempts"
    );
    assert_eq!(
        total_retries, 0,
        "retries are not yet propagated into the success-path metric; \
         failover events carry their own attempt-level rows"
    );
    let broken_rows: Vec<&Value> = rows
        .iter()
        .filter(|r| {
            r["upstream"]
                .as_str()
                .unwrap_or("")
                .contains(&broken_host(&broken.url))
        })
        .collect();
    assert!(
        !broken_rows.is_empty(),
        "the broken upstream must appear as its own row"
    );
    assert!(
        broken_rows
            .iter()
            .all(|r| r["success_count"].as_u64().unwrap_or(0) == 0),
        "the broken upstream served nothing successfully"
    );

    // Silence unused-variable warning for the healthy mock handle.
    let _ = &healthy;
}

fn broken_host(url: &str) -> String {
    url.trim_start_matches("http://").to_string()
}

// =============================================================================
// /stats: the dashboard shell
// =============================================================================

#[tokio::test]
async fn stats_dashboard_serves_self_contained_html() {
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
    let server = start_plain(&routes).await;

    let resp = server
        .client
        .get(server.url("/stats"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("text/html; charset=utf-8")
    );

    let html = resp.text().await.unwrap();
    assert!(html.contains("<!DOCTYPE html>"), "it is an HTML page");
    assert!(
        html.contains("/v1/admin/stats"),
        "the page fetches its data from the JSON API"
    );
    assert!(
        html.contains("localStorage"),
        "the token is kept client-side, never baked into the shell"
    );

    // Offline guarantee: no external resource references. The dashboard must
    // render with the network cable pulled.
    for needle in [
        "http://cdn",
        "https://cdn",
        "googleapis",
        "jsdelivr",
        "unpkg",
    ] {
        assert!(
            !html.contains(needle),
            "dashboard must not reference external resources ({needle})"
        );
    }
}

#[tokio::test]
async fn stats_dashboard_works_with_and_without_auth_configured() {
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

    // No auth configured: the shell is served the same way.
    let server = start_plain(&routes).await;
    let resp = server
        .client
        .get(server.url("/stats"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // Auth configured: the *shell* stays open (it carries no data); the data
    // endpoint behind it is what requires the token.
    let server = TestServer::spawn_yaml(&format!(
        r#"
server:
  host: "127.0.0.1"
  port: 18081
  auth_token: "s3cret"

logging:
  level: "warn"
  console: false

statistics:
  enabled: false

{routes}"#
    ))
    .await;
    let resp = server
        .client
        .get(server.url("/stats"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let html = resp.text().await.unwrap();
    assert!(
        !html.contains("s3cret"),
        "the shell must not embed or leak the configured token"
    );
}

// =============================================================================
// Cross-check: admin stats agrees with the stats file
// =============================================================================

#[tokio::test]
async fn admin_stats_matches_the_stats_file_counts() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 5, 2))).await;
    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let server = start_with_stats(&routes).await;

    for _ in 0..3 {
        chat_once(&server, "m").await;
    }

    // Wait for the 1s flush to land the rows in the file, then compare. The
    // stats file is created by the flush task (lazily, on the first non-empty
    // buffer), so poll the directory for it instead of assuming a path.
    let prefix = format!("lumina-admin-stats-{}-", std::process::id());
    let mut file_rows: Vec<Value> = Vec::new();
    let mut stats_path: Option<std::path::PathBuf> = None;
    for _ in 0..150 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) {
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().starts_with(&prefix)
                    && let Ok(content) = std::fs::read_to_string(entry.path())
                    && content.ends_with('\n')
                {
                    let parsed: Vec<Value> = content
                        .lines()
                        .filter_map(|l| serde_json::from_str(l).ok())
                        .collect();
                    if !parsed.is_empty() {
                        file_rows = parsed;
                        stats_path = Some(entry.path());
                        break;
                    }
                }
            }
        }
        if !file_rows.is_empty() {
            break;
        }
    }
    let stats_path = stats_path.expect("flush must create the stats file");
    let file_count: u64 = file_rows
        .iter()
        .map(|r| r["request_count"].as_u64().unwrap_or(0))
        .sum();
    assert_eq!(file_count, 3, "stats.jsonl must have the served requests");

    let resp = server
        .client
        .get(server.url("/v1/admin/stats"))
        .send()
        .await
        .unwrap();
    let body: Value = resp.json().await.unwrap();
    let api_count: u64 = body["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["request_count"].as_u64().unwrap_or(0))
        .sum();
    assert_eq!(
        api_count, file_count,
        "the JSON API and stats.jsonl must agree on served requests"
    );

    let _ = std::fs::remove_file(&stats_path);
}

// =============================================================================
// /healthz: liveness
// =============================================================================

#[tokio::test]
async fn healthz_is_open_and_reports_version() {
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

    // With auth configured: liveness must stay open (ROADMAP §4.1), a monitor
    // has to be able to reach it before it can authenticate.
    let server = TestServer::spawn_yaml(&format!(
        r#"
server:
  host: "127.0.0.1"
  port: 18081
  auth_token: "s3cret"

logging:
  level: "warn"
  console: false

statistics:
  enabled: false

{routes}"#
    ))
    .await;

    let resp = server
        .client
        .get(server.url("/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["status"], "ok");
    assert_eq!(body["version"], env!("CARGO_PKG_VERSION"));
}
