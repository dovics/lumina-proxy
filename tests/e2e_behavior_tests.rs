//! End-to-end tests for behaviour that only shows up once requests actually
//! flow: statistics being written, weighted upstream selection, config reload.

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

// =============================================================================
// Statistics: a served request must land in stats.jsonl
// =============================================================================

#[tokio::test]
async fn served_request_is_recorded_in_stats_file() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 11, 4))).await;

    let stats_path = std::env::temp_dir().join(format!(
        "lumina-e2e-stats-{}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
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
        stats_path.display()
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

    let path = std::env::temp_dir().join(format!(
        "lumina-e2e-statscfg-{}-{}.yaml",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, &yaml).unwrap();

    let config = lumina::config::Config::load_and_validate(path.to_str().unwrap())
        .expect("stats test config must be valid");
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
    let resp = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // Wait for the 1s aggregation tick to flush.
    let mut content = None;
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if let Ok(c) = std::fs::read_to_string(&stats_path)
            && !c.trim().is_empty()
        {
            content = Some(c);
            break;
        }
    }

    let content = content.expect("a served request must produce a stats row");
    let row: Value = serde_json::from_str(content.lines().next().unwrap()).unwrap();

    assert_eq!(row["model"], "m");
    assert_eq!(row["request_count"], 1);
    assert_eq!(row["success_count"], 1);
    assert_eq!(row["total_prompt_tokens"], 11);
    assert_eq!(row["total_completion_tokens"], 4);

    let _ = std::fs::remove_file(&stats_path);
    let _ = std::fs::remove_file(&path);
}

// =============================================================================
// Weighted routing: both upstreams receive traffic, in proportion to weight
// =============================================================================

#[tokio::test]
async fn weighted_routing_spreads_requests_across_upstreams() {
    // Two mock upstreams; weight 3:1. Over many requests both must see traffic
    // and the heavy one must dominate.
    let heavy = MockUpstream::with_reply(Reply::Json(openai_reply("heavy", 1, 1))).await;
    let light = MockUpstream::with_reply(Reply::Json(openai_reply("light", 1, 1))).await;

    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{heavy_url}/v1/chat/completions"
    api_key: "k"
    weight: 9
    enabled: true
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{light_url}/v1/chat/completions"
    api_key: "k"
    weight: 1
    enabled: true"#,
        heavy_url = heavy.url,
        light_url = light.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    for _ in 0..60 {
        let (status, _) = server.chat(user_msg("m")).await;
        assert_eq!(status, 200);
    }

    let heavy_hits = heavy.recorded().len();
    let light_hits = light.recorded().len();

    assert_eq!(
        heavy_hits + light_hits,
        60,
        "every request must be routed once"
    );
    assert!(light_hits > 0, "weight-1 upstream got no traffic at all");
    assert!(
        heavy_hits > light_hits,
        "weight-9 upstream ({heavy_hits}) should dominate weight-1 ({light_hits})"
    );
}

#[tokio::test]
async fn disabled_upstream_receives_no_traffic() {
    let active = MockUpstream::with_reply(Reply::Json(openai_reply("active", 1, 1))).await;
    let drained = MockUpstream::with_reply(Reply::Json(openai_reply("drained", 1, 1))).await;

    let routes = format!(
        r#"routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{active_url}/v1/chat/completions"
    api_key: "k"
    enabled: true
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{drained_url}/v1/chat/completions"
    api_key: "k"
    enabled: false"#,
        active_url = active.url,
        drained_url = drained.url
    );
    let (server, _) = TestServer::start(&routes, "").await;

    for _ in 0..20 {
        let (status, body) = server.chat(user_msg("m")).await;
        assert_eq!(status, 200);
        assert_eq!(body["choices"][0]["message"]["content"], "active");
    }

    assert!(
        drained.recorded().is_empty(),
        "a disabled upstream must never be dialled"
    );
}

// =============================================================================
// Hot reload
// =============================================================================

#[tokio::test]
async fn config_reload_switches_routing_without_restart() {
    let first = MockUpstream::with_reply(Reply::Json(openai_reply("from-first", 1, 1))).await;
    let second = MockUpstream::with_reply(Reply::Json(openai_reply("from-second", 1, 1))).await;

    let template = |url: &str| {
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
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true
"#
        )
    };

    let path = std::env::temp_dir().join(format!(
        "lumina-e2e-reload-{}-{}.yaml",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, template(&first.url)).unwrap();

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

    // Before reload -> first upstream
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "from-first");

    // Rewrite the config to point at the second upstream, then reload.
    std::fs::write(&path, template(&second.url)).unwrap();
    let resp = client
        .post(format!("{base}/v1/admin/reload-config"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "reload must succeed");

    // After reload -> second upstream
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    let body: Value = resp.json().await.unwrap();
    assert_eq!(
        body["choices"][0]["message"]["content"], "from-second",
        "reload must take effect without a restart"
    );

    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn invalid_config_reload_keeps_old_config_active() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("still-works", 1, 1))).await;

    let good = format!(
        r#"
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
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true
"#,
        url = upstream.url
    );

    let path = std::env::temp_dir().join(format!(
        "lumina-e2e-badreload-{}-{}.yaml",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, &good).unwrap();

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

    // Write a config that fails validation (weight 0).
    std::fs::write(
        &path,
        good.replace("enabled: true", "weight: 0\n    enabled: true"),
    )
    .unwrap();

    let resp = client
        .post(format!("{base}/v1/admin/reload-config"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400, "invalid config must be rejected");

    // The old config must still serve traffic.
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "old config must stay active");
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "still-works");

    let _ = std::fs::remove_file(&path);
}
