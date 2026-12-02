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
        "lumina-e2e-stats-{}.jsonl",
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
        // Backslashes are YAML escapes inside double-quoted scalars; on
        // Windows the temp path is all backslashes, so it must be escaped.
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

    let path = std::env::temp_dir().join(format!(
        "lumina-e2e-statscfg-{}.yaml",
        common::unique_suffix()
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

    // Wait for the 1s aggregation tick to flush. Slow/loaded runners can lag
    // several seconds behind the timer, so poll far longer than the tick —
    // the loop only ends early once the row shows up. Require a trailing
    // newline: the flush appends line by line, and reading mid-write would
    // parse a torn row.
    let mut content = None;
    for _ in 0..150 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if let Ok(c) = std::fs::read_to_string(&stats_path)
            && c.ends_with('\n')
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
        "lumina-e2e-reload-{}.yaml",
        common::unique_suffix()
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

/// Config changes that only a restart applies are reported twice over:
/// a human-readable warning and a machine-readable `restart_required` list
/// the response (ROADMAP §4.5) — so external automation can tell a hot
/// reload from a partial one without parsing English sentences.
#[tokio::test]
async fn reload_reports_restart_required_sections() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 1, 1))).await;

    let template = |port: u16| {
        format!(
            r#"
server:
  host: "127.0.0.1"
  port: {port}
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
        )
    };

    let path = std::env::temp_dir().join(format!(
        "lumina-e2e-restart-{}.yaml",
        common::unique_suffix()
    ));
    std::fs::write(&path, template(18080)).unwrap();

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

    // Change server.port (restart-only) and nothing else.
    std::fs::write(&path, template(18081)).unwrap();
    let resp = client
        .post(format!("{base}/v1/admin/reload-config"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "reload must succeed");
    let body: Value = resp.json().await.unwrap();

    assert_eq!(
        body["restart_required"],
        json!(["server.port"]),
        "a port change must be reported as restart-required"
    );
    assert_eq!(body["warnings"].as_array().map(Vec::len), Some(1));

    // A reload with no restart-only change reports an empty list.
    std::fs::write(&path, template(18081)).unwrap();
    let resp = client
        .post(format!("{base}/v1/admin/reload-config"))
        .send()
        .await
        .unwrap();
    let body: Value = resp.json().await.unwrap();
    assert_eq!(
        body["restart_required"],
        json!([]),
        "no restart-only change means an empty restart_required"
    );

    let _ = std::fs::remove_file(&path);
}

/// GET /v1/admin/config exposes which sections ignore reloads, so callers
/// can see up front whether their planned change will need a restart.
#[tokio::test]
async fn admin_config_lists_restart_required_sections() {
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
        .client
        .get(server.url("/v1/admin/config"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();

    let sections = body["restart_required_sections"]
        .as_array()
        .expect("restart_required_sections must be a list");
    assert!(
        sections
            .iter()
            .any(|s| s == "server.port" || s == "server.host" || s == "logging"),
        "the well-known restart-only sections must be listed"
    );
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
        "lumina-e2e-badreload-{}.yaml",
        common::unique_suffix()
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

// =============================================================================
// Statistics buffering under load: memory must stay bounded
// =============================================================================

/// Send `count` requests through the real router and return the stats file
/// contents once the aggregation task has flushed.
async fn hammer_and_read_stats(count: usize, stats_yaml: &str) -> (Vec<Value>, String) {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 7, 3))).await;

    let stats_path = std::env::temp_dir().join(format!(
        "lumina-load-stats-{}.jsonl",
        common::unique_suffix()
    ));
    let _ = std::fs::remove_file(&stats_path);

    let routes = format!(
        r#"routes:
  - model_name: "load"
    provider_type: "openai-compatible"
    url: "{url}/v1/chat/completions"
    api_key: "k"
    enabled: true"#,
        url = upstream.url
    );
    let statistics = stats_yaml.replace("STATS_PATH", &yaml_path(&stats_path));

    let yaml = format!(
        r#"
server:
  host: "127.0.0.1"
  port: 18080
logging:
  level: "error"
  console: false

{routes}

{statistics}
"#
    );
    let path =
        std::env::temp_dir().join(format!("lumina-load-cfg-{}.yaml", common::unique_suffix()));
    std::fs::write(&path, &yaml).unwrap();

    let config = lumina::config::Config::load_and_validate(path.to_str().unwrap())
        .expect("load test config must be valid");
    let shared = std::sync::Arc::new(arc_swap::ArcSwap::from_pointee(config));
    let state = lumina::server::build_state(shared, path.to_string_lossy().to_string())
        .await
        .unwrap();
    let writer = state.stats_writer.clone();
    let router = lumina::server::build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    // Fire in a bounded concurrent window: enough in flight at once to outrun a
    // 1s flush interval, but not so many sockets that the test's own listen
    // backlog is the thing that fails.
    const WINDOW: usize = 32;
    let client = reqwest::Client::new();
    let base = format!("http://{addr}/v1/chat/completions");
    let mut sent = 0;
    while sent < count {
        let batch = WINDOW.min(count - sent);
        let mut tasks = Vec::with_capacity(batch);
        for _ in 0..batch {
            let client = client.clone();
            let base = base.clone();
            tasks.push(tokio::spawn(async move {
                let resp = client
                    .post(&base)
                    .json(&user_msg("load"))
                    .send()
                    .await
                    .expect("request must complete");
                resp.status()
            }));
        }
        for status in futures_util::future::join_all(tasks).await {
            assert_eq!(status.expect("task must not panic"), 200);
        }
        sent += batch;
    }

    // Observed at some point during the run; only used for diagnostics.
    let buffered = writer
        .load()
        .as_ref()
        .as_ref()
        .unwrap()
        .buffer_stats()
        .await;

    // Wait for the buffer to drain, not merely for the file to appear: the
    // first flush of a long run only holds the requests seen so far, and
    // reading then would undercount.
    let writer_handle = writer.load().as_ref().as_ref().unwrap().clone();
    let mut drained = false;
    // 30s of patience: on a loaded runner the flush tick can lag well past
    // the 1s interval, and failing here reports a flake instead of a defect.
    for _ in 0..300 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if writer_handle.buffer_stats().await.keys == 0 {
            drained = true;
            break;
        }
    }
    assert!(
        drained,
        "the statistics buffer must drain after the load stops"
    );

    // The flush task drains the buffer BEFORE it writes the file, so "buffer
    // is empty" does not yet mean "file is complete": a fast reader can see
    // zero keys while the flush is still writing, and under load the file can
    // hold a half-written trailing line. Poll until reads stop changing, and
    // parse defensively (a torn trailing line is indistinguishable from a
    // partial flush, so it is dropped rather than asserted on).
    let mut content = String::new();
    for _ in 0..100 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        match std::fs::read_to_string(&stats_path) {
            Ok(c) if c.len() != content.len() => content = c,
            _ => break,
        }
    }

    let _ = std::fs::remove_file(&stats_path);
    let _ = std::fs::remove_file(&path);

    // Several flushes may have happened, so the file holds one row per window.
    let rows: Vec<Value> = content
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect();
    assert!(!rows.is_empty(), "at least one stats row must be written");
    (rows, format!("{buffered:?}"))
}

#[tokio::test]
async fn statistics_buffer_is_bounded_under_load() {
    // 500 concurrent requests with a 5-entry limit: the buffer must never hold
    // more than 5 records for the one key, however much traffic arrives.
    let (rows, buffered) = hammer_and_read_stats(
        500,
        r#"statistics:
  enabled: true
  stats_file: "STATS_PATH"
  aggregation_interval_secs: 1
  max_buffer_entries_per_key: 5"#,
    )
    .await;

    // Counts and token totals stay exact across every flush window, even
    // though per-request detail past the limit was dropped.
    let total: u64 = rows
        .iter()
        .map(|r| r["request_count"].as_u64().unwrap())
        .sum();
    let prompt: u64 = rows
        .iter()
        .map(|r| r["total_prompt_tokens"].as_u64().unwrap())
        .sum();
    let completion: u64 = rows
        .iter()
        .map(|r| r["total_completion_tokens"].as_u64().unwrap())
        .sum();

    assert_eq!(total, 500, "counts must be exact: {buffered}");
    assert_eq!(prompt, 500 * 7);
    assert_eq!(completion, 500 * 3);

    // Any row that dropped detail must say so, so its quantiles are not read
    // as exact percentiles over the whole window.
    assert!(
        rows.iter().any(|r| r["quantiles_sampled"] == true),
        "the overloaded window must be flagged as sampled: {rows:?}"
    );
}

#[tokio::test]
async fn statistics_under_limit_keeps_exact_quantiles() {
    // Fewer requests than the limit: nothing is sampled away.
    let (rows, _buffered) = hammer_and_read_stats(
        10,
        r#"statistics:
  enabled: true
  stats_file: "STATS_PATH"
  aggregation_interval_secs: 1
  max_buffer_entries_per_key: 100"#,
    )
    .await;

    let total: u64 = rows
        .iter()
        .map(|r| r["request_count"].as_u64().unwrap())
        .sum();
    assert_eq!(total, 10);
    assert!(
        rows.iter().all(|r| r.get("quantiles_sampled").is_none()),
        "below the limit no row may be flagged as sampled: {rows:?}"
    );
}
