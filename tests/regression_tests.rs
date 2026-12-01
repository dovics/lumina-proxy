//! Regression tests for bugs that shipped undetected because nothing exercised
//! the runtime wiring. Each test names the failure it locks down.

use std::path::PathBuf;
use std::time::Duration;

use lumina::config::Config;
use lumina::stats::{RequestMetrics, StatsWriter};

// =============================================================================
// Statistics: the aggregation task must actually be running
// =============================================================================

/// `StatsWriter::start_aggregation_task` was defined but never called from the
/// server, so `stats.jsonl` was never created no matter how much traffic came
/// through. This test drives the writer end-to-end: write a metric, wait for a
/// flush, assert the file exists and holds the aggregated row.
#[tokio::test]
async fn aggregation_task_actually_writes_the_stats_file() {
    let path = std::env::temp_dir().join(format!(
        "lumina-stats-regression-{}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_file(&path);

    let config = lumina::config::StatisticsConfig {
        enabled: true,
        stats_file: Some(path.to_string_lossy().to_string()),
        // Short interval keeps the test fast; production default is 60s.
        aggregation_interval_secs: Some(1),
        max_buffer_entries_per_key: None,
    };

    // Go through the *server's* construction path, not StatsWriter directly:
    // the defect being locked down is that the server never started the task.
    let cfg = lumina::config::Config {
        server: lumina::config::ServerConfig {
            port: 18080,
            host: "127.0.0.1".to_string(),
            auth_token: None,
            proxy: None,
            cors: None,
            connect_timeout_secs: None,
            request_timeout_secs: None,
            stream_idle_timeout_secs: None,
            models_cache_ttl_secs: None,
        },
        http_forward_proxy: None,
        logging: lumina::config::LoggingConfig {
            level: "warn".to_string(),
            console: false,
            file: None,
        },
        statistics: config.clone(),
        routes: vec![],
        retry: None,
        version: 1,
        loaded_at: chrono::Utc::now(),
    };

    let writer = lumina::server::build_stats_writer(&cfg)
        .await
        .unwrap()
        .expect("statistics are enabled, so a writer must be built");

    writer
        .write_metric(RequestMetrics {
            model: "m".to_string(),
            provider: "openai".to_string(),
            upstream: "http://up".to_string(),
            prompt_tokens: 11,
            completion_tokens: 4,
            duration_ms: 120,
            ttft_ms: Some(50),
            tpot_ms: Some(30.0),
            status: "success".to_string(),
        })
        .await
        .unwrap();

    // Wait up to ~3s for the interval tick to fire. Require a trailing
    // newline so a read racing the line-by-line flush cannot observe a torn
    // row.
    let mut found = None;
    for _ in 0..30 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if let Ok(content) = std::fs::read_to_string(&path)
            && content.ends_with('\n')
            && !content.trim().is_empty()
        {
            found = Some(content);
            break;
        }
    }

    let content = found.expect("stats file must be written once the aggregation task runs");
    let row: serde_json::Value = serde_json::from_str(content.lines().next().unwrap()).unwrap();

    assert_eq!(row["model"], "m");
    assert_eq!(row["request_count"], 1);
    assert_eq!(row["success_count"], 1);
    assert_eq!(row["total_prompt_tokens"], 11);
    assert_eq!(row["total_completion_tokens"], 4);

    let _ = std::fs::remove_file(&path);
}

/// Statistics disabled must not create a task or a file (no surprise I/O).
#[tokio::test]
async fn disabled_statistics_writes_nothing() {
    let path = std::env::temp_dir().join(format!(
        "lumina-stats-disabled-{}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_file(&path);

    let config = lumina::config::StatisticsConfig {
        enabled: false,
        stats_file: Some(path.to_string_lossy().to_string()),
        aggregation_interval_secs: Some(1),
        max_buffer_entries_per_key: None,
    };

    let writer = StatsWriter::new(&config).await.unwrap();
    writer.start_aggregation_task();
    writer
        .write_metric(RequestMetrics {
            model: "m".to_string(),
            provider: "openai".to_string(),
            upstream: "u".to_string(),
            prompt_tokens: 1,
            completion_tokens: 1,
            duration_ms: 1,
            ttft_ms: None,
            tpot_ms: None,
            status: "success".to_string(),
        })
        .await
        .unwrap();

    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert!(!path.exists(), "disabled statistics must not write a file");
}

// =============================================================================
// Config: validation must catch what startup would otherwise accept
// =============================================================================

fn write_temp_config(body: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "lumina-cfg-{}-{}.yaml",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, body).unwrap();
    path
}

/// `weight: 0` on a route used to be accepted by the parser; a zero-weight
/// upstream silently received no traffic and looked "enabled".
#[test]
fn zero_weight_route_is_rejected() {
    let path = write_temp_config(
        r#"
server:
  port: 8080
  host: "0.0.0.0"
logging:
  level: "info"
statistics:
  enabled: false
routes:
  - model_name: "m"
    provider_type: "openai"
    base_url: "https://api.example.com"
    api_key: "k"
    weight: 0
    enabled: true
"#,
    );

    let err = Config::load_and_validate(path.to_str().unwrap()).unwrap_err();
    assert!(err.contains("weight"), "unexpected error: {err}");
    let _ = std::fs::remove_file(&path);
}

/// A route with neither `url` nor `base_url` can never be dialled; it must be
/// rejected at load time rather than 500ing on the first request.
#[test]
fn route_without_any_endpoint_is_rejected() {
    let path = write_temp_config(
        r#"
server:
  port: 8080
  host: "0.0.0.0"
logging:
  level: "info"
statistics:
  enabled: false
routes:
  - model_name: "m"
    provider_type: "openai"
    api_key: "k"
    enabled: true
"#,
    );

    let err = Config::load_and_validate(path.to_str().unwrap()).unwrap_err();
    assert!(
        err.contains("url") || err.contains("base_url"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_file(&path);
}
