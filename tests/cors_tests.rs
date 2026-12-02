//! End-to-end tests for CORS behaviour (ROADMAP §4.5).
//!
//! The contract: CORS is read from the config **per request**, so a config
//! reload takes effect without a restart — the old implementation built a
//! `tower_http` CORS layer from the startup snapshot, which made CORS the one
//! documented setting where hot reload silently did nothing.

mod common;

use common::*;
use serde_json::{Value, json};

fn user_msg(model: &str) -> Value {
    json!({
        "model": model,
        "messages": [{ "role": "user", "content": "hi" }]
    })
}

/// Start Lumina with an explicit CORS config section and a mock upstream.
async fn start_with_cors(cors_yaml: &str) -> (MockUpstream, common::TestServer) {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 5, 2))).await;
    let yaml = format!(
        r#"
server:
  host: "127.0.0.1"
  port: 18080
{cors_yaml}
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
    let server = common::TestServer::spawn_yaml(&yaml).await;
    (upstream, server)
}

/// A preflight from an allowed origin gets the CORS headers and never a 401.
#[tokio::test]
async fn preflight_from_allowed_origin_is_answered_without_auth() {
    let (_upstream, server) = start_with_cors(
        r#"  cors:
    enabled: true
    origins: ["http://localhost:3000"]"#,
    )
    .await;

    let resp = server
        .client
        .request(reqwest::Method::OPTIONS, server.url("/v1/chat/completions"))
        .header("Origin", "http://localhost:3000")
        .header("Access-Control-Request-Method", "POST")
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 200, "preflight must be answered directly");
    assert_eq!(
        resp.headers().get("access-control-allow-origin"),
        Some(&"http://localhost:3000".parse().unwrap()),
        "allowed origin must be echoed"
    );
    assert!(
        resp.headers().get("access-control-allow-methods").is_some(),
        "preflight must list allowed methods"
    );
}

/// A preflight from a disallowed origin carries no allow-origin header.
#[tokio::test]
async fn preflight_from_disallowed_origin_gets_no_allow_origin() {
    let (_upstream, server) = start_with_cors(
        r#"  cors:
    enabled: true
    origins: ["http://localhost:3000"]"#,
    )
    .await;

    let resp = server
        .client
        .request(reqwest::Method::OPTIONS, server.url("/v1/chat/completions"))
        .header("Origin", "http://evil.example")
        .header("Access-Control-Request-Method", "POST")
        .send()
        .await
        .unwrap();

    assert!(
        resp.headers().get("access-control-allow-origin").is_none(),
        "disallowed origin must not receive an allow-origin header"
    );
}

/// A real request from an allowed origin is answered with allow-origin.
#[tokio::test]
async fn actual_request_from_allowed_origin_gets_allow_origin() {
    let (_upstream, server) = start_with_cors(
        r#"  cors:
    enabled: true
    origins: ["*"]"#,
    )
    .await;

    let resp = server
        .client
        .post(server.url("/v1/chat/completions"))
        .header("Origin", "http://whatever.example")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers().get("access-control-allow-origin"),
        Some(&"http://whatever.example".parse().unwrap()),
        "wildcard config mirrors any origin"
    );
}

/// Disabling CORS via reload takes effect on the very next request — the
/// whole point of the per-request middleware.
#[tokio::test]
async fn disabling_cors_takes_effect_after_reload_without_restart() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 5, 2))).await;
    let template = |cors: &str| {
        format!(
            r#"
server:
  host: "127.0.0.1"
  port: 18080
{cors}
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
        "lumina-cors-reload-{}.yaml",
        common::unique_suffix()
    ));
    std::fs::write(
        &path,
        template("  cors:\n    enabled: true\n    origins: [\"http://localhost:3000\"]"),
    )
    .unwrap();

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

    // CORS active: an allowed origin is echoed on a real request.
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Origin", "http://localhost:3000")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers().get("access-control-allow-origin"),
        Some(&"http://localhost:3000".parse().unwrap()),
        "CORS must be active before the reload"
    );

    // Rewrite the config with CORS disabled, reload.
    std::fs::write(&path, template("  cors:\n    enabled: false")).unwrap();
    let resp = client
        .post(format!("{base}/v1/admin/reload-config"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "reload must succeed");

    // Same request, same origin: no allow-origin header any more, no restart.
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Origin", "http://localhost:3000")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert!(
        resp.headers().get("access-control-allow-origin").is_none(),
        "a disabled CORS config must take effect after reload without restart"
    );

    // And the reverse: re-enabling with a new origin list also takes effect.
    std::fs::write(
        &path,
        template("  cors:\n    enabled: true\n    origins: [\"https://new.example\"]"),
    )
    .unwrap();
    let resp = client
        .post(format!("{base}/v1/admin/reload-config"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Origin", "https://new.example")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.headers().get("access-control-allow-origin"),
        Some(&"https://new.example".parse().unwrap()),
        "a newly enabled CORS config must take effect after reload"
    );

    let _ = std::fs::remove_file(&path);
}

/// The `cors: None` default behaves exactly as a request without CORS
/// middleware would: no CORS headers, normal routing.
#[tokio::test]
async fn cors_disabled_by_default_adds_no_headers() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 5, 2))).await;
    let server = common::TestServer::single_route("m", &upstream.url).await;

    let resp = server
        .client
        .post(server.url("/v1/chat/completions"))
        .header("Origin", "http://localhost:3000")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 200);
    assert!(resp.headers().get("access-control-allow-origin").is_none());
}

/// A config change to the origin list takes effect after reload.
#[tokio::test]
async fn origin_list_change_takes_effect_after_reload() {
    let upstream = MockUpstream::with_reply(Reply::Json(openai_reply("hi", 5, 2))).await;
    let template = |origins: &str| {
        format!(
            r#"
server:
  host: "127.0.0.1"
  port: 18080
  cors:
    enabled: true
    origins: {origins}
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
        "lumina-cors-origins-{}.yaml",
        common::unique_suffix()
    ));
    std::fs::write(&path, template("[\"http://old.example\"]")).unwrap();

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

    // Old origin allowed, new origin not.
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Origin", "http://old.example")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.headers().get("access-control-allow-origin"),
        Some(&"http://old.example".parse().unwrap())
    );

    std::fs::write(&path, template("[\"http://new.example\"]")).unwrap();
    let resp = client
        .post(format!("{base}/v1/admin/reload-config"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // New origin now allowed...
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Origin", "http://new.example")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.headers().get("access-control-allow-origin"),
        Some(&"http://new.example".parse().unwrap()),
        "the new origin list must be in force after reload"
    );

    // ...and the old one no longer is.
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Origin", "http://old.example")
        .json(&user_msg("m"))
        .send()
        .await
        .unwrap();
    assert!(
        resp.headers().get("access-control-allow-origin").is_none(),
        "the removed origin must stop being allowed after reload"
    );

    let _ = std::fs::remove_file(&path);
}
