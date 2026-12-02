//! Shared harness for end-to-end tests.
//!
//! Two pieces:
//!
//! * [`MockUpstream`] — a real HTTP server that answers in each provider's true
//!   wire format and records every request it receives (path, headers, body).
//!   Recording is what lets a test assert *how* Lumina talked to the upstream,
//!   which is the only way to catch wrong auth headers or wrong URL paths.
//! * [`TestServer`] — stands up Lumina's real router ([`lumina::server`]) on an
//!   ephemeral port, pointed at a mock upstream via a generated config.
//!
//! Tests then talk HTTP to Lumina exactly as a client would.

#![allow(dead_code)]

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::{Json, Router};
use serde_json::{Value, json};

// =============================================================================
// Mock upstream
// =============================================================================

/// One request as the mock upstream saw it.
#[derive(Debug, Clone)]
pub struct Recorded {
    pub method: String,
    pub path: String,
    pub headers: HashMap<String, String>,
    pub body: Value,
}

impl Recorded {
    /// Case-insensitive header lookup; HTTP header names are case-insensitive.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(|s| s.as_str())
    }
}

/// How the mock should answer a given path.
#[derive(Debug, Clone)]
pub enum Reply {
    /// 200 with this JSON body.
    Json(Value),
    /// 200 with these SSE frames. Each tuple is `(event_name, data)`; `None`
    /// means a bare `data:` line.
    Sse(Vec<(Option<String>, Value)>),
    /// An error status with a plain-text body.
    Error(StatusCode, String),
    /// Accept the connection and never answer, so the client blocks. Used to
    /// exercise timeouts.
    Never,
    /// Wait, then produce the inner reply.
    Delayed(Duration, Box<Reply>),
}

/// Router closure answering by path.
type ReplyFn = Arc<dyn Fn(&str) -> Reply + Send + Sync>;
/// State shared by the mock: the request log and the reply router.
type MockState = (Arc<Mutex<Vec<Recorded>>>, ReplyFn);

/// A mock upstream server. Dropping it does not stop the server (it runs on the
/// Tokio runtime for the test's lifetime); the port simply stops being used.
pub struct MockUpstream {
    pub addr: SocketAddr,
    pub url: String,
    log: Arc<Mutex<Vec<Recorded>>>,
}

impl MockUpstream {
    /// Start a mock that dispatches by path using `router`.
    pub async fn start<F>(router: F) -> Self
    where
        F: Fn(&str) -> Reply + Send + Sync + 'static,
    {
        let log: Arc<Mutex<Vec<Recorded>>> = Arc::new(Mutex::new(Vec::new()));
        let log_for_handler = log.clone();
        let router = Arc::new(router);

        let app = Router::new()
            .fallback(any(handle))
            .with_state((log_for_handler, router));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        Self {
            addr,
            url: format!("http://{}", addr),
            log,
        }
    }

    /// Start a mock with one fixed reply for every path.
    pub async fn with_reply(reply: Reply) -> Self {
        let reply = Arc::new(reply);
        Self::start(move |_path| (*reply).clone()).await
    }

    /// Same, but waits `delay` before answering — lets a test distinguish
    /// concurrent from serial callers by measuring elapsed time.
    pub async fn with_delay(delay: Duration, reply: Reply) -> Self {
        let reply = Arc::new(reply);
        Self::start(move |_path| Reply::Delayed(delay, Box::new((*reply).clone()))).await
    }

    /// Every request received so far, oldest first.
    pub fn recorded(&self) -> Vec<Recorded> {
        self.log.lock().unwrap().clone()
    }

    /// Requests whose path contains `needle`.
    pub fn recorded_at(&self, needle: &str) -> Vec<Recorded> {
        self.recorded()
            .into_iter()
            .filter(|r| r.path.contains(needle))
            .collect()
    }

    /// Assert-exactly-one helper: the single request matching `needle`.
    pub fn only_request_at(&self, needle: &str) -> Recorded {
        let hits = self.recorded_at(needle);
        assert_eq!(
            hits.len(),
            1,
            "expected exactly one request at {needle}, got {}: {:?}",
            hits.len(),
            hits.iter().map(|r| &r.path).collect::<Vec<_>>()
        );
        hits.into_iter().next().unwrap()
    }
}

async fn handle(
    State((log, router)): State<MockState>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let path = uri.path().to_string();
    let query = uri.query().unwrap_or_default().to_string();
    // Include the query string: Gemini's stream endpoint is distinguished only
    // by `?alt=sse`.
    let path_and_query = if query.is_empty() {
        path.clone()
    } else {
        format!("{path}?{query}")
    };

    let bytes = axum::body::to_bytes(body, 32 * 1024 * 1024)
        .await
        .unwrap_or_default();
    let body_json: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);

    let mut header_map = HashMap::new();
    for (k, v) in headers.iter() {
        header_map.insert(
            k.as_str().to_ascii_lowercase(),
            v.to_str().unwrap_or_default().to_string(),
        );
    }

    log.lock().unwrap().push(Recorded {
        method: method.to_string(),
        path: path_and_query.clone(),
        headers: header_map,
        body: body_json,
    });

    respond(router(&path_and_query), path_and_query).await
}

/// Turn a `Reply` into an HTTP response. Split out so `Reply::Delayed` can
/// recurse without awaiting inside a match arm.
async fn respond(reply: Reply, _path: String) -> Response {
    match reply {
        Reply::Json(value) => (StatusCode::OK, Json(value)).into_response(),
        Reply::Error(status, message) => (status, message).into_response(),
        Reply::Delayed(delay, inner) => {
            tokio::time::sleep(delay).await;
            Box::pin(respond(*inner, _path)).await
        }
        Reply::Never => {
            // Hold the request open. The client must give up on its own.
            std::future::pending::<()>().await;
            unreachable!("a pending future never returns")
        }
        Reply::Sse(frames) => {
            let mut body = String::new();
            for (event, data) in frames {
                if let Some(name) = event {
                    body.push_str(&format!("event: {name}\n"));
                }
                body.push_str(&format!(
                    "data: {}\n\n",
                    serde_json::to_string(&data).unwrap()
                ));
            }
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(Body::from(body))
                .unwrap()
        }
    }
}

// =============================================================================
// Provider-shaped replies
// =============================================================================

/// An OpenAI-style chat.completion body.
pub fn openai_reply(content: &str, prompt_tokens: u32, completion_tokens: u32) -> Value {
    json!({
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1,
        "model": "upstream-model",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
    })
}

/// OpenAI-style SSE frames for a streamed reply.
pub fn openai_sse(content_parts: &[&str], prompt_tokens: u32, completion_tokens: u32) -> Reply {
    let mut frames: Vec<(Option<String>, Value)> = content_parts
        .iter()
        .map(|part| {
            (
                None,
                json!({
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "upstream-model",
                    "choices": [{ "index": 0, "delta": { "content": part }, "finish_reason": null }]
                }),
            )
        })
        .collect();

    frames.push((
        None,
        json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "upstream-model",
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        }),
    ));

    Reply::Sse(frames)
}

/// An OpenAI SSE stream whose frames carry **no** usage block, as some
/// openai-compatible gateways do. Used to exercise the proxy's usage-synthesis
/// path, which must stay silent when the upstream reports usage itself.
pub fn openai_sse_without_usage(content_parts: &[&str]) -> Reply {
    let frames: Vec<(Option<String>, Value)> = content_parts
        .iter()
        .enumerate()
        .map(|(i, part)| {
            let is_last = i == content_parts.len() - 1;
            (
                None,
                json!({
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "upstream-model",
                    "choices": [{
                        "index": 0,
                        "delta": if is_last { json!({}) } else { json!({ "content": part }) },
                        "finish_reason": if is_last { json!("stop") } else { Value::Null }
                    }]
                }),
            )
        })
        .collect();

    Reply::Sse(frames)
}

/// An Anthropic Messages API response body (the real shape, not OpenAI's).
pub fn anthropic_reply(content: &str, input_tokens: u32, output_tokens: u32) -> Value {
    json!({
        "id": "msg_mock",
        "type": "message",
        "role": "assistant",
        "model": "upstream-model",
        "content": [{ "type": "text", "text": content }],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": { "input_tokens": input_tokens, "output_tokens": output_tokens }
    })
}

/// An Anthropic Messages SSE stream in the **real** event shape.
///
/// Real Anthropic SSE puts `id`/`model` only on `message_start`; the per-frame
/// copies older fixtures carried were an artifact of a parser that required
/// them on every frame. Keeping the real shape here is the regression test.
pub fn anthropic_sse(content_parts: &[&str], input_tokens: u32, output_tokens: u32) -> Reply {
    let mut frames: Vec<(Option<String>, Value)> = vec![(
        Some("message_start".to_string()),
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_mock",
                "type": "message",
                "role": "assistant",
                "model": "upstream-model",
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": { "input_tokens": input_tokens, "output_tokens": 1 }
            }
        }),
    )];

    for part in content_parts {
        frames.push((
            Some("content_block_delta".to_string()),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": part }
            }),
        ));
    }

    frames.push((
        Some("message_delta".to_string()),
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn", "stop_sequence": null },
            "usage": { "output_tokens": output_tokens }
        }),
    ));
    frames.push((
        Some("message_stop".to_string()),
        json!({ "type": "message_stop" }),
    ));

    Reply::Sse(frames)
}

/// An Anthropic Messages SSE stream carrying extended thinking: a thinking
/// block followed by a text block, in the real frame shape (no per-frame
/// `id`/`model`). Exercises the thinking-delta forwarding path end to end.
pub fn anthropic_sse_with_thinking(
    thinking_parts: &[&str],
    text_parts: &[&str],
    input_tokens: u32,
    output_tokens: u32,
) -> Reply {
    let mut frames: Vec<(Option<String>, Value)> = vec![(
        Some("message_start".to_string()),
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_mock",
                "type": "message",
                "role": "assistant",
                "model": "upstream-model",
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": { "input_tokens": input_tokens, "output_tokens": 1 }
            }
        }),
    )];

    frames.push((
        Some("content_block_start".to_string()),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "thinking", "thinking": "" }
        }),
    ));
    for part in thinking_parts {
        frames.push((
            Some("content_block_delta".to_string()),
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "thinking_delta", "thinking": part }
            }),
        ));
    }
    frames.push((
        Some("content_block_stop".to_string()),
        json!({ "type": "content_block_stop", "index": 0 }),
    ));

    frames.push((
        Some("content_block_start".to_string()),
        json!({
            "type": "content_block_start",
            "index": 1,
            "content_block": { "type": "text", "text": "" }
        }),
    ));
    for part in text_parts {
        frames.push((
            Some("content_block_delta".to_string()),
            json!({
                "type": "content_block_delta",
                "index": 1,
                "delta": { "type": "text_delta", "text": part }
            }),
        ));
    }
    frames.push((
        Some("content_block_stop".to_string()),
        json!({ "type": "content_block_stop", "index": 1 }),
    ));

    frames.push((
        Some("message_delta".to_string()),
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn", "stop_sequence": null },
            "usage": { "output_tokens": output_tokens }
        }),
    ));
    frames.push((
        Some("message_stop".to_string()),
        json!({ "type": "message_stop" }),
    ));

    Reply::Sse(frames)
}

/// A Gemini `generateContent` response body in camelCase.
pub fn gemini_reply(content: &str, prompt_tokens: u32, candidates_tokens: u32) -> Value {
    json!({
        "candidates": [{
            "content": { "role": "model", "parts": [{ "text": content }] },
            "finishReason": "STOP"
        }],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": candidates_tokens,
            "totalTokenCount": prompt_tokens + candidates_tokens
        }
    })
}

/// An Ollama `/api/chat` response body.
pub fn ollama_reply(content: &str, prompt_eval: u32, eval: u32) -> Value {
    json!({
        "model": "upstream-model",
        "created_at": "2025-01-01T00:00:00Z",
        "message": { "role": "assistant", "content": content },
        "done": true,
        "prompt_eval_count": prompt_eval,
        "eval_count": eval
    })
}

// =============================================================================
// Lumina under test
// =============================================================================

/// Escape a path for a double-quoted YAML scalar. On Windows the temp dir is
/// `C:\Users\...\Temp\...`; a raw backslash inside `"..."` starts a YAML
/// escape sequence, so `\Users` fails with "did not find expected hexadecimal
/// number" (\U) and any config embedding such a path cannot be parsed — which
/// is exactly what made the statistics e2e tests kill the whole windows test
/// run while passing everywhere else. Doubling backslashes makes the scalar
/// round-trip into the same path on every OS.
pub fn yaml_path(p: &std::path::Path) -> String {
    p.to_string_lossy().replace('\\', "\\\\")
}

/// A per-process unique suffix for temp file names. `pid + nanoseconds` is
/// NOT unique: two parallel test threads that format their name within the
/// same clock tick get the same name, and one then validates the other's
/// half-written file (`Config::load_and_validate` panics with a YAML parse
/// error far away from the real bug). An atomic counter disambiguates within
/// the process.
pub fn unique_suffix() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    format!(
        "{}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    )
}

/// A running Lumina instance with its real router.
pub struct TestServer {
    pub addr: SocketAddr,
    pub base: String,
    pub client: reqwest::Client,
    /// Kept alive so the temp config file outlives the server.
    _config_path: std::path::PathBuf,
}

impl TestServer {
    /// Start Lumina with `routes` pointing at `upstream_url`.
    ///
    /// `extra` lets a test override any other config section (auth, statistics,
    /// cors…). Returns the running server and its config path.
    pub async fn start(routes_yaml: &str, extra_yaml: &str) -> (Self, std::path::PathBuf) {
        let yaml = format!(
            r#"
server:
  host: "127.0.0.1"
  # Never bound by the test: TestServer binds its own ephemeral listener and
  # hands the router to it, so this value only has to pass validation.
  port: 18080

logging:
  level: "warn"
  console: false

statistics:
  enabled: false

{routes_yaml}
{extra_yaml}
"#
        );

        let path = std::env::temp_dir().join(format!("lumina-e2e-{}.yaml", unique_suffix()));
        std::fs::write(&path, &yaml).unwrap();

        let config = lumina::config::Config::load_and_validate(path.to_str().unwrap())
            .expect("generated test config must be valid");

        let shared = Arc::new(arc_swap::ArcSwap::from_pointee(config));
        let state = lumina::server::build_state(shared, path.to_string_lossy().to_string())
            .await
            .expect("state must build");
        let router = lumina::server::build_router(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .unwrap();

        (
            Self {
                addr,
                base: format!("http://{}", addr),
                client,
                _config_path: path.clone(),
            },
            path,
        )
    }

    /// Start Lumina with a caller-supplied `server:` block (timeouts, cache TTL,
    /// ...) instead of the default one. `routes_yaml` still carries the routes.
    pub async fn start_with_server_yaml(routes_yaml: &str, server_yaml: &str) -> Self {
        let yaml = format!("{server_yaml}\n{routes_yaml}\n");
        Self::spawn_from_yaml("lumina-e2e-custom", &yaml).await
    }

    /// Write a complete config (server + logging + statistics + routes, all
    /// caller-supplied) to a temp file and serve it. For tests that need full
    /// control — e.g. an enabled `statistics:` block, which the default
    /// `start` constructor pins to disabled.
    pub async fn spawn_yaml(yaml: &str) -> Self {
        Self::spawn_from_yaml("lumina-e2e-full", yaml).await
    }

    /// Write `yaml` to a temp file, assemble the real state and router, and
    /// serve them on an ephemeral port. Shared by every constructor below.
    async fn spawn_from_yaml(prefix: &str, yaml: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{prefix}-{}.yaml", unique_suffix()));
        std::fs::write(&path, yaml).unwrap();

        let config = lumina::config::Config::load_and_validate(path.to_str().unwrap())
            .expect("generated test config must be valid");

        let shared = Arc::new(arc_swap::ArcSwap::from_pointee(config));
        let state = lumina::server::build_state(shared, path.to_string_lossy().to_string())
            .await
            .expect("state must build");
        let router = lumina::server::build_router(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .unwrap();

        Self {
            addr,
            base: format!("http://{}", addr),
            client,
            _config_path: path,
        }
    }

    /// Start Lumina with a bearer/x-api-key token required on every endpoint.
    pub async fn start_with_auth(routes_yaml: &str, token: &str) -> Self {
        let (server, _) = Self::start_with_server_token(routes_yaml, token).await;
        server
    }

    async fn start_with_server_token(routes_yaml: &str, token: &str) -> (Self, std::path::PathBuf) {
        let yaml = format!(
            r#"
server:
  host: "127.0.0.1"
  port: 18081
  auth_token: "{token}"

logging:
  level: "warn"
  console: false

statistics:
  enabled: false

{routes_yaml}
"#
        );

        let path = std::env::temp_dir().join(format!("lumina-auth-{}.yaml", unique_suffix()));
        std::fs::write(&path, &yaml).unwrap();

        let config = lumina::config::Config::load_and_validate(path.to_str().unwrap())
            .expect("auth test config must be valid");
        let shared = Arc::new(arc_swap::ArcSwap::from_pointee(config));
        let state = lumina::server::build_state(shared, path.to_string_lossy().to_string())
            .await
            .expect("state must build");
        let router = lumina::server::build_router(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .unwrap();

        (
            Self {
                addr,
                base: format!("http://{}", addr),
                client,
                _config_path: path.clone(),
            },
            path,
        )
    }

    /// Convenience: a single OpenAI-compatible route named `model` -> upstream.
    pub async fn single_route(model: &str, upstream_url: &str) -> Self {
        let routes = format!(
            r#"routes:
  - model_name: "{model}"
    provider_type: "openai-compatible"
    url: "{upstream_url}/v1/chat/completions"
    api_key: "test-key"
    enabled: true"#
        );
        let (server, _) = Self::start(&routes, "").await;
        server
    }

    pub fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    /// POST a chat completion asking for a stream, returning (status, raw body).
    pub async fn stream(&self, body: Value) -> (StatusCode, String) {
        let resp = self
            .client
            .post(self.url("/v1/chat/completions"))
            .json(&body)
            .send()
            .await
            .expect("request must complete");
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        (status, text)
    }

    /// POST a chat completion and return (status, parsed JSON).
    pub async fn chat(&self, body: Value) -> (StatusCode, Value) {
        let resp = self.chat_response(&body).await;
        let status = resp.status();
        let value: Value = resp.json().await.unwrap_or(Value::Null);
        (status, value)
    }

    /// Like [`chat`](Self::chat), but hands back the whole response so a test
    /// can read headers. Needed for anything the proxy reports out-of-band.
    pub async fn chat_response(&self, body: &Value) -> reqwest::Response {
        self.client
            .post(self.url("/v1/chat/completions"))
            .json(body)
            .send()
            .await
            .expect("request must complete")
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self._config_path);
    }
}
