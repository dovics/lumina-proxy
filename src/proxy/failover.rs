//! Upstream failover.
//!
//! Routing picks one upstream by weight; this module handles the case where
//! that upstream fails. The rule that shapes everything here: a retry is only
//! safe *before the client has seen any bytes*. Once a streaming body is
//! flowing, a switch would splice two responses together, so a failure mid
//! stream is surfaced instead of retried.
//!
//! That is why the handlers return `Err` for every pre-stream failure: it makes
//! "nothing was sent yet" a property of the type, not something the caller has
//! to reason about.

use std::time::Duration;

use axum::Json;
use axum::http::StatusCode;

use crate::config::{Config, RetryConfig, RouteConfig};
use crate::proxy::ProxyState;

/// Why an attempt failed, and whether another upstream might do better.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttemptFailure {
    /// The upstream could not be reached, or the connection broke before any
    /// response was written. Always worth trying elsewhere.
    Transport(String),
    /// The upstream answered with this status before streaming began.
    Status(u16, String),
    /// The upstream answered 2xx but with a body that is not a usable response
    /// (e.g. an HTML error page served with status 200). Another upstream may
    /// well be fine, so this is retryable.
    Malformed(String),
    /// The proxy refused to forward the request at all: it carries content
    /// this provider cannot express (an image for a text-only upstream, say).
    /// Surfaced to the client as a 4xx instead of a silently narrowed request.
    /// Retrying the *same* request against a differently-typed upstream can
    /// still succeed, so this follows the retry rules like any other failure.
    Rejected(String),
}

impl AttemptFailure {
    /// Nested providers sometimes wrap a failure; report the status the client
    /// would have seen, for logging and for the final error.
    pub fn status_code(&self) -> StatusCode {
        match self {
            AttemptFailure::Transport(_) => StatusCode::BAD_GATEWAY,
            AttemptFailure::Status(code, _) => {
                StatusCode::from_u16(*code).unwrap_or(StatusCode::BAD_GATEWAY)
            }
            AttemptFailure::Malformed(_) => StatusCode::BAD_GATEWAY,
            AttemptFailure::Rejected(_) => StatusCode::UNPROCESSABLE_ENTITY,
        }
    }

    /// Message suitable for the client-facing error body.
    pub fn message(&self) -> String {
        match self {
            AttemptFailure::Transport(m) => format!("Backend request failed: {m}"),
            AttemptFailure::Status(_, m) => format!("Backend returned error: {m}"),
            AttemptFailure::Malformed(m) => {
                format!("Backend returned an unusable response: {m}")
            }
            AttemptFailure::Rejected(m) => m.clone(),
        }
    }

    /// Whether `retry` considers this worth another upstream.
    ///
    /// A non-retryable status (400, 401, 404 ...) describes the *request*, and
    /// every upstream would reject it identically; retrying only multiplies the
    /// latency of a certain failure. Only the statuses in `retry_on_status`
    /// count, plus anything transport-level, which is upstream-specific.
    ///
    /// A [`AttemptFailure::Rejected`] is also request-shaped, but *per
    /// provider*: an image makes no sense on a text-only upstream yet is the
    /// whole point on a vision upstream, so the model's other upstreams are
    /// still worth trying.
    pub fn is_retryable(&self, retry: &RetryConfig) -> bool {
        match self {
            AttemptFailure::Transport(_) | AttemptFailure::Malformed(_) => true,
            AttemptFailure::Rejected(_) => true,
            AttemptFailure::Status(code, _) => retry.is_retryable_status(*code),
        }
    }

    /// Build the rejection for content the proxy will not forward to
    /// `provider`.
    pub fn unsupported(err: crate::types::ProxyError) -> Self {
        match err {
            crate::types::ProxyError::UnsupportedContent(m) => AttemptFailure::Rejected(m),
            other => AttemptFailure::Malformed(other.to_string()),
        }
    }
}

/// Outcome of running one attempt against one upstream.
pub type AttemptResult<T> = Result<T, AttemptFailure>;

/// Try each candidate in order until one succeeds or the failure is not
/// retryable, sleeping `backoff` between attempts.
///
/// `attempt` receives an owned copy of the route and should perform exactly one
/// upstream call. It must not have written anything to the client when it
/// returns `Err`.
///
/// The route is cloned rather than borrowed because the returned future may
/// outlive the borrow, and expressing "borrows the argument for exactly as long
/// as this future" is not possible with a `FnMut` bound. A `RouteConfig` is a
/// handful of short strings, so the copy costs nothing next to a network call.
///
/// Returns the first success, or the *last* failure — the most recent upstream's
/// error describes the freshest state of the world, and surfacing the first one
/// would report a transient blip that later attempts already moved past.
pub async fn with_failover<T, F, Fut>(
    state: &ProxyState,
    model: &str,
    candidates: &[&RouteConfig],
    retry: &RetryConfig,
    mut attempt: F,
) -> AttemptResult<T>
where
    F: FnMut(RouteConfig) -> Fut,
    Fut: std::future::Future<Output = AttemptResult<T>>,
{
    if candidates.is_empty() {
        return Err(AttemptFailure::Transport(format!(
            "No backend route configured for model: {model}"
        )));
    }

    let max_attempts = if retry.enabled {
        (retry.max_retries as usize + 1).min(candidates.len())
    } else {
        1
    };

    let mut last_failure: Option<AttemptFailure> = None;

    for (index, route) in candidates.iter().take(max_attempts).enumerate() {
        if index > 0 {
            let delay = retry.backoff_for_attempt(index as u32 - 1);
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            tracing::warn!(
                model = %model,
                attempt = index + 1,
                max_attempts = max_attempts,
                upstream = %route.upstream_label(),
                previous_error = %last_failure.as_ref().map(|f| f.message()).unwrap_or_default(),
                "Failing over to another upstream"
            );
        }

        match attempt((*route).clone()).await {
            Ok(value) => {
                if index > 0 {
                    tracing::info!(
                        model = %model,
                        attempt = index + 1,
                        upstream = %route.upstream_label(),
                        "Failover succeeded"
                    );
                }
                return Ok(value);
            }
            Err(failure) => {
                let retryable = failure.is_retryable(retry);
                tracing::warn!(
                    model = %model,
                    attempt = index + 1,
                    max_attempts = max_attempts,
                    upstream = %route.upstream_label(),
                    status = %failure.status_code(),
                    retryable = retryable,
                    error = %failure.message(),
                    "Upstream attempt failed"
                );
                record_failed_attempt(state, model, route, index + 1, &failure).await;

                if !retryable {
                    // Retrying cannot help: record it and stop.
                    return Err(failure);
                }

                last_failure = Some(failure);
            }
        }
    }

    Err(last_failure.unwrap_or_else(|| {
        AttemptFailure::Transport(format!("No upstream attempt was made for model: {model}"))
    }))
}

/// Map an attempt failure onto the `(status, json)` pair a handler returns.
pub fn failure_response(failure: AttemptFailure) -> (StatusCode, Json<serde_json::Value>) {
    let status = failure.status_code();
    (
        status,
        Json(serde_json::json!({ "error": failure.message() })),
    )
}

/// Record a failed upstream attempt in statistics, so the dashboard can show
/// upstream error rates, the 4xx/5xx split and how often failover had to
/// retry — none of which the success path records (it never sees the
/// failures that led to it). A no-op when statistics are off.
async fn record_failed_attempt(
    state: &ProxyState,
    model: &str,
    route: &RouteConfig,
    attempt: usize,
    failure: &AttemptFailure,
) {
    let writer = state.stats_writer.load();
    let Some(writer) = writer.as_ref() else {
        return;
    };
    let http_status = match failure {
        AttemptFailure::Status(code, _) => Some(*code),
        _ => None,
    };
    let metric = crate::stats::RequestMetrics {
        model: model.to_string(),
        provider: format!("{:?}", route.provider_type).to_lowercase(),
        upstream: route.upstream_label().to_string(),
        request_id: None,
        prompt_tokens: 0,
        completion_tokens: 0,
        duration_ms: 0,
        ttft_ms: None,
        tpot_ms: None,
        status: "error".to_string(),
        http_status,
        attempt: attempt as u32,
    };
    if let Err(e) = writer.write_metric(metric).await {
        tracing::warn!(
            "Failed to write statistics for failed upstream attempt: {}",
            e
        );
    }
}

/// Candidates to try for `model`, honouring the config snapshot taken at
/// request start. Returns an empty vector when nothing is configured.
pub fn candidates<'a>(config: &'a Config, model: &str) -> Vec<&'a RouteConfig> {
    config.ordered_candidates_for_model(model)
}

/// Default backoff used when a config omits `retry.backoff_ms`.
pub const DEFAULT_BACKOFF: Duration = Duration::from_millis(100);

#[cfg(test)]
mod tests {
    use super::*;

    fn route(model: &str, weight: u32) -> RouteConfig {
        RouteConfig {
            model_name: model.to_string(),
            upstream_model: None,
            provider_type: crate::config::ProviderType::OpenAiCompatible,
            base_url: Some(format!("https://upstream-{weight}.example.com")),
            url: None,
            api_key: None,
            use_native_responses: false,
            weight,
            reasoning_effort_override: None,
            tool_image_fallback: crate::config::ToolImageFallback::default(),
            vision: Default::default(),
            enabled: true,
        }
    }

    #[test]
    fn transport_failures_are_always_retryable() {
        let retry = RetryConfig::default();
        assert!(AttemptFailure::Transport("connection reset".into()).is_retryable(&retry));
    }

    #[test]
    fn malformed_success_is_retryable() {
        let retry = RetryConfig::default();
        assert!(AttemptFailure::Malformed("html body".into()).is_retryable(&retry));
    }

    #[test]
    fn overload_and_gateway_statuses_are_retryable() {
        let retry = RetryConfig::default();
        for code in [429, 502, 503, 504] {
            assert!(
                AttemptFailure::Status(code, "x".into()).is_retryable(&retry),
                "{code} should be retryable"
            );
        }
    }

    #[test]
    fn client_errors_are_not_retryable() {
        // Every upstream would reject these identically, so a retry is pure
        // added latency.
        let retry = RetryConfig::default();
        for code in [400, 401, 403, 404, 422] {
            assert!(
                !AttemptFailure::Status(code, "x".into()).is_retryable(&retry),
                "{code} must not be retried"
            );
        }
    }

    #[test]
    fn retry_on_status_is_configurable() {
        let retry = RetryConfig {
            retry_on_status: vec![418],
            ..RetryConfig::default()
        };
        assert!(AttemptFailure::Status(418, "teapot".into()).is_retryable(&retry));
        assert!(!AttemptFailure::Status(503, "unavailable".into()).is_retryable(&retry));
    }

    #[test]
    fn backoff_grows_and_is_capped() {
        let retry = RetryConfig {
            backoff_ms: Some(100),
            backoff_max_ms: Some(500),
            ..RetryConfig::default()
        };
        assert_eq!(retry.backoff_for_attempt(0), Duration::from_millis(100));
        assert_eq!(retry.backoff_for_attempt(1), Duration::from_millis(200));
        assert_eq!(retry.backoff_for_attempt(2), Duration::from_millis(400));
        // Capped, and a large attempt number must not overflow
        assert_eq!(retry.backoff_for_attempt(3), Duration::from_millis(500));
        assert_eq!(retry.backoff_for_attempt(99), Duration::from_millis(500));
    }

    #[tokio::test]
    async fn failover_stops_at_first_success() {
        let retry = RetryConfig {
            backoff_ms: Some(0),
            ..RetryConfig::default()
        };
        let routes = [route("m", 1), route("m", 1), route("m", 1)];
        let refs: Vec<&RouteConfig> = routes.iter().collect();

        let state = dummy_state().await;
        let mut seen = 0;
        let result = with_failover(&state, "m", &refs, &retry, |_r| {
            seen += 1;
            let n = seen;
            async move {
                if n < 2 {
                    Err(AttemptFailure::Status(503, "down".into()))
                } else {
                    Ok(n)
                }
            }
        })
        .await;

        assert_eq!(result, Ok(2));
        assert_eq!(seen, 2, "must not keep trying after a success");
    }

    #[tokio::test]
    async fn failover_returns_last_failure_when_all_fail() {
        let retry = RetryConfig {
            backoff_ms: Some(0),
            ..RetryConfig::default()
        };
        let routes = [route("m", 1), route("m", 1)];
        let refs: Vec<&RouteConfig> = routes.iter().collect();
        let state = dummy_state().await;

        let result: AttemptResult<()> = with_failover(&state, "m", &refs, &retry, |_r| async {
            Err(AttemptFailure::Status(503, "down".into()))
        })
        .await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn non_retryable_failure_does_not_try_again() {
        let retry = RetryConfig {
            backoff_ms: Some(0),
            ..RetryConfig::default()
        };
        let routes = [route("m", 1), route("m", 1)];
        let refs: Vec<&RouteConfig> = routes.iter().collect();
        let state = dummy_state().await;

        let mut calls = 0;
        let result: AttemptResult<()> = with_failover(&state, "m", &refs, &retry, |_r| {
            calls += 1;
            async move { Err(AttemptFailure::Status(400, "bad request".into())) }
        })
        .await;

        assert!(result.is_err());
        assert_eq!(calls, 1, "a 400 must not be retried");
    }

    #[tokio::test]
    async fn failover_disabled_means_single_attempt() {
        let retry = RetryConfig {
            enabled: false,
            backoff_ms: Some(0),
            ..RetryConfig::default()
        };
        let routes = [route("m", 1), route("m", 1)];
        let refs: Vec<&RouteConfig> = routes.iter().collect();
        let state = dummy_state().await;

        let mut calls = 0;
        let result: AttemptResult<()> = with_failover(&state, "m", &refs, &retry, |_r| {
            calls += 1;
            async move { Err(AttemptFailure::Status(503, "down".into())) }
        })
        .await;

        assert!(result.is_err());
        assert_eq!(calls, 1);
    }

    #[tokio::test]
    async fn max_retries_bounds_attempts() {
        let retry = RetryConfig {
            max_retries: 1,
            backoff_ms: Some(0),
            ..RetryConfig::default()
        };
        let routes = [route("m", 1), route("m", 1), route("m", 1), route("m", 1)];
        let refs: Vec<&RouteConfig> = routes.iter().collect();
        let state = dummy_state().await;

        let mut calls = 0;
        let _: AttemptResult<()> = with_failover(&state, "m", &refs, &retry, |_r| {
            calls += 1;
            async move { Err(AttemptFailure::Status(503, "down".into())) }
        })
        .await;

        assert_eq!(
            calls, 2,
            "max_retries: 1 means one retry, two attempts total"
        );
    }

    async fn dummy_state() -> ProxyState {
        let config = Config {
            server: crate::config::ServerConfig {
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
            logging: crate::config::LoggingConfig {
                level: "warn".to_string(),
                console: false,
                file: None,
            },
            statistics: crate::config::StatisticsConfig {
                enabled: false,
                stats_file: None,
                aggregation_interval_secs: None,
                max_buffer_entries_per_key: None,
            },
            routes: vec![],
            retry: None,
            version: 1,
            loaded_at: chrono::Utc::now(),
        };

        ProxyState {
            config: std::sync::Arc::new(arc_swap::ArcSwap::from_pointee(config)),
            config_path: String::new(),
            client: reqwest::Client::new(),
            stats_writer: std::sync::Arc::new(arc_swap::ArcSwap::from_pointee(None)),
            models_cache: std::sync::Arc::new(tokio::sync::Mutex::new(None)),
            in_flight: crate::proxy::in_flight::InFlightGauge::new(),
        }
    }
}
