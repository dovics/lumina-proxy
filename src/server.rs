//! Server assembly: HTTP client construction, router wiring and the state that
//! both share.
//!
//! This lives in the library rather than `main.rs` so integration tests can
//! stand up the *real* router — with the real middleware, the real handlers and
//! the real conversion layer — instead of re-implementing a lookalike. Several
//! defects in this project's history (wrong auth headers, a struct serialising
//! in the wrong case, an aggregation task that was never spawned) were invisible
//! precisely because nothing ever ran the assembled server.

use std::sync::Arc;

use anyhow::Result;
use arc_swap::ArcSwap;
use axum::Router;
use axum::routing::{get, post};
use tower_http::cors::{Any, CorsLayer};

use crate::auth::auth_middleware;
use crate::config::Config;
use crate::proxy::{
    ProxyState, admin_stats_handler, audio_transcriptions_handler, completions_handler,
    count_tokens_handler, embeddings_handler, get_config_handler, healthz_handler,
    messages_handler, models_handler, proxy_handler, reload_config_handler, request_id_middleware,
    responses_handler, stats_dashboard_handler,
};
use crate::stats::StatsWriter;

/// Build the outbound `reqwest` client used for all upstream requests.
///
/// Applies the configured HTTP/HTTPS proxy. `NO_PROXY` is honoured by reqwest
/// itself via the environment.
pub fn build_client(config: &Config) -> Result<reqwest::Client> {
    // A dead upstream must fail fast rather than inherit the (long) request
    // timeout, otherwise one unreachable host stalls a request for minutes
    // while the failover logic never gets a chance to run.
    let mut builder = reqwest::Client::builder()
        .connect_timeout(config.server.connect_timeout())
        .timeout(config.server.request_timeout());

    if let Some(proxy_config) = &config.server.proxy {
        if let Some(http_proxy) = &proxy_config.http {
            builder = builder.proxy(reqwest::Proxy::http(http_proxy)?);
        }
        if let Some(https_proxy) = &proxy_config.https {
            builder = builder.proxy(reqwest::Proxy::https(https_proxy)?);
        }
        // Bypass list: users set NO_PROXY; reqwest reads it automatically.
    }

    Ok(builder.build()?)
}

/// Create the statistics writer for a config snapshot, starting its aggregation
/// task when statistics are enabled.
///
/// Returns `Ok(None)` when statistics are disabled. The aggregation task owns
/// the periodic flush, so a writer without it silently buffers forever.
pub async fn build_stats_writer(config: &Config) -> Result<Option<StatsWriter>> {
    if !config.statistics.enabled {
        return Ok(None);
    }

    let writer = StatsWriter::new(&config.statistics).await?;
    writer.start_aggregation_task();
    Ok(Some(writer))
}

/// Assemble the full `ProxyState` from a config snapshot.
pub async fn build_state(
    shared_config: Arc<ArcSwap<Config>>,
    config_path: String,
) -> Result<Arc<ProxyState>> {
    let snapshot = shared_config.load();
    let client = build_client(&snapshot)?;
    let stats_writer = build_stats_writer(&snapshot).await?;

    Ok(Arc::new(ProxyState {
        config: shared_config,
        config_path,
        client,
        stats_writer: Arc::new(ArcSwap::from_pointee(stats_writer)),
        models_cache: Arc::new(tokio::sync::Mutex::new(None)),
        in_flight: crate::proxy::in_flight::InFlightGauge::new(),
    }))
}

/// Wire every route and middleware layer into a router.
///
/// Layer order matters: axum applies layers in reverse, so CORS is added after
/// auth and therefore runs first — that is what lets an OPTIONS preflight
/// through without a token.
pub fn build_router(state: Arc<ProxyState>) -> Router {
    let config = state.config.load();

    // The `Bytes` extractor caps bodies at 2MB by default, which every
    // audio upload blows past (OpenAI's own transcription APIs accept 25MB).
    // Each handler still enforces its own 100MB sanity cap; the audio
    // endpoint additionally enforces the multipart scan cap.
    let body_limit = axum::extract::DefaultBodyLimit::max(100 * 1024 * 1024);

    let mut router = Router::new()
        .route("/v1/chat/completions", post(proxy_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .route(
            "/v1/audio/transcriptions",
            post(audio_transcriptions_handler),
        )
        .route("/v1/responses", post(responses_handler))
        .route("/v1/messages", post(messages_handler))
        .route("/v1/messages/count_tokens", post(count_tokens_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/admin/reload-config", post(reload_config_handler))
        .route("/v1/admin/config", get(get_config_handler))
        .route("/v1/admin/stats", get(admin_stats_handler))
        .route("/stats", get(stats_dashboard_handler))
        .route("/healthz", get(healthz_handler))
        .layer(body_limit)
        // Layers apply in reverse: the gauge extension is added AFTER the
        // in-flight middleware here, so it is available to that middleware
        // (axum processes inner layers first). The admin handler reads the
        // gauge from `ProxyState`, not from an extension.
        .layer(axum::middleware::from_fn(
            crate::proxy::in_flight::in_flight_middleware,
        ))
        .layer(axum::Extension(state.in_flight.clone()));

    if config.server.auth_token.is_some() {
        router = router.layer(axum::middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ));
    }

    // Outermost, so a request that fails in the auth middleware is still
    // tagged with its ID, and the ID echoed here wins over anything an
    // upstream sent back under the same name.
    router = router.layer(axum::middleware::from_fn(request_id_middleware));

    if let Some(cors_config) = &config.server.cors
        && cors_config.enabled
    {
        let mut cors = CorsLayer::new().allow_headers(Any).allow_methods(Any);

        match &cors_config.origins {
            Some(origins) if !origins.iter().any(|o| o == "*") => {
                let origin_list: Vec<_> = origins
                    .iter()
                    .map(|s| s.parse().expect("Invalid origin URL"))
                    .collect();
                cors = cors.allow_origin(origin_list);
            }
            _ => cors = cors.allow_origin(Any),
        }

        router = router.layer(cors);
    }

    router.with_state(state)
}
