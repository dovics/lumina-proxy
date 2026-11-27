//! Lumina-Proxy - LLM Routing Proxy
//! Main entry point

#![cfg_attr(windows, windows_subsystem = "windows")]

use anyhow::Result;
use arc_swap::ArcSwap;
use axum::Router;
use axum::routing::{get, post};
use std::sync::Arc;
use tokio::sync::broadcast;
use tower_http::cors::{Any, CorsLayer};

use lumina::auth::auth_middleware;
use lumina::config::Config;
use lumina::http_proxy::HttpForwardProxyServer;
use lumina::logging::init_logging;
use lumina::proxy::{
    ProxyState, count_tokens_handler, get_config_handler, messages_handler, models_handler,
    proxy_handler, reload_config_handler, responses_handler,
};
use lumina::stats::StatsWriter;

#[cfg(feature = "tray")]
use lumina::tray::TrayManager;

fn main() -> Result<()> {
    // Get config path from command line argument or use default
    let config_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "./config.yaml".to_string());

    // Load configuration
    let config = Config::load_from_file(&config_path)?;

    // Initialize logging
    init_logging(&config.logging)?;

    // Create shutdown channel
    let (shutdown_tx, _shutdown_rx) = broadcast::channel::<()>(16);

    // Create shared configuration
    let shared_config = Arc::new(ArcSwap::from_pointee(config));

    // Spawn Axum server on a background thread
    let server_addr = format!(
        "{}:{}",
        shared_config.load().server.host,
        shared_config.load().server.port
    );
    let server_config = shared_config.clone();
    let server_config_path = config_path.clone();
    let shutdown_tx_clone = shutdown_tx.clone();

    let server_handle = std::thread::spawn(move || {
        tracing::info!("Server thread started, creating Tokio runtime...");

        // Create a tokio runtime for the server thread
        let rt = match tokio::runtime::Runtime::new() {
            Ok(rt) => rt,
            Err(e) => {
                tracing::error!("Failed to create Tokio runtime: {}", e);
                return Err(e.into());
            }
        };
        tracing::info!("Tokio runtime created successfully");

        // Catch and log any error immediately - don't wait for tray exit
        let main_shutdown_rx = shutdown_tx_clone.subscribe();
        let result = rt.block_on(run_server_with_shared_config(
            server_config,
            server_config_path,
            main_shutdown_rx,
        ));
        if let Err(e) = &result {
            tracing::error!("Server failed during initialization/execution: {}", e);
        }
        result
    });

    // Start HTTP forward proxy if enabled in config
    let config_snapshot = shared_config.load();
    if let Some(proxy_config) = &config_snapshot.http_forward_proxy
        && proxy_config.enabled
    {
        let proxy_shared_config = shared_config.clone();
        let proxy_shutdown_rx = shutdown_tx.subscribe();

        tracing::info!(
            "HTTP forward proxy enabled, starting on {}:{}",
            proxy_config.host,
            proxy_config.port
        );

        std::thread::spawn(move || {
            let rt = match tokio::runtime::Runtime::new() {
                Ok(rt) => rt,
                Err(e) => {
                    tracing::error!("Failed to create Tokio runtime for proxy: {}", e);
                    return;
                }
            };

            rt.block_on(async move {
                match HttpForwardProxyServer::new(proxy_shared_config) {
                    Ok(server) => {
                        if let Err(e) = server.with_shutdown(proxy_shutdown_rx).run().await {
                            tracing::error!("HTTP forward proxy error: {}", e);
                        }
                    }
                    Err(e) => {
                        tracing::error!("Failed to create HTTP forward proxy server: {}", e);
                    }
                }
            });
        });
    }

    #[cfg(feature = "tray")]
    {
        // Run tray on main thread (tray requires main thread)
        tracing::info!("Starting tray on main thread");
        if let Err(e) = TrayManager::new(shutdown_tx, shared_config, config_path)?.run(server_addr)
        {
            tracing::warn!("Tray failed to start: {}, running without tray", e);
        }
    }

    #[cfg(not(feature = "tray"))]
    {
        // No tray: run server directly and wait for Ctrl+C
        tracing::info!("Server running on {} (no tray support)", server_addr);

        // Wait for Ctrl+C signal
        let ctrl_c = std::thread::spawn(|| {
            tokio::runtime::Runtime::new()
                .unwrap()
                .block_on(tokio::signal::ctrl_c())
        });

        // Wait for either server to exit or Ctrl+C
        match ctrl_c.join() {
            Ok(_) => tracing::info!("Received Ctrl+C, shutting down"),
            Err(e) => tracing::error!("Signal handler failed: {:?}", e),
        }

        // Send shutdown signal to server (broadcast::Sender::send is synchronous)
        let _ = shutdown_tx.send(());
    }

    // Wait for server to finish and log any errors/panics
    match server_handle.join() {
        Ok(Err(e)) => tracing::error!("Server exited with error: {}", e),
        Err(e) => tracing::error!("Server thread panicked: {:?}", e),
        Ok(Ok(())) => tracing::info!("Server exited successfully"),
    }

    Ok(())
}

/// Build reqwest Client with proxy configuration
fn build_client(config: &Config) -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder();

    // Apply proxy configuration if configured
    if let Some(proxy_config) = &config.server.proxy {
        // HTTP proxy
        if let Some(http_proxy) = &proxy_config.http {
            let proxy = reqwest::Proxy::http(http_proxy)?;
            builder = builder.proxy(proxy);
        }

        // HTTPS proxy
        if let Some(https_proxy) = &proxy_config.https {
            let proxy = reqwest::Proxy::https(https_proxy)?;
            builder = builder.proxy(proxy);
        }

        // No proxy (bypass list) - handled via reqwest Proxy::custom or environment variables
        // For no_proxy support, users can also set NO_PROXY environment variable
    }

    Ok(builder.build()?)
}

async fn run_server_with_shared_config(
    shared_config: Arc<ArcSwap<Config>>,
    config_path: String,
    mut shutdown_rx: broadcast::Receiver<()>,
) -> Result<()> {
    tracing::debug!("Server thread started, initializing server...");

    // Get a snapshot of current config for initialization
    let config = shared_config.load();
    tracing::debug!("Config loaded, building HTTP client...");

    // Initialize HTTP client with proxy support
    let client = build_client(&config)?;
    tracing::debug!("HTTP client built successfully");

    // Initialize stats writer if statistics enabled
    tracing::debug!(
        "Initializing stats writer (enabled: {})",
        config.statistics.enabled
    );
    let stats_writer = if config.statistics.enabled {
        match StatsWriter::new(&config.statistics).await {
            Ok(writer) => {
                // The aggregation task owns the periodic flush; without it the
                // buffer is filled forever and stats.jsonl is never written.
                writer.start_aggregation_task();
                tracing::debug!("Stats writer created and aggregation task started");
                Some(writer)
            }
            Err(e) => {
                tracing::error!("Failed to initialize stats writer: {}", e);
                return Err(e.into());
            }
        }
    } else {
        None
    };
    tracing::debug!("Stats writer initialization complete");

    // Create proxy state - use the shared config from Windows main thread
    let proxy_state = Arc::new(ProxyState {
        config: shared_config,
        config_path: config_path.clone(),
        client,
        stats_writer: Arc::new(ArcSwap::from_pointee(stats_writer)),
    });

    // Build Axum router
    let mut router = Router::new()
        .route("/v1/chat/completions", post(proxy_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/v1/messages", post(messages_handler))
        .route("/v1/messages/count_tokens", post(count_tokens_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/admin/reload-config", post(reload_config_handler))
        .route("/v1/admin/config", get(get_config_handler));

    // Add authentication middleware if auth token is configured
    // Note: Axum layers execute in reverse order (last added = first executed)
    if config.server.auth_token.is_some() {
        router = router.layer(axum::middleware::from_fn_with_state(
            proxy_state.clone(),
            auth_middleware,
        ));
    }

    // Add CORS layer if enabled (added AFTER auth so it executes FIRST)
    if let Some(cors_config) = &config.server.cors
        && cors_config.enabled
    {
        let mut cors = CorsLayer::new().allow_headers(Any).allow_methods(Any);

        // Set allowed origins
        if let Some(origins) = &cors_config.origins {
            if origins.iter().any(|o| o == "*") {
                cors = cors.allow_origin(Any);
            } else {
                let origin_list: Vec<_> = origins
                    .iter()
                    .map(|s| s.parse().expect("Invalid origin URL"))
                    .collect();
                cors = cors.allow_origin(origin_list);
            }
        } else {
            cors = cors.allow_origin(Any);
        }

        router = router.layer(cors);
    }

    // Add proxy state to router
    let router = router.with_state(proxy_state);

    // Bind to configured host/port and serve with graceful shutdown
    let addr = format!("{}:{}", config.server.host, config.server.port);
    tracing::info!("Starting server on {}", addr);

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("Server listening on {}", addr);

    // Use graceful shutdown
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            // Wait for shutdown signal
            let _ = shutdown_rx.recv().await;
            tracing::info!("Received shutdown signal, initiating graceful shutdown");
        })
        .await?;

    tracing::info!("Server shutdown complete");
    Ok(())
}
