//! Lumina-Proxy - LLM Routing Proxy
//! Main entry point

#![cfg_attr(windows, windows_subsystem = "windows")]

use anyhow::Result;
use arc_swap::ArcSwap;
use std::sync::Arc;
use tokio::sync::broadcast;

use lumina::config::Config;
use lumina::http_proxy::HttpForwardProxyServer;
use lumina::logging::init_logging;
use lumina::server::{build_router, build_state};

#[cfg(feature = "tray")]
use lumina::tray::TrayManager;

fn main() -> Result<()> {
    // Get config path from command line argument or use default
    let config_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "./config.yaml".to_string());

    // Validate at startup, not just on reload: a bad port or a route with
    // neither url nor base_url should fail here rather than on first request.
    let config = Config::load_and_validate(&config_path).map_err(anyhow::Error::msg)?;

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

/// Run the Axum server until a shutdown signal arrives.
async fn run_server_with_shared_config(
    shared_config: Arc<ArcSwap<Config>>,
    config_path: String,
    mut shutdown_rx: broadcast::Receiver<()>,
) -> Result<()> {
    let addr = {
        let config = shared_config.load();
        format!("{}:{}", config.server.host, config.server.port)
    };

    let state = build_state(shared_config, config_path).await?;
    let router = build_router(state);

    // Bind to configured host/port and serve with graceful shutdown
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
