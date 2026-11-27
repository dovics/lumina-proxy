//! Proxy state - shared application state

use crate::config::Config;
use crate::stats::StatsWriter;
use arc_swap::ArcSwap;
use std::sync::Arc;

/// Shared proxy state that is held by the Axum server
#[derive(Clone)]
pub struct ProxyState {
    /// Application configuration - atomically updatable
    pub config: Arc<ArcSwap<Config>>,
    /// Path to configuration file for reloading
    pub config_path: String,
    /// reqwest HTTP client for backend requests
    pub client: reqwest::Client,
    /// Optional statistics writer for token usage logging - atomically updatable
    pub stats_writer: Arc<ArcSwap<Option<StatsWriter>>>,
    /// Cached `/v1/models` payload, so a client polling the model list does not
    /// fan out one upstream probe per configured model on every call. Cleared
    /// on config reload, since the model list itself comes from the config.
    pub models_cache: Arc<tokio::sync::Mutex<Option<crate::proxy::models_cache::CacheEntry>>>,
}
