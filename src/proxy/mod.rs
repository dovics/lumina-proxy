//! Core proxy implementation - handles request routing, conversion, and streaming
//!
//! This module is organized into submodules:
//! - `state`: ProxyState shared application state
//! - `url`: Backend URL construction utilities
//! - `tools`: Tool call parsing and aggregation utilities
//! - `non_streaming`: Non-streaming request handling
//! - `streaming`: Streaming request handling
//! - `responses_convert`: Responses API conversion utilities
//! - `failover`: upstream retry/failover across weighted candidates
//! - `in_flight`: in-flight request gauge (ROADMAP §4.1)
//! - `models_cache`: short-lived cache for the `/v1/models` payload
//! - `request_id`: per-request ID propagation (ROADMAP §4.3)
//! - `cors`: per-request CORS middleware, hot-reloadable (ROADMAP §4.5)
//! - `messages`: inbound Anthropic Messages API endpoints
//! - `passthrough`: OpenAI-shaped passthrough endpoints (embeddings,
//!   completions, audio transcriptions)
//! - `admin`: statistics surface — `/v1/admin/stats` JSON API and the `/stats`
//!   dashboard shell
//! - `handlers`: HTTP handlers for proxy endpoints

pub mod admin;
pub mod auth_headers;
pub mod cors;
pub mod dropped_params;
pub mod failover;
pub mod handlers;
pub mod in_flight;
pub mod messages;
pub mod models_cache;
pub mod non_streaming;
pub mod passthrough;
pub mod reasoning_override;
pub mod request_id;
pub mod responses_convert;
pub mod state;
pub mod streaming;
pub mod tool_image;
pub mod tools;
pub mod url;

// Re-export commonly used items
pub use admin::{admin_stats_handler, healthz_handler, stats_dashboard_handler};
pub use auth_headers::{apply_auth, auth_headers};
pub use cors::cors_middleware;
pub use failover::{AttemptFailure, AttemptResult, candidates, failure_response, with_failover};
pub use handlers::{
    get_config_handler, models_handler, proxy_handler, reload_config_handler, responses_handler,
};
pub use in_flight::{InFlightGauge, in_flight_middleware};
pub use messages::{count_tokens_handler, messages_handler};
pub use models_cache::{CacheEntry, DEFAULT_TTL};
pub use non_streaming::handle_non_streaming;
pub use passthrough::{audio_transcriptions_handler, completions_handler, embeddings_handler};
pub use reasoning_override::apply_reasoning_effort_override;
pub use request_id::{RequestId, request_id_middleware};
pub use state::ProxyState;
pub use streaming::handle_streaming;
pub use tools::aggregate_tool_calls;
pub use url::{build_backend_url, build_backend_url_for_endpoint};
