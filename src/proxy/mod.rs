//! Core proxy implementation - handles request routing, conversion, and streaming
//!
//! This module is organized into submodules:
//! - `state`: ProxyState shared application state
//! - `url`: Backend URL construction utilities
//! - `tools`: Tool call parsing and aggregation utilities
//! - `non_streaming`: Non-streaming request handling
//! - `streaming`: Streaming request handling
//! - `responses_convert`: Responses API conversion utilities
//! - `messages`: inbound Anthropic Messages API endpoints
//! - `handlers`: HTTP handlers for proxy endpoints

pub mod auth_headers;
pub mod handlers;
pub mod messages;
pub mod non_streaming;
pub mod responses_convert;
pub mod state;
pub mod streaming;
pub mod tools;
pub mod url;

// Re-export commonly used items
pub use auth_headers::{apply_auth, auth_headers};
pub use handlers::{
    get_config_handler, models_handler, proxy_handler, reload_config_handler, responses_handler,
};
pub use messages::{count_tokens_handler, messages_handler};
pub use non_streaming::handle_non_streaming;
pub use state::ProxyState;
pub use streaming::handle_streaming;
pub use tools::aggregate_tool_calls;
pub use url::{build_backend_url, build_backend_url_for_endpoint};
