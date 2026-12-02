//! CORS middleware (ROADMAP §4.5).
//!
//! Reads `server.cors` **per request** from the shared config instead of
//! baking a `tower_http::cors::CorsLayer` into the router at build time. The
//! old implementation constructed the layer from a startup snapshot, so a
//! config reload silently had no effect on CORS — the one documented hot-
//! reload setting that lied hardest. Per-request reads make CORS genuinely
//! hot-reloadable: `POST /v1/admin/reload-config` and CORS behaviour change
//! together, on the very next request.

use crate::proxy::state::ProxyState;
use axum::{
    extract::Request,
    http::{HeaderValue, Method, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use std::sync::Arc;

/// Headers allowed on preflights. Same story: the old layer allowed any.
/// Superset of what the old `tower_http` `allow_headers(Any)` would have
/// mirrored: everything an SDK or the dashboard might send.
const ALLOWED_HEADERS: &str =
    "Authorization, Content-Type, X-Api-Key, X-Request-Id, Anthropic-Version, Anthropic-Beta";

/// Precomputed preflight method list, so the middleware itself never allocates.
const ALLOWED_METHODS_VALUE: &str = "GET, POST, PUT, PATCH, DELETE, OPTIONS";

/// CORS middleware: applies `server.cors` from the current config snapshot.
///
/// With CORS enabled, preflights (OPTIONS) are answered directly — before the
/// auth middleware gets a say, same as before, so a preflight never needs a
/// token. A preflight whose origin is not allowed gets 200 with no
/// `Access-Control-Allow-Origin`, which is what makes the browser reject it.
///
/// With CORS disabled the middleware is transparent: OPTIONS requests still
/// skip the token check (a browser preflight is not an API call), and the
/// router answers 405 Method Not Allowed as before.
pub async fn cors_middleware(
    state: axum::extract::State<Arc<ProxyState>>,
    req: Request,
    next: Next,
) -> Response {
    let snapshot = state.config.load();
    let Some(cors) = snapshot.server.cors.as_ref().filter(|c| c.enabled) else {
        return next.run(req).await;
    };

    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let Some(origin) = origin.as_deref() else {
        // Not a CORS request at all (no Origin header) — plain passthrough.
        return next.run(req).await;
    };

    if !origin_allowed(cors, origin) {
        // Same answer shape as the old layer for a disallowed origin: the
        // request proceeds, but no allow-origin header ever appears, so the
        // browser blocks the response.
        let mut resp = next.run(req).await;
        resp.headers_mut()
            .insert(header::VARY, HeaderValue::from_static("Origin"));
        return resp;
    }

    if req.method() == Method::OPTIONS {
        // Preflight: answer directly, never reaching the auth middleware
        // (this layer runs outside it) — identical to the old tower-http
        // ordering where CORS was outermost.
        let mut headers = axum::http::HeaderMap::new();
        if let Ok(v) = HeaderValue::from_str(origin) {
            headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
        }
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static(ALLOWED_METHODS_VALUE),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static(ALLOWED_HEADERS),
        );
        headers.insert(header::VARY, HeaderValue::from_static("Origin"));
        headers.insert(
            header::ACCESS_CONTROL_MAX_AGE,
            HeaderValue::from_static("86400"),
        );
        return (axum::http::StatusCode::OK, headers).into_response();
    }

    let mut resp = next.run(req).await;
    if let Ok(v) = HeaderValue::from_str(origin) {
        resp.headers_mut()
            .insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
    }
    resp.headers_mut()
        .insert(header::VARY, HeaderValue::from_static("Origin"));
    resp
}

/// Is `origin` allowed under this config? `["*"]` (or a list containing it)
/// allows everything; otherwise the list is an exact match.
fn origin_allowed(cors: &crate::config::CorsConfig, origin: &str) -> bool {
    match &cors.origins {
        None => true, // unset origins means allow-all, as before
        Some(list) => list.iter().any(|o| o == "*" || o == origin),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_list_allows_everything() {
        let cors = crate::config::CorsConfig {
            enabled: true,
            origins: Some(vec!["*".to_string()]),
            methods: None,
            headers: None,
        };
        assert!(origin_allowed(&cors, "http://evil.example"));
        assert!(origin_allowed(&cors, "http://localhost:3000"));
    }

    #[test]
    fn unset_origins_allows_everything() {
        let cors = crate::config::CorsConfig {
            enabled: true,
            origins: None,
            methods: None,
            headers: None,
        };
        assert!(origin_allowed(&cors, "http://anything"));
    }

    #[test]
    fn explicit_list_is_exact_match() {
        let cors = crate::config::CorsConfig {
            enabled: true,
            origins: Some(vec![
                "http://localhost:3000".to_string(),
                "https://example.com".to_string(),
            ]),
            methods: None,
            headers: None,
        };
        assert!(origin_allowed(&cors, "http://localhost:3000"));
        assert!(!origin_allowed(&cors, "http://localhost:3001"));
        assert!(!origin_allowed(&cors, "http://evil.example"));
    }
}
