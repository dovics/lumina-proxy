use crate::proxy::ProxyState;
use axum::{
    body::Body,
    extract::State,
    http::{Request, StatusCode},
    middleware::Next,
    response::Response,
};
use std::sync::Arc;
use subtle::ConstantTimeEq;

/// Authentication middleware that validates Bearer tokens
/// If no auth token is configured in the config, all requests are allowed
/// OPTIONS requests (CORS preflight) are always allowed without authentication
pub async fn auth_middleware(
    State(state): State<Arc<ProxyState>>,
    req: Request<Body>,
    next: Next,
) -> Result<Response, StatusCode> {
    // Allow OPTIONS requests without authentication for CORS preflight
    if req.method() == axum::http::Method::OPTIONS {
        return Ok(next.run(req).await);
    }

    // The dashboard shell carries no data — it is a static HTML file that
    // the browser fetches before it can prompt for the token. Only the
    // data endpoint behind it (`/v1/admin/stats`) needs the token.
    // `/healthz` likewise discloses nothing but "the process is up".
    if matches!(req.uri().path(), "/stats" | "/healthz") {
        return Ok(next.run(req).await);
    }

    // If no auth token is configured, allow all requests
    let config = state.config.load();
    let Some(expected_token) = &config.server.auth_token else {
        return Ok(next.run(req).await);
    };

    // Extract the Authorization header. Anthropic SDK clients authenticate
    // with `x-api-key` instead, so accept that as an equivalent form.
    let auth_str = if let Some(value) = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if !value.starts_with("Bearer ") {
            return Err(StatusCode::UNAUTHORIZED);
        }
        value["Bearer ".len()..].to_string()
    } else if let Some(value) = req.headers().get("x-api-key").and_then(|v| v.to_str().ok()) {
        value.to_string()
    } else {
        return Err(StatusCode::UNAUTHORIZED);
    };

    // Compare the token in constant time. A byte-wise early-exit `==` leaks
    // how many leading bytes matched through response timing; on a local
    // proxy the risk is small, but the fix is one call and closes the
    // question for good.
    if bool::from(auth_str.as_bytes().ct_eq(expected_token.as_bytes())) {
        Ok(next.run(req).await)
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}
