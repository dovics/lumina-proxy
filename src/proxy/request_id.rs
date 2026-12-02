//! Request ID propagation (ROADMAP §4.3).
//!
//! One identifier per request, so the whole life of a request — inbound log,
//! routing decision, upstream attempt, statistics flush — can be tied together
//! with one `grep request_id` over the logs, and correlated with the upstream
//! side via the forwarded header.
//!
//! Where the ID comes from, in order:
//!
//! 1. The client's `x-request-id` header (any casing), after sanitisation:
//!    visible ASCII only, at most 128 bytes. It is echoed back and forwarded
//!    verbatim, so a client's own correlation survives the proxy.
//! 2. Otherwise generated: `{timestamp:08x}-{counter:04x}-{pid:04x}` in hex.
//!    The timestamp keeps IDs roughly sortable in logs, the process-wide
//!    atomic counter makes IDs within one process unique, and the pid
//!    disambiguates across restarts. This replaces the old hardcoded
//!    `req_{pid}`, which gave every request in a process the same ID.
//!
//! The middleware attaches the ID to a `request` tracing span wrapping the
//! whole handler chain, so every log line a request produces carries it, and
//! writes it back on every response — including errors from the auth
//! middleware, which never reach a handler. Upstream forwarding happens in
//! [`crate::proxy::auth_headers::apply_auth`], the single choke point every
//! upstream call already goes through.

use axum::{
    extract::{Extension, Request},
    http::{HeaderMap, HeaderValue},
    middleware::Next,
    response::Response,
};
use std::sync::atomic::{AtomicU64, Ordering};
use tracing::Instrument as _;

/// Header carrying the request ID, inbound and outbound. Matched
/// case-insensitively, as HTTP requires.
pub const REQUEST_ID_HEADER: &str = "x-request-id";

/// Maximum accepted length for a client-supplied ID. Anything longer is
/// treated as absent rather than forwarded: the ID ends up in logs and
/// upstream headers, and an unbounded value would let one request inflate
/// both.
const MAX_INBOUND_ID_LEN: usize = 128;

/// Per-process counter making generated IDs unique within the process.
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// The request ID extracted by the middleware, stored in request extensions
/// so handlers can forward it upstream and into statistics without
/// re-deriving it.
#[derive(Clone, Debug)]
pub struct RequestId(pub String);

/// The client's request ID from `headers`, if one is usable.
///
/// Rejected: absent, non-UTF-8, empty, longer than [`MAX_INBOUND_ID_LEN`], or
/// containing anything outside visible ASCII (space and control bytes would
/// corrupt log lines and are not valid header content anyway).
fn inbound_request_id(headers: &HeaderMap) -> Option<String> {
    let value = headers.get(REQUEST_ID_HEADER)?.to_str().ok()?;
    let usable = !value.is_empty()
        && value.len() <= MAX_INBOUND_ID_LEN
        && value.bytes().all(|b| (0x21..=0x7e).contains(&b));
    usable.then(|| value.to_string())
}

/// Generate a request ID: timestamp, process-wide counter, pid — all hex.
pub fn generate_request_id() -> String {
    let counter = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs:08x}-{counter:04x}-{:04x}", std::process::id())
}

/// Resolve the request ID for an inbound request: the client's when usable,
/// otherwise a fresh one.
pub fn resolve_request_id(headers: &HeaderMap) -> String {
    inbound_request_id(headers).unwrap_or_else(generate_request_id)
}

/// Attach the ID to the request's tracing span and echo it on the response.
///
/// Applied outermost (after auth and CORS in the layer stack), so:
/// - every handler and middleware log line carries `request_id`,
/// - responses that short-circuit in the auth middleware are tagged too,
/// - the header this middleware writes wins over anything an upstream sent
///   back under the same name.
pub async fn request_id_middleware(mut req: Request, next: Next) -> Response {
    let request_id = resolve_request_id(req.headers());
    // Handlers read this back (via `or_generate`) to forward the same ID
    // upstream and into statistics — a regenerated ID here would break the
    // chain.
    req.extensions_mut().insert(RequestId(request_id.clone()));
    let span = tracing::info_span!("request", request_id = %request_id);

    let mut response = next.run(req).instrument(span).await;
    if let Ok(value) = HeaderValue::from_str(&request_id) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    response
}

/// Pull the ID the middleware stored out of request extensions.
///
/// Handlers use this to forward the ID upstream and into statistics. The
/// middleware always stores it on real requests; the `None` fallback
/// generates a fresh ID so code paths that reach a handler without the
/// middleware (tests calling handlers directly) still get a consistent,
/// non-empty ID.
pub fn or_generate(extension: Option<Extension<RequestId>>) -> String {
    match extension {
        Some(Extension(RequestId(id))) => id,
        None => generate_request_id(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderMap;

    fn header_map(value: Option<&str>) -> HeaderMap {
        let mut map = HeaderMap::new();
        if let Some(value) = value
            && let Ok(v) = HeaderValue::from_str(value)
        {
            map.insert(REQUEST_ID_HEADER, v);
        }
        map
    }

    #[test]
    fn client_id_is_taken_verbatim() {
        assert_eq!(
            resolve_request_id(&header_map(Some("my-correlation-id"))),
            "my-correlation-id"
        );
    }

    #[test]
    fn header_matching_is_case_insensitive() {
        let mut map = HeaderMap::new();
        map.insert("X-REQUEST-ID", HeaderValue::from_static("Case-Id"));
        assert_eq!(resolve_request_id(&map), "Case-Id");
    }

    #[test]
    fn absent_header_generates_an_id() {
        let id = resolve_request_id(&header_map(None));
        assert!(!id.is_empty());
        assert_ne!(
            id,
            resolve_request_id(&header_map(None)),
            "two generated IDs must differ"
        );
    }

    #[test]
    fn generated_ids_are_unique_and_well_formed() {
        let first = generate_request_id();
        let second = generate_request_id();
        assert_ne!(first, second);
        for id in [first, second] {
            let parts: Vec<&str> = id.split('-').collect();
            assert_eq!(parts.len(), 3, "id {id} must be ts-counter-pid");
            assert!(
                parts
                    .iter()
                    .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_hexdigit()))
            );
        }
    }

    #[test]
    fn hostile_client_ids_are_regenerated() {
        // Control byte: a newline would corrupt a plain-text log line.
        for hostile in ["", "has space", "line\nbreak", "tab\tid"] {
            let id = resolve_request_id(&header_map(Some(hostile)));
            assert_ne!(id, hostile, "hostile id {hostile:?} must be replaced");
        }
    }

    #[test]
    fn oversized_client_id_is_regenerated() {
        let long = "a".repeat(MAX_INBOUND_ID_LEN + 1);
        let id = resolve_request_id(&header_map(Some(&long)));
        assert_ne!(id, long);
        // The boundary itself is fine.
        let at_limit = "a".repeat(MAX_INBOUND_ID_LEN);
        assert_eq!(resolve_request_id(&header_map(Some(&at_limit))), at_limit);
    }

    #[test]
    fn or_generate_falls_back_without_extension() {
        let id = or_generate(None);
        assert!(!id.is_empty());
    }
}
