//! Statistics surface (ROADMAP §4.1, redesigned with 王汝珅 2026-12: stats as a
//! zero-dependency web dashboard instead of curl+jq).
//!
//! Two endpoints:
//!
//! - `GET /v1/admin/stats` — the JSON aggregation API behind the existing
//!   `/v1/admin/*` auth surface. Data source for the dashboard and for any
//!   script; nothing here invents its own accounting, everything comes from
//!   the same `StatsWriter` the stats.jsonl flush uses.
//! - `GET /stats` — a self-contained static HTML shell (vanilla JS, inline
//!   CSS/SVG, no CDN, no build step, `include_str!`d into the binary). The
//!   page holds no data and no secrets: it fetches `/v1/admin/stats` same-origin
//!   with a token the user pastes once (kept in `localStorage`), so auth stays
//!   on the data endpoint.

use super::state::ProxyState;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use std::sync::Arc;

/// The embedded dashboard. One file, no external references — the proxy must
/// work fully offline.
static DASHBOARD_HTML: &str = include_str!("../../assets/stats_dashboard.html");

/// Response of `GET /v1/admin/stats`: since-restart aggregates per
/// `model + provider + upstream`, plus the process-wide blind spots the
/// per-key rows cannot carry (in-flight connections, buffer occupancy).
#[derive(serde::Serialize)]
struct AdminStatsResponse<'a> {
    /// Snapshot taken at (roughly) the request moment; rows are
    /// since-process-start aggregates.
    generated_at: String,
    /// Requests currently inside the proxy, from the in-flight gauge.
    in_flight: u64,
    /// Statistics disabled in config: everything below is empty and this flag
    /// says why, instead of the page showing a plausible-looking zero.
    statistics_enabled: bool,
    rows: &'a [crate::stats::AggregatedStats],
    /// Occupancy of the aggregation buffer (diagnostics for the sampling
    /// behaviour documented in stats.rs).
    buffer: crate::stats::BufferStats,
}

/// Handler for `GET /v1/admin/stats` — JSON aggregation API.
///
/// Sits behind the same auth middleware as every other `/v1/admin/*` route:
/// no token configured means it is open (local proxy), a token means a
/// `Bearer`/`x-api-key` token is required, exactly like `/v1/admin/config`.
pub async fn admin_stats_handler(State(state): State<Arc<ProxyState>>) -> Response {
    let snapshot = state.stats_writer.load();
    let Some(writer) = snapshot.as_ref() else {
        // Statistics disabled: answer honestly rather than with zeros.
        let body = json!({
            "generated_at": chrono::Utc::now().to_rfc3339(),
            "in_flight": state.in_flight.current(),
            "statistics_enabled": false,
            "rows": [],
            "buffer": crate::stats::BufferStats::default(),
        });
        return (StatusCode::OK, Json(body)).into_response();
    };

    let rows = writer.snapshot().await;
    let buffer = writer.buffer_stats().await;
    let response = AdminStatsResponse {
        generated_at: chrono::Utc::now().to_rfc3339(),
        in_flight: state.in_flight.current(),
        statistics_enabled: true,
        rows: &rows,
        buffer,
    };
    (StatusCode::OK, Json(response)).into_response()
}

/// Handler for `GET /stats` — the dashboard shell.
///
/// A static, data-free HTML file. No auth on the shell itself: it carries no
/// information, and asking for a token there would only move the prompt into
/// the page; every data request still passes the real auth middleware on
/// `/v1/admin/stats`.
pub async fn stats_dashboard_handler() -> Response {
    (
        [(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")],
        [("Cache-Control", "no-store")],
        DASHBOARD_HTML,
    )
        .into_response()
}

/// `GET /healthz` — process liveness (ROADMAP §4.1). Auth-exempt like the
/// dashboard shell: it discloses nothing but "the process is up", which is
/// the one answer a monitor needs before it can authenticate.
pub async fn healthz_handler() -> Response {
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
        })),
    )
        .into_response()
}
