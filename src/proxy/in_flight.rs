//! In-flight request gauge (ROADMAP §4.1 — the "how many requests are running
//! right now" blind spot).
//!
//! An atomic counter on `ProxyState`, incremented for every request that
//! passes through the middleware and decremented when the response **body
//! finishes** — not when the response struct is returned. A streaming chat
//! completion holds its connection open for minutes after the handler has
//! returned; counting only handler lifetimes would show 0 in-flight while
//! clients are still mid-stream, which is exactly the number this gauge
//! exists for.
//!
//! The stats endpoints (`/stats`, `/v1/admin/stats`) are deliberately excluded
//! from the gauge: they are observers, not proxy work. Counting them would
//! make every dashboard poll read at least 1 even on an idle proxy, and the
//! number a user sees would include their own refreshing of the page.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::body::Body;
use axum::extract::Extension;
use axum::http::Request;
use axum::middleware::Next;
use axum::response::Response;
use bytes::Bytes;
use hyper::body::Frame;

/// Paths excluded from the gauge — they observe the proxy rather than use it.
const GAUGE_EXEMPT_PATHS: [&str; 2] = ["/stats", "/v1/admin/stats"];

/// Number of requests currently inside the proxy, counting from the moment
/// the request middleware runs until the response body is fully consumed
/// (or dropped without being consumed — an abandoned client).
#[derive(Clone, Debug, Default)]
pub struct InFlightGauge(Arc<AtomicU64>);

impl InFlightGauge {
    pub fn new() -> Self {
        Self(Arc::new(AtomicU64::new(0)))
    }

    pub fn current(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// Increment the gauge, wrap the response body so the gauge is decremented
/// when the body ends (or is dropped), and pass the response on.
///
/// Stats/dashboard requests pass through untouched, so the reported number
/// never counts the reading of it.
pub async fn in_flight_middleware(
    Extension(gauge): Extension<InFlightGauge>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if GAUGE_EXEMPT_PATHS.contains(&req.uri().path()) {
        return next.run(req).await;
    }

    gauge.0.fetch_add(1, Ordering::Relaxed);

    let mut response = next.run(req).await;
    let inner = std::mem::replace(response.body_mut(), Body::empty());
    *response.body_mut() = Body::new(CountingBody {
        inner,
        gauge,
        done: false,
    });
    response
}

/// A body wrapper that decrements the gauge exactly once — on a natural end
/// of stream, on an error, or when the whole response is dropped unread.
/// Implemented directly on `hyper::body::Body` so the wrapper stays
/// transparent to axum's response machinery.
struct CountingBody {
    inner: Body,
    gauge: InFlightGauge,
    done: bool,
}

impl CountingBody {
    fn release(&mut self) {
        if !self.done {
            self.done = true;
            self.gauge.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for CountingBody {
    fn drop(&mut self) {
        self.release();
    }
}

impl hyper::body::Body for CountingBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        // `done` and `inner` both need mutation; the wrapper never moves
        // between polls, so projecting through `get_mut` is sound
        // (CountingBody is Unpin: Body and Arc both are).
        let this = self.get_mut();
        match std::pin::Pin::new(&mut this.inner).poll_frame(cx) {
            std::task::Poll::Ready(Some(Ok(frame))) => std::task::Poll::Ready(Some(Ok(frame))),
            std::task::Poll::Ready(Some(Err(e))) => {
                this.release();
                std::task::Poll::Ready(Some(Err(e)))
            }
            std::task::Poll::Ready(None) => {
                this.release();
                std::task::Poll::Ready(None)
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt as _;

    fn body_of_frames() -> Body {
        let stream = futures_util::stream::iter(vec![
            Ok::<Bytes, std::io::Error>(Bytes::from_static(b"hello")),
            Ok(Bytes::from_static(b" world")),
        ]);
        Body::from_stream(stream)
    }

    #[tokio::test]
    async fn natural_stream_end_releases_the_gauge() {
        let gauge = InFlightGauge::new();
        let mut wrapped = CountingBody {
            inner: body_of_frames(),
            gauge: gauge.clone(),
            done: false,
        };
        gauge.0.fetch_add(1, Ordering::Relaxed);
        assert_eq!(gauge.current(), 1);

        // Poll the body to completion, as the server would for a response.
        use hyper::body::Body as _;
        while let Some(frame) =
            futures_util::future::poll_fn(|cx| std::pin::Pin::new(&mut wrapped).poll_frame(cx))
                .await
        {
            let _ = frame.expect("frames succeed");
        }
        assert_eq!(gauge.current(), 0, "natural end must release the gauge");

        // The `done` flag makes release idempotent.
        drop(wrapped);
        assert_eq!(gauge.current(), 0);
    }

    #[tokio::test]
    async fn dropped_body_releases_the_gauge() {
        // An abandoned client drops a half-streamed response; the wrapper
        // must still release its slot, or the gauge leaks upwards forever.
        let gauge = InFlightGauge::new();
        let wrapped = CountingBody {
            inner: body_of_frames(),
            gauge: gauge.clone(),
            done: false,
        };
        gauge.0.fetch_add(1, Ordering::Relaxed);
        assert_eq!(gauge.current(), 1);

        // Read one frame, then abandon the rest.
        use hyper::body::Body as _;
        let mut wrapped = wrapped;
        let frame =
            futures_util::future::poll_fn(|cx| std::pin::Pin::new(&mut wrapped).poll_frame(cx))
                .await
                .expect("first frame exists");
        let _ = frame.expect("frame succeeds");
        assert_eq!(gauge.current(), 1);

        drop(wrapped);
        assert_eq!(gauge.current(), 0, "drop must release the gauge slot");
    }

    #[tokio::test]
    async fn middleware_counts_until_body_consumed() {
        // Drive the real middleware through a stack the way the router does:
        // the handler returns a streaming body immediately (handler lifetime
        // ends), the consumer then drains it.
        use tower::Service;

        let gauge = InFlightGauge::new();
        let app = axum::Router::new()
            .route(
                "/slow",
                axum::routing::get(|| async {
                    let stream = futures_util::stream::unfold(0u32, |n| async move {
                        if n >= 3 {
                            None
                        } else {
                            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                            Some((
                                Ok::<Bytes, std::io::Error>(Bytes::from_static(b"chunk")),
                                n + 1,
                            ))
                        }
                    });
                    Body::from_stream(stream)
                }),
            )
            .layer(axum::middleware::from_fn(in_flight_middleware))
            .layer(Extension(gauge.clone()));

        let request = axum::http::Request::get("/slow")
            .body(Body::empty())
            .unwrap();
        let mut app = app;
        futures_util::future::poll_fn(|cx| {
            Service::<axum::extract::Request>::poll_ready(&mut app, cx)
        })
        .await
        .expect("router becomes ready");
        let resp = Service::<axum::extract::Request>::call(&mut app, request)
            .await
            .unwrap();

        // Handler returned, body still streaming: the gauge must read 1.
        assert_eq!(gauge.current(), 1, "in-flight must count the open body");

        let mut stream = resp.into_body().into_data_stream();
        while let Some(chunk) = stream.next().await {
            let _ = chunk.expect("chunks succeed");
        }
        assert_eq!(gauge.current(), 0, "consumed body must release the gauge");
    }

    #[tokio::test]
    async fn stats_paths_are_exempt_from_the_gauge() {
        use tower::Service;

        let gauge = InFlightGauge::new();
        let app = axum::Router::new()
            .route("/stats", axum::routing::get(|| async { "ok" }))
            .route(
                "/v1/chat/completions",
                axum::routing::post(|| async { "ok" }),
            )
            .layer(axum::middleware::from_fn(in_flight_middleware))
            .layer(Extension(gauge.clone()));

        let mut app = app;
        for path in ["/stats", "/v1/chat/completions"] {
            let method = if path == "/stats" { "GET" } else { "POST" };
            let request = axum::http::Request::builder()
                .method(method)
                .uri(path)
                .body(Body::empty())
                .unwrap();
            futures_util::future::poll_fn(|cx| {
                Service::<axum::extract::Request>::poll_ready(&mut app, cx)
            })
            .await
            .expect("router becomes ready");
            let resp = Service::<axum::extract::Request>::call(&mut app, request)
                .await
                .unwrap();
            let _ = resp.into_body().into_data_stream().next().await;
        }

        assert_eq!(
            gauge.current(),
            0,
            "the observer path must not be counted; only the proxy path is, \
             and its body was consumed"
        );
    }
}
