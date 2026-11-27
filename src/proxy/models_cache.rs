//! Short-lived cache for the `/v1/models` payload.
//!
//! Listing models requires probing each configured upstream (providers expose
//! no cheap way to enumerate), so an uncached `/v1/models` costs one network
//! round trip *per configured model*. Clients and UIs poll this endpoint far
//! more often than the model list actually changes, which turns a metadata
//! lookup into a source of upstream load.
//!
//! The cache is keyed by nothing: the payload depends only on the config, and
//! any config change clears it. The `/v1/models` body likewise carries no
//! request-specific data, so one entry is enough.

use std::time::{Duration, Instant};

use crate::types::OpenAIModelsListResponse;

/// How long a `/v1/models` payload is served from memory (default 60s).
pub const DEFAULT_TTL: Duration = Duration::from_secs(60);

/// A cached response body and the moment it stops being served.
#[derive(Debug, Clone)]
pub struct CacheEntry {
    /// The payload handed to clients verbatim.
    pub body: OpenAIModelsListResponse,
    /// When this entry was produced.
    pub created_at: Instant,
    /// Lifetime of this entry, resolved when it was created.
    pub ttl: Duration,
}

impl CacheEntry {
    /// A fresh entry with the given lifetime.
    pub fn new(body: OpenAIModelsListResponse, ttl: Duration) -> Self {
        Self {
            body,
            created_at: Instant::now(),
            ttl,
        }
    }

    /// Whether the entry is still within its lifetime.
    pub fn is_fresh(&self) -> bool {
        self.created_at.elapsed() < self.ttl
    }
}

/// Return the cached body if it is still fresh.
pub fn fresh(cache: &Option<CacheEntry>) -> Option<OpenAIModelsListResponse> {
    cache
        .as_ref()
        .filter(|entry| entry.is_fresh())
        .map(|entry| entry.body.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body() -> OpenAIModelsListResponse {
        OpenAIModelsListResponse {
            object: "list".to_string(),
            data: vec![],
        }
    }

    #[test]
    fn fresh_entry_is_served() {
        let cache = Some(CacheEntry::new(body(), Duration::from_secs(60)));
        assert!(fresh(&cache).is_some());
    }

    #[test]
    fn expired_entry_is_not_served() {
        // Zero TTL expires immediately
        let cache = Some(CacheEntry::new(body(), Duration::ZERO));
        assert!(fresh(&cache).is_none());
    }

    #[test]
    fn empty_cache_yields_nothing() {
        assert!(fresh(&None).is_none());
    }

    #[test]
    fn cache_round_trips_the_payload() {
        let mut payload = body();
        payload.data = vec![crate::types::OpenAIModel {
            id: "m".to_string(),
            object: "model".to_string(),
            created: 1,
            owned_by: "lumina".to_string(),
            root: None,
            parent: None,
            max_model_len: None,
        }];
        let cache = Some(CacheEntry::new(payload, Duration::from_secs(60)));
        let got = fresh(&cache).unwrap();
        assert_eq!(got.data.len(), 1);
        assert_eq!(got.data[0].id, "m");
    }
}
