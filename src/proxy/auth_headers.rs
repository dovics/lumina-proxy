//! Provider-specific outbound authentication headers.
//!
//! Every provider used to receive `Authorization: Bearer <key>`, which only
//! works for OpenAI-style APIs. Anthropic expects `x-api-key` plus an
//! `anthropic-version` header and Gemini expects `x-goog-api-key`, so a
//! direct route to either official endpoint failed with 401 before this
//! module existed.

use crate::config::{ProviderType, RouteConfig};
use crate::proxy::request_id::REQUEST_ID_HEADER;

/// Anthropic API version header value. Anthropic requires this on every
/// request; the value is stable for the Messages API.
pub const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Return the auth headers a request to `route`'s upstream must carry.
///
/// Routes without an `api_key` (or with an empty one) get no auth header at
/// all - sending `Authorization: Bearer ` to a local Ollama is pointless noise.
pub fn auth_headers(route: &RouteConfig) -> Vec<(&'static str, String)> {
    let Some(api_key) = route
        .api_key
        .as_deref()
        .filter(|key| !key.trim().is_empty())
    else {
        return Vec::new();
    };

    match route.provider_type {
        ProviderType::Anthropic => vec![
            ("x-api-key", api_key.to_string()),
            ("anthropic-version", ANTHROPIC_VERSION.to_string()),
        ],
        ProviderType::Gemini => vec![("x-goog-api-key", api_key.to_string())],
        ProviderType::OpenAi | ProviderType::Ollama | ProviderType::OpenAiCompatible => {
            vec![("Authorization", format!("Bearer {}", api_key))]
        }
    }
}

/// Apply the provider-specific auth headers to an outgoing request.
///
/// `request_id` is forwarded as `x-request-id` when present, so the upstream
/// can correlate its own logs with the proxy's — the cross-service half of
/// request-ID propagation (ROADMAP §4.3).
pub fn apply_auth(
    mut builder: reqwest::RequestBuilder,
    route: &RouteConfig,
    request_id: Option<&str>,
) -> reqwest::RequestBuilder {
    for (name, value) in auth_headers(route) {
        builder = builder.header(name, value);
    }
    if let Some(request_id) = request_id {
        builder = builder.header(REQUEST_ID_HEADER, request_id);
    }
    builder
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(provider_type: ProviderType, api_key: Option<&str>) -> RouteConfig {
        RouteConfig {
            model_name: "m".to_string(),
            upstream_model: None,
            provider_type,
            base_url: Some("https://example.com".to_string()),
            url: None,
            api_key: api_key.map(|k| k.to_string()),
            use_native_responses: false,
            weight: 1,
            reasoning_effort_override: None,
            tool_image_fallback: crate::config::ToolImageFallback::default(),
            vision: Default::default(),
            enabled: true,
        }
    }

    #[test]
    fn anthropic_uses_x_api_key_and_version() {
        let headers = auth_headers(&route(ProviderType::Anthropic, Some("sk-ant")));
        assert_eq!(
            headers,
            vec![
                ("x-api-key", "sk-ant".to_string()),
                ("anthropic-version", ANTHROPIC_VERSION.to_string()),
            ]
        );
    }

    #[test]
    fn gemini_uses_x_goog_api_key() {
        let headers = auth_headers(&route(ProviderType::Gemini, Some("g-key")));
        assert_eq!(headers, vec![("x-goog-api-key", "g-key".to_string())]);
    }

    #[test]
    fn openai_family_uses_bearer() {
        for provider in [
            ProviderType::OpenAi,
            ProviderType::Ollama,
            ProviderType::OpenAiCompatible,
        ] {
            let headers = auth_headers(&route(provider, Some("sk-1")));
            assert_eq!(
                headers,
                vec![("Authorization", "Bearer sk-1".to_string())],
                "{:?}",
                provider
            );
        }
    }

    #[test]
    fn missing_or_blank_api_key_sends_nothing() {
        for key in [None, Some(""), Some("   ")] {
            for provider in [
                ProviderType::OpenAi,
                ProviderType::Ollama,
                ProviderType::Anthropic,
                ProviderType::Gemini,
                ProviderType::OpenAiCompatible,
            ] {
                assert!(
                    auth_headers(&route(provider, key)).is_empty(),
                    "{:?} key={:?}",
                    provider,
                    key
                );
            }
        }
    }

    #[test]
    fn request_id_is_forwarded_when_present() {
        let request = apply_auth(
            reqwest::Client::new().post("http://localhost"),
            &route(ProviderType::OpenAiCompatible, Some("k")),
            Some("req-42"),
        )
        .build()
        .unwrap();
        assert_eq!(
            request
                .headers()
                .get(REQUEST_ID_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("req-42")
        );
    }

    #[test]
    fn no_request_id_adds_no_header() {
        let request = apply_auth(
            reqwest::Client::new().post("http://localhost"),
            &route(ProviderType::OpenAiCompatible, Some("k")),
            None,
        )
        .build()
        .unwrap();
        assert!(request.headers().get(REQUEST_ID_HEADER).is_none());
    }
}
