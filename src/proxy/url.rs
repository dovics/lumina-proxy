//! Backend URL construction utilities

use crate::config::{ProviderType, RouteConfig};
use crate::types::ProxyError;

// =============================================================================
// Passthrough endpoints (ROADMAP §3.6)
// =============================================================================

/// The OpenAI-shaped passthrough endpoints: `/v1/embeddings`,
/// `/v1/completions` (legacy SDKs) and `/v1/audio/transcriptions`.
///
/// They are forwarded per route without format conversion — the request body
/// the client sent is what the upstream receives, so only providers that speak
/// the OpenAI wire format can serve them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassthroughEndpoint {
    Embeddings,
    Completions,
    AudioTranscriptions,
}

impl PassthroughEndpoint {
    /// Path appended to a route's `base_url` for this endpoint.
    pub fn path(self) -> &'static str {
        match self {
            PassthroughEndpoint::Embeddings => "/v1/embeddings",
            PassthroughEndpoint::Completions => "/v1/completions",
            PassthroughEndpoint::AudioTranscriptions => "/v1/audio/transcriptions",
        }
    }

    /// Human-readable name for error messages and logs.
    pub fn label(self) -> &'static str {
        self.path()
    }

    /// Whether `provider` speaks the OpenAI wire format this endpoint
    /// forwards. Passthrough does not convert formats, so anthropic/gemini/
    /// ollama routes have no passthrough form — the caller must answer 422
    /// naming the limit instead of sending the upstream a body it will
    /// reject.
    pub fn supports(self, provider: ProviderType) -> bool {
        matches!(
            provider,
            ProviderType::OpenAi | ProviderType::OpenAiCompatible
        )
    }

    /// Derive the upstream URL for this endpoint from the route's `base_url`.
    ///
    /// A route that only configures a chat `url` cannot serve passthrough
    /// endpoints — a chat endpoint URL says nothing about where embeddings or
    /// audio live on that host, so `None` (reported as a clear 422) instead of
    /// guessing.
    pub fn upstream_url(self, route: &RouteConfig) -> Option<String> {
        let base_url = route.base_url.as_ref().filter(|b| !b.trim().is_empty())?;
        Some(format!("{}{}", base_url.trim_end_matches('/'), self.path()))
    }
}

// =============================================================================
// Backend URL Construction
// =============================================================================

/// Build the appropriate backend URL based on provider type and route config.
///
/// `stream` decides between the streaming and non-streaming endpoint for
/// providers that expose two (Gemini). Providers with a single endpoint ignore
/// it.
pub fn build_backend_url(
    route: &RouteConfig,
    model: &str,
    stream: bool,
) -> Result<String, ProxyError> {
    build_backend_url_for_endpoint(route, model, false, stream)
}

/// Build backend URL with option to use the Responses API endpoint
pub fn build_backend_url_for_endpoint(
    route: &RouteConfig,
    model: &str,
    use_responses_api: bool,
    stream: bool,
) -> Result<String, ProxyError> {
    match route.provider_type {
        ProviderType::Ollama => {
            let base_url = route.base_url.as_ref().ok_or_else(|| {
                ProxyError::ConfigError(format!(
                    "Ollama route for model '{}' missing base_url",
                    model
                ))
            })?;
            Ok(format!("{}/api/chat", base_url.trim_end_matches('/')))
        }

        ProviderType::Anthropic => {
            let base_url = route.base_url.as_ref().ok_or_else(|| {
                ProxyError::ConfigError(format!(
                    "Anthropic route for model '{}' missing base_url",
                    model
                ))
            })?;
            Ok(format!("{}/v1/messages", base_url.trim_end_matches('/')))
        }

        ProviderType::Gemini => {
            let base_url = route.base_url.as_ref().ok_or_else(|| {
                ProxyError::ConfigError(format!(
                    "Gemini route for model '{}' missing base_url",
                    model
                ))
            })?;
            // `streamGenerateContent?alt=sse` streams; `generateContent` returns
            // one JSON body. The non-streaming path parses the body as JSON, so
            // pointing it at the SSE endpoint failed on every request.
            let method = if stream {
                "streamGenerateContent?alt=sse"
            } else {
                "generateContent"
            };
            Ok(format!(
                "{}/v1beta/models/{}:{}",
                base_url.trim_end_matches('/'),
                route.upstream_model(),
                method
            ))
        }

        ProviderType::OpenAi => {
            if let Some(url) = &route.url {
                Ok(url.clone())
            } else if let Some(base_url) = &route.base_url {
                let endpoint = if use_responses_api {
                    "/v1/responses"
                } else {
                    "/v1/chat/completions"
                };
                Ok(format!("{}{}", base_url.trim_end_matches('/'), endpoint))
            } else {
                Err(ProxyError::ConfigError(format!(
                    "OpenAI route for model '{}' missing either url or base_url",
                    model
                )))
            }
        }

        ProviderType::OpenAiCompatible => {
            if use_responses_api {
                if let Some(base_url) = &route.base_url {
                    Ok(format!("{}/v1/responses", base_url.trim_end_matches('/')))
                } else if let Some(url) = &route.url {
                    Ok(url.clone())
                } else {
                    Err(ProxyError::ConfigError(format!(
                        "OpenAI-compatible route for model '{}' missing base_url or url",
                        model
                    )))
                }
            } else {
                if let Some(url) = &route.url {
                    Ok(url.clone())
                } else if let Some(base_url) = &route.base_url {
                    Ok(format!(
                        "{}/v1/chat/completions",
                        base_url.trim_end_matches('/')
                    ))
                } else {
                    Err(ProxyError::ConfigError(format!(
                        "OpenAI-compatible route for model '{}' missing url or base_url",
                        model
                    )))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(provider_type: ProviderType, base_url: &str) -> RouteConfig {
        RouteConfig {
            model_name: "alias".to_string(),
            upstream_model: Some("real-model".to_string()),
            provider_type,
            base_url: Some(base_url.to_string()),
            url: None,
            api_key: Some("k".to_string()),
            use_native_responses: false,
            weight: 1,
            reasoning_effort_override: None,
            tool_image_fallback: crate::config::ToolImageFallback::default(),
            vision: Default::default(),
            enabled: true,
        }
    }

    #[test]
    fn gemini_streaming_uses_stream_generate_content() {
        let url = build_backend_url(&route(ProviderType::Gemini, "https://g.example"), "m", true)
            .unwrap();
        assert_eq!(
            url,
            "https://g.example/v1beta/models/real-model:streamGenerateContent?alt=sse"
        );
    }

    #[test]
    fn gemini_non_streaming_uses_generate_content() {
        let url = build_backend_url(
            &route(ProviderType::Gemini, "https://g.example"),
            "m",
            false,
        )
        .unwrap();
        assert_eq!(
            url,
            "https://g.example/v1beta/models/real-model:generateContent"
        );
    }

    #[test]
    fn trailing_slash_is_trimmed_for_gemini() {
        let url = build_backend_url(
            &route(ProviderType::Gemini, "https://g.example/"),
            "m",
            false,
        )
        .unwrap();
        assert_eq!(
            url,
            "https://g.example/v1beta/models/real-model:generateContent"
        );
    }

    #[test]
    fn passthrough_urls_append_the_endpoint_path() {
        let mut route = route(ProviderType::OpenAiCompatible, "https://api.example.com/");
        assert_eq!(
            PassthroughEndpoint::Embeddings.upstream_url(&route),
            Some("https://api.example.com/v1/embeddings".to_string())
        );
        assert_eq!(
            PassthroughEndpoint::Completions.upstream_url(&route),
            Some("https://api.example.com/v1/completions".to_string())
        );
        assert_eq!(
            PassthroughEndpoint::AudioTranscriptions.upstream_url(&route),
            Some("https://api.example.com/v1/audio/transcriptions".to_string())
        );

        // A chat-only `url` carries no information about other endpoints.
        route.base_url = None;
        route.url = Some("https://api.example.com/chat/completions".to_string());
        assert_eq!(PassthroughEndpoint::Embeddings.upstream_url(&route), None);
    }

    #[test]
    fn passthrough_supports_only_openai_shaped_providers() {
        for provider in [ProviderType::OpenAi, ProviderType::OpenAiCompatible] {
            assert!(PassthroughEndpoint::Embeddings.supports(provider));
        }
        for provider in [
            ProviderType::Anthropic,
            ProviderType::Gemini,
            ProviderType::Ollama,
        ] {
            assert!(!PassthroughEndpoint::Embeddings.supports(provider));
        }
    }

    #[test]
    fn anthropic_and_ollama_paths_ignore_stream_flag() {
        for stream in [true, false] {
            assert_eq!(
                build_backend_url(
                    &route(ProviderType::Anthropic, "https://a.example"),
                    "m",
                    stream
                )
                .unwrap(),
                "https://a.example/v1/messages"
            );
            assert_eq!(
                build_backend_url(
                    &route(ProviderType::Ollama, "http://localhost:11434"),
                    "m",
                    stream
                )
                .unwrap(),
                "http://localhost:11434/api/chat"
            );
        }
    }
}
