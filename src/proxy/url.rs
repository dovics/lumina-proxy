//! Backend URL construction utilities

use crate::config::{ProviderType, RouteConfig};
use crate::types::ProxyError;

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
