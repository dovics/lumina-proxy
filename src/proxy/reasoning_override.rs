//! Per-route rewriting of `reasoning_effort` values.
//!
//! Reasoning gateways disagree on the effort vocabulary: OpenAI's official
//! tiers are low/medium/high, while the DeepSeek V4.1 gateway only accepts
//! low/high/xhigh/max — a request carrying `medium` is a guaranteed 400 there.
//! The proxy maps Anthropic thinking signals to `medium` (the OpenAI dialect),
//! so the collision is routine, not exotic.
//!
//! Rather than hardcoding one dialect, a route may carry a
//! `reasoning_effort_override` map: key = the value a request carries, value =
//! what is sent upstream instead. The rewrite is applied here, once, on the
//! internal `OpenAIChatRequest` before any serialization — which covers the
//! OpenAI passthrough, the Ollama/Anthropic/Gemini conversions and the native
//! Responses passthrough alike, instead of once per provider path.

use crate::config::RouteConfig;
use crate::types::OpenAIChatRequest;

/// Rewrite `req.reasoning_effort` per `route`'s override map, in place.
///
/// A no-op unless the request carries a `reasoning_effort` that the route's
/// map lists: values not in the map pass through untouched, and a request
/// without the field is never given one (this rewrites, it does not inject).
/// Emitting one debug line per rewrite keeps the effective upstream value
/// visible in request logs without adding anything at other levels.
pub fn apply_reasoning_effort_override(req: &mut OpenAIChatRequest, route: &RouteConfig) {
    let Some(effort) = req.reasoning_effort.as_deref() else {
        return;
    };
    let Some(overridden) = route.override_reasoning_effort(effort) else {
        return;
    };
    tracing::debug!(
        route = %route.model_name,
        upstream = %route.upstream_label(),
        original = %effort,
        overridden = %overridden,
        "reasoning_effort overridden per route config"
    );
    req.reasoning_effort = Some(overridden.to_string());
}

/// Same rewrite for raw JSON bodies: passthrough paths forward bytes they
/// never parsed into the internal shape, so the map is applied to the parsed
/// body instead. Unchanged input returns it untouched, so the original
/// byte-for-byte forwarding contract of passthrough holds whenever the route
/// has no map or the body carries no `reasoning_effort`.
pub fn apply_to_raw_json(body: &str, route: &RouteConfig) -> String {
    if route.reasoning_effort_override.is_none() {
        return body.to_string();
    }
    let Ok(mut json) = serde_json::from_str::<serde_json::Value>(body) else {
        return body.to_string();
    };
    let Some(effort) = json
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
    else {
        return body.to_string();
    };
    let Some(overridden) = route.override_reasoning_effort(&effort) else {
        return body.to_string();
    };
    tracing::debug!(
        route = %route.model_name,
        upstream = %route.upstream_label(),
        original = %effort,
        overridden = %overridden,
        "reasoning_effort overridden per route config"
    );
    json["reasoning_effort"] = serde_json::Value::String(overridden.to_string());
    serde_json::to_string(&json).unwrap_or_else(|_| body.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn route(map: Option<&[(&str, &str)]>) -> RouteConfig {
        RouteConfig {
            model_name: "m".to_string(),
            upstream_model: None,
            provider_type: crate::config::ProviderType::OpenAiCompatible,
            base_url: Some("https://upstream.example.com".to_string()),
            url: None,
            api_key: None,
            use_native_responses: false,
            weight: 1,
            reasoning_effort_override: map.map(|pairs| {
                pairs
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect::<HashMap<_, _>>()
            }),
            tool_image_fallback: crate::config::ToolImageFallback::default(),
            vision: Default::default(),
            enabled: true,
        }
    }

    fn req_with_effort(effort: Option<&str>) -> OpenAIChatRequest {
        OpenAIChatRequest {
            reasoning_effort: effort.map(|e| e.to_string()),
            ..Default::default()
        }
    }

    #[test]
    fn listed_values_are_replaced() {
        let route = route(Some(&[("medium", "high")]));
        let mut req = req_with_effort(Some("medium"));
        apply_reasoning_effort_override(&mut req, &route);
        assert_eq!(req.reasoning_effort.as_deref(), Some("high"));
    }

    #[test]
    fn unlisted_values_pass_through() {
        let route = route(Some(&[("medium", "high")]));
        let mut req = req_with_effort(Some("low"));
        apply_reasoning_effort_override(&mut req, &route);
        assert_eq!(req.reasoning_effort.as_deref(), Some("low"));
    }

    #[test]
    fn requests_without_effort_are_never_injected() {
        let route = route(Some(&[("medium", "high")]));
        let mut req = req_with_effort(None);
        apply_reasoning_effort_override(&mut req, &route);
        assert!(req.reasoning_effort.is_none());
    }

    #[test]
    fn without_a_map_nothing_changes() {
        let route = route(None);
        let mut req = req_with_effort(Some("medium"));
        apply_reasoning_effort_override(&mut req, &route);
        assert_eq!(req.reasoning_effort.as_deref(), Some("medium"));
    }

    #[test]
    fn raw_json_bodies_are_rewritten() {
        let route = route(Some(&[("medium", "high")]));
        let out = apply_to_raw_json(r#"{"model":"m","reasoning_effort":"medium"}"#, &route);
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["reasoning_effort"], "high");
    }

    #[test]
    fn raw_json_bodies_without_a_map_stay_verbatim() {
        let route = route(None);
        let body = r#"{"model":"m","reasoning_effort":"medium"}"#;
        assert_eq!(apply_to_raw_json(body, &route), body);
    }

    #[test]
    fn raw_json_bodies_without_effort_stay_verbatim() {
        let route = route(Some(&[("medium", "high")]));
        let body = r#"{"model":"m","temperature":0.7}"#;
        let out = apply_to_raw_json(body, &route);
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert!(parsed.get("reasoning_effort").is_none());
    }
}
