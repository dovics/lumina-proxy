//! Per-attempt shaping of tool-result images.
//!
//! A `tool_result` (Anthropic inbound) or a `tool` message (OpenAI inbound)
//! can carry images the target provider has no place for: OpenAI tool
//! messages carry plain string content, Gemini `functionResponse` parts are
//! single-part text. The route-level `tool_image_fallback` policy decides
//! between refusing the request (422) and degrading it — but *which* policy
//! applies is a property of the upstream actually being attempted, and a
//! model's failover candidates can disagree.
//!
//! So the split of responsibilities is:
//!
//! 1. The inbound conversion (`convert_anthropic_messages_to_chat`) applies
//!    the *first* candidate's policy once: `reject` fails the request before
//!    anything is forwarded; `placeholder` inlines the placeholder text;
//!    `prefer_promote` lifts images into a user message right after the tool
//!    message (the OpenAI-ecosystem convention), which keeps them intact.
//! 2. This module re-tightens the request per attempt, right before
//!    serialization: a lift the inbound direction produced is folded back
//!    into placeholder text unless this route's provider can actually express
//!    it, and image parts an OpenAI client put inside a tool message are
//!    demoted for providers that cannot carry them.
//!
//! Degradation is always *visible*: the placeholder text names what was
//! omitted and why, the demotion is logged with route and count, and the
//! handler attaches a `X-Lumina-Dropped-Params` entry.

use crate::config::{ProviderType, RouteConfig, ToolImageFallback};
use crate::convert::{TOOL_IMAGE_PLACEHOLDER, openai_image_from_part};
use crate::types::{MessageContent, OpenAIChatRequest, OpenAIMessage, ProxyError};

/// Prefix marking the user message an inbound conversion created to carry
/// images lifted out of a `tool_result` (see [`tool_image_lift_marker`]).
pub const LIFT_MARKER_PREFIX: &str = "[image returned by tool_result ";

/// The marker text identifying which tool_result an image was lifted from.
pub fn tool_image_lift_marker(tool_use_id: &str) -> String {
    format!("{LIFT_MARKER_PREFIX}{tool_use_id}]")
}

/// Whether a promoted tool image has a wire home on this route: the route's
/// `vision` declaration wins; otherwise the provider's static shape decides
/// (passthrough forwards the lifted user message verbatim; Anthropic re-folds
/// it into the `tool_result`'s user message as image blocks; Gemini and
/// Ollama have no valid home for a promoted image, so promotion degrades to
/// the placeholder there).
pub(crate) fn route_promotes(route: &RouteConfig) -> bool {
    if let Some(v) = route.vision.declared() {
        return v;
    }
    provider_promotes(route.provider_type)
}

/// Whether `provider` can receive an image that was promoted out of a tool
/// result, judged purely from the wire shape.
fn provider_promotes(provider: ProviderType) -> bool {
    matches!(
        provider,
        ProviderType::OpenAi | ProviderType::OpenAiCompatible | ProviderType::Anthropic
    )
}

/// The `X-Lumina-Dropped-Params` entry describing what this route does with
/// a tool-result image: `None` for `reject` (it refuses instead of
/// degrading), otherwise the arrow label for the actual treatment.
pub(crate) fn dropped_params_entry(route: &RouteConfig) -> Option<String> {
    match route.tool_image_fallback {
        ToolImageFallback::Reject => None,
        ToolImageFallback::Placeholder => Some("tool_result.image->placeholder".to_string()),
        ToolImageFallback::PreferPromote => {
            if route_promotes(route) {
                Some("tool_result.image->user".to_string())
            } else {
                Some("tool_result.image->placeholder".to_string())
            }
        }
    }
}

/// Reshape `req` for one upstream attempt, per `route`'s
/// `tool_image_fallback`. Returns the number of images that were degraded to
/// placeholder text (zero when the request forwards unchanged, or the route
/// is `reject` — conversions enforce that refusal themselves).
pub fn apply_tool_image_fallback(
    req: &mut OpenAIChatRequest,
    route: &RouteConfig,
) -> Result<usize, ProxyError> {
    if route.tool_image_fallback == ToolImageFallback::Reject {
        // Nothing to demote: a tool message that still carries an image makes
        // the provider conversion fail with `UnsupportedContent`, which the
        // failover layer treats as a per-provider rejection and retries
        // elsewhere.
        return Ok(0);
    }

    // A `placeholder` route never promotes; a `prefer_promote` route only
    // keeps lifts when the route can receive images (declared `vision`, or
    // the provider's static wire shape).
    let keep_promoted =
        route.tool_image_fallback == ToolImageFallback::PreferPromote && route_promotes(route);

    let mut demoted = 0usize;

    if !keep_promoted {
        demoted += fold_lift_markers(req);
    }

    for msg in &mut req.messages {
        if msg.role != "tool" {
            continue;
        }
        let Some(content) = &msg.content else {
            continue;
        };
        let image_count = match content {
            MessageContent::Array(parts) => {
                let mut n = 0;
                for part in parts {
                    if part.get("type").and_then(|t| t.as_str()) == Some("image_url") {
                        // Validate the part parses; a malformed image part is
                        // the caller's problem and must stay an error.
                        openai_image_from_part(part)?;
                        n += 1;
                    }
                }
                n
            }
            MessageContent::String(_) => 0,
        };
        if image_count == 0 {
            continue;
        }

        let degrade = match route.tool_image_fallback {
            ToolImageFallback::Placeholder => true,
            ToolImageFallback::PreferPromote => !keep_promoted,
            ToolImageFallback::Reject => unreachable!("returned above"),
        };
        if degrade {
            demote_tool_message_images(msg, image_count);
            demoted += image_count;
        }
        // `PreferPromote` on a provider that can express tool images: the
        // parts stay; the provider conversion decides their wire shape
        // (Anthropic promotes them to image blocks, passthrough forwards
        // them verbatim).
    }

    if demoted > 0 {
        tracing::info!(
            route = %route.model_name,
            upstream = %route.upstream_label(),
            degraded_images = demoted,
            "tool-result image(s) degraded to placeholder text for this upstream"
        );
    }
    Ok(demoted)
}

/// Fold user messages that only carry promoted tool images back into the
/// preceding tool message as placeholder text, and drop them. Returns the
/// number of folded messages.
///
/// Used when the upstream being attempted cannot receive promoted images: the
/// lift was the inbound conversion's optimism, and this provider needs the
/// degradation inlined where the tool result lives.
fn fold_lift_markers(req: &mut OpenAIChatRequest) -> usize {
    let mut folded = 0usize;
    let mut kept: Vec<OpenAIMessage> = Vec::with_capacity(req.messages.len());
    for mut msg in req.messages.drain(..) {
        let is_lift = msg.role == "user"
            && msg
                .content
                .as_ref()
                .is_some_and(|c| c.as_string().contains(LIFT_MARKER_PREFIX));
        if is_lift {
            // Find the tool message this lift belongs to: the nearest one
            // behind it in the kept list.
            let prev_tool = kept.iter_mut().rev().find(|m| m.role == "tool");
            match prev_tool {
                Some(prev) => {
                    let text = prev
                        .content
                        .as_ref()
                        .map(|c| c.as_string())
                        .unwrap_or_default();
                    let mut merged =
                        String::with_capacity(text.len() + TOOL_IMAGE_PLACEHOLDER.len() + 1);
                    if !text.is_empty() {
                        merged.push_str(&text);
                        merged.push('\n');
                    }
                    merged.push_str(TOOL_IMAGE_PLACEHOLDER);
                    prev.content = Some(MessageContent::String(merged));
                }
                None => {
                    // No preceding tool message (defensive): keep the message
                    // but strip it down to the placeholder text.
                    msg.content = Some(MessageContent::String(TOOL_IMAGE_PLACEHOLDER.to_string()));
                    kept.push(msg);
                }
            }
            folded += 1;
            continue;
        }
        kept.push(msg);
    }
    req.messages = kept;
    folded
}

/// Replace the image parts of one tool message with a placeholder text part,
/// keeping the array shape (other parts survive untouched).
fn demote_tool_message_images(msg: &mut OpenAIMessage, count: usize) {
    let Some(MessageContent::Array(parts)) = &mut msg.content else {
        return;
    };
    let mut replaced = 0;
    for part in parts.iter_mut() {
        if replaced == count {
            break;
        }
        if part.get("type").and_then(|t| t.as_str()) == Some("image_url") {
            *part = serde_json::json!({ "type": "text", "text": TOOL_IMAGE_PLACEHOLDER });
            replaced += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(provider_type: ProviderType, fallback: ToolImageFallback) -> RouteConfig {
        RouteConfig {
            model_name: "m".to_string(),
            upstream_model: None,
            provider_type,
            base_url: Some("https://example.com".to_string()),
            url: None,
            api_key: None,
            use_native_responses: false,
            weight: 1,
            reasoning_effort_override: None,
            tool_image_fallback: fallback,
            vision: Default::default(),
            enabled: true,
        }
    }

    /// tool message followed by the user message an inbound conversion
    /// produced for a promoted tool_result image.
    fn request_with_lift_marker() -> OpenAIChatRequest {
        OpenAIChatRequest {
            model: "m".into(),
            messages: vec![
                OpenAIMessage {
                    role: "tool".into(),
                    content: Some(MessageContent::String("screenshot done".into())),
                    tool_call_id: Some("toolu_1".into()),
                    ..Default::default()
                },
                OpenAIMessage {
                    role: "user".into(),
                    content: Some(MessageContent::Array(vec![
                        serde_json::json!({
                            "type": "image_url",
                            "image_url": { "url": "data:image/png;base64,QUJD" }
                        }),
                        serde_json::json!({ "type": "text", "text": tool_image_lift_marker("toolu_1") }),
                    ])),
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn lift_marker_survives_for_image_capable_promote_route() {
        let mut req = request_with_lift_marker();
        let n = apply_tool_image_fallback(
            &mut req,
            &route(
                ProviderType::OpenAiCompatible,
                ToolImageFallback::PreferPromote,
            ),
        )
        .unwrap();
        assert_eq!(n, 0, "nothing may be degraded");
        assert_eq!(req.messages.len(), 2, "the lift message must survive");
        assert!(matches!(
            req.messages[1].content,
            Some(MessageContent::Array(_))
        ));
    }

    #[test]
    fn lift_marker_survives_for_anthropic_promote_route() {
        let mut req = request_with_lift_marker();
        let n = apply_tool_image_fallback(
            &mut req,
            &route(ProviderType::Anthropic, ToolImageFallback::PreferPromote),
        )
        .unwrap();
        assert_eq!(n, 0);
        assert_eq!(req.messages.len(), 2);
    }

    #[test]
    fn lift_marker_folds_into_tool_placeholder_for_text_only_promote_route() {
        // Anthropic can carry images generally, but the promote policy on an
        // ollama route has no home for them: fold the lift back down.
        let mut req = request_with_lift_marker();
        let n = apply_tool_image_fallback(
            &mut req,
            &route(ProviderType::Ollama, ToolImageFallback::PreferPromote),
        )
        .unwrap();
        assert_eq!(n, 1);
        assert_eq!(req.messages.len(), 1, "lift message must be folded away");
        let tool = &req.messages[0];
        let text = tool
            .content
            .as_ref()
            .map(|c| c.as_string())
            .unwrap_or_default();
        assert!(
            text.starts_with("screenshot done\n[image omitted"),
            "folded text was: {text}"
        );
    }

    #[test]
    fn placeholder_route_folds_lift_markers_too() {
        let mut req = request_with_lift_marker();
        let n = apply_tool_image_fallback(
            &mut req,
            &route(
                ProviderType::OpenAiCompatible,
                ToolImageFallback::Placeholder,
            ),
        )
        .unwrap();
        assert_eq!(n, 1);
        assert_eq!(req.messages.len(), 1);
        let text = req.messages[0]
            .content
            .as_ref()
            .map(|c| c.as_string())
            .unwrap_or_default();
        assert!(text.contains("[image omitted"), "folded text was: {text}");
    }

    #[test]
    fn inline_tool_message_images_demote_to_placeholder_parts() {
        let mut req = OpenAIChatRequest {
            model: "m".into(),
            messages: vec![OpenAIMessage {
                role: "tool".into(),
                content: Some(MessageContent::Array(vec![
                    serde_json::json!({ "type": "text", "text": "result:" }),
                    serde_json::json!({
                        "type": "image_url",
                        "image_url": { "url": "data:image/png;base64,QUJD" }
                    }),
                ])),
                tool_call_id: Some("call_1".into()),
                ..Default::default()
            }],
            ..Default::default()
        };
        apply_tool_image_fallback(
            &mut req,
            &route(ProviderType::Anthropic, ToolImageFallback::Placeholder),
        )
        .unwrap();
        let parts = match req.messages[0].content.as_ref().unwrap() {
            MessageContent::Array(parts) => parts,
            other => panic!("expected array, got {other:?}"),
        };
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "result:");
        assert_eq!(parts[1]["type"], "text");
        assert!(
            parts[1]["text"]
                .as_str()
                .unwrap_or_default()
                .contains("image omitted")
        );
    }

    #[test]
    fn reject_route_reports_nothing_and_leaves_validation_to_conversion() {
        let mut req = request_with_lift_marker();
        let n = apply_tool_image_fallback(
            &mut req,
            &route(ProviderType::Anthropic, ToolImageFallback::Reject),
        )
        .unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn plain_tool_message_without_images_is_untouched() {
        let mut req = OpenAIChatRequest {
            model: "m".into(),
            messages: vec![OpenAIMessage {
                role: "tool".into(),
                content: Some(MessageContent::String("plain".into())),
                tool_call_id: Some("call_1".into()),
                ..Default::default()
            }],
            ..Default::default()
        };
        let n = apply_tool_image_fallback(
            &mut req,
            &route(ProviderType::Anthropic, ToolImageFallback::Placeholder),
        )
        .unwrap();
        assert_eq!(n, 0);
        assert!(matches!(
            req.messages[0].content,
            Some(MessageContent::String(_))
        ));
    }
}
