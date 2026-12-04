//! Compatibility tests for OpenAI request parameters that must survive the
//! proxy: `max_completion_tokens` and `stream_options.include_usage`.
//!
//! Both were silently dropped by serde before this change, and the failure mode
//! is nasty: nothing errors, the upstream simply applies its own default. For a
//! reasoning model that means the thinking chain eats the whole budget and the
//! client gets an empty message.

use lumina::convert::*;
use lumina::types::*;
use serde_json::json;

fn base_req() -> OpenAIChatRequest {
    OpenAIChatRequest {
        model: "m".to_string(),
        messages: vec![OpenAIMessage {
            role: "user".to_string(),
            content: Some(MessageContent::String("hi".to_string())),
            name: None,
            tool_calls: None,
            function_call: None,
            tool_call_id: None,
        }],
        ..Default::default()
    }
}

// =============================================================================
// Deserialisation: the fields must not vanish at the door
// =============================================================================

#[test]
fn max_completion_tokens_is_parsed_not_dropped() {
    let raw = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 16384
    });
    let req: OpenAIChatRequest = serde_json::from_value(raw).unwrap();

    assert_eq!(
        req.max_completion_tokens,
        Some(16384),
        "the field must survive deserialisation"
    );
    assert_eq!(req.output_token_limit(), Some(16384));
}

#[test]
fn max_completion_tokens_wins_over_legacy_max_tokens() {
    // Newer field takes precedence: that is the one the caller's model reads.
    let mut req = base_req();
    req.max_tokens = Some(100);
    req.max_completion_tokens = Some(16384);
    assert_eq!(req.output_token_limit(), Some(16384));
}

#[test]
fn legacy_max_tokens_still_works_alone() {
    let mut req = base_req();
    req.max_tokens = Some(512);
    assert_eq!(req.output_token_limit(), Some(512));
}

#[test]
fn no_limit_configured_yields_none() {
    assert_eq!(base_req().output_token_limit(), None);
}

// =============================================================================
// Egress: each provider must receive it under its own field name
// =============================================================================

#[test]
fn ollama_receives_num_predict() {
    let mut req = base_req();
    req.max_completion_tokens = Some(2048);
    let out = convert_openai_to_ollama(&req, Default::default()).unwrap();
    // Ollama reads `options.num_predict`; a top-level field is ignored.
    assert_eq!(out.options.as_ref().unwrap().num_predict, Some(2048));
}

#[test]
fn anthropic_receives_max_tokens() {
    let mut req = base_req();
    req.max_completion_tokens = Some(2048);
    let out = convert_openai_to_anthropic(&req, Default::default()).unwrap();
    assert_eq!(out.max_tokens, 2048);
}

#[test]
fn anthropic_still_defaults_when_absent() {
    // Anthropic requires the field, so the proxy must supply one.
    let out = convert_openai_to_anthropic(&base_req(), Default::default()).unwrap();
    assert_eq!(out.max_tokens, 4096);
}

#[test]
fn gemini_receives_max_output_tokens() {
    let mut req = base_req();
    req.max_completion_tokens = Some(2048);
    let out = convert_openai_to_gemini(&req, Default::default()).unwrap();
    let cfg = out.generation_config.expect("generation config must exist");
    assert_eq!(cfg.max_output_tokens, Some(2048));
}

#[test]
fn gemini_emits_the_limit_even_when_nothing_else_is_set() {
    // The generation config used to be created only when temperature/top_p were
    // present, so a request that set nothing but the limit lost it entirely.
    let mut req = base_req();
    req.max_completion_tokens = Some(777);
    let out = convert_openai_to_gemini(&req, Default::default()).unwrap();
    assert_eq!(
        out.generation_config.and_then(|c| c.max_output_tokens),
        Some(777)
    );
}

#[test]
fn openai_passthrough_keeps_the_field_name() {
    // For openai/openai-compatible the request is forwarded as-is, so the JSON
    // key must be `max_completion_tokens`, not `max_tokens`.
    let mut req = base_req();
    req.max_completion_tokens = Some(2048);
    let value = serde_json::to_value(&req).unwrap();
    assert_eq!(value["max_completion_tokens"], 2048);
    assert!(
        value.get("max_tokens").is_none(),
        "the legacy field must not be invented"
    );
}

// =============================================================================
// stream_options.include_usage
// =============================================================================

#[test]
fn include_usage_is_parsed() {
    let raw = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    let req: OpenAIChatRequest = serde_json::from_value(raw).unwrap();
    assert!(req.wants_stream_usage());
}

#[test]
fn include_usage_absent_means_no_usage_chunk() {
    let mut req = base_req();
    req.stream = Some(true);
    assert!(!req.wants_stream_usage());
}

#[test]
fn include_usage_false_is_respected() {
    let mut req = base_req();
    req.stream_options = Some(StreamOptions {
        include_usage: Some(false),
    });
    assert!(!req.wants_stream_usage());
}
