//! Wire-format tests: every provider struct must round-trip the *actual* JSON
//! that provider's API puts on the wire.
//!
//! These exist because the Gemini structs were declared in snake_case while the
//! API speaks camelCase, so `usageMetadata` / `finishReason` / `generationConfig`
//! silently deserialized to `None`. Rust-side struct construction (what
//! `conversion_tests.rs` does) can never catch that class of bug.

use lumina::convert::{
    convert_gemini_stream_chunk_to_openai, convert_gemini_to_openai, convert_openai_to_anthropic,
    convert_openai_to_gemini,
};
use lumina::types::*;

// =============================================================================
// Gemini: real API payload -> our types
// =============================================================================

const GEMINI_NON_STREAM_BODY: &str = r#"{
  "candidates": [
    {
      "content": { "role": "model", "parts": [{ "text": "Hello there" }] },
      "finishReason": "STOP",
      "index": 0,
      "safetyRatings": [{ "category": "HARM_CATEGORY_HATE_SPEECH", "probability": "NEGLIGIBLE" }]
    }
  ],
  "usageMetadata": {
    "promptTokenCount": 11,
    "candidatesTokenCount": 4,
    "totalTokenCount": 15
  },
  "modelVersion": "gemini-2.5-pro"
}"#;

#[test]
fn gemini_non_stream_body_deserializes_usage_and_finish_reason() {
    let resp: GeminiChatResponse =
        serde_json::from_str(GEMINI_NON_STREAM_BODY).expect("must parse a real Gemini body");

    let usage = resp
        .usage_metadata
        .as_ref()
        .expect("usageMetadata must be picked up");
    assert_eq!(usage.prompt_token_count, 11);
    assert_eq!(usage.candidates_token_count, 4);
    assert_eq!(usage.total_token_count, 15);

    assert_eq!(
        resp.candidates[0].finish_reason.as_deref(),
        Some("STOP"),
        "finishReason must not be dropped"
    );
    assert_eq!(
        resp.candidates[0].content.parts[0].text.as_deref(),
        Some("Hello there")
    );

    // And the OpenAI view of it must carry the numbers through.
    let openai = convert_gemini_to_openai(&resp, "gemini-test", 1);
    assert_eq!(openai.usage.prompt_tokens, 11);
    assert_eq!(openai.usage.completion_tokens, 4);
    assert_eq!(openai.usage.total_tokens, 15);
    assert_eq!(openai.choices[0].finish_reason.as_deref(), Some("stop"));
}

#[test]
fn gemini_stream_chunk_deserializes_camel_case() {
    let chunk: GeminiStreamChunk = serde_json::from_str(
        r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"chunk"}]},"finishReason":"MAX_TOKENS"}],
            "usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":9,"totalTokenCount":12}}"#,
    )
    .expect("must parse a real Gemini SSE chunk");

    assert_eq!(
        chunk
            .usage_metadata
            .as_ref()
            .unwrap()
            .candidates_token_count,
        9
    );
    assert_eq!(
        chunk.candidates[0].finish_reason.as_deref(),
        Some("MAX_TOKENS")
    );

    let openai = convert_gemini_stream_chunk_to_openai(&chunk, "id", 1, "m");
    assert_eq!(openai.choices[0].finish_reason.as_deref(), Some("length"));
}

#[test]
fn gemini_missing_usage_metadata_does_not_fail() {
    // Blocked / safety-filtered replies carry no usageMetadata at all.
    let resp: GeminiChatResponse = serde_json::from_str(r#"{"candidates":[]}"#).unwrap();
    assert!(resp.usage_metadata.is_none());
    assert!(resp.candidates.is_empty());
}

#[test]
fn gemini_request_serializes_to_camel_case() {
    let req = OpenAIChatRequest {
        model: "m".to_string(),
        messages: vec![OpenAIMessage {
            role: "user".to_string(),
            content: Some(MessageContent::String("hi".to_string())),
            ..Default::default()
        }],
        temperature: Some(0.5),
        top_p: Some(0.9),
        max_tokens: Some(256),
        stop: Some(vec!["END".to_string()]),
        tools: Some(vec![OpenAITool {
            id: None,
            r#type: "function".to_string(),
            function: Some(OpenAIToolFunction {
                name: "lookup".to_string(),
                description: Some("d".to_string()),
                parameters: Some(serde_json::json!({"type": "object"})),
                strict: None,
            }),
        }]),
        ..Default::default()
    };

    let wire =
        serde_json::to_value(convert_openai_to_gemini(&req, Default::default()).unwrap()).unwrap();

    // camelCase keys the real API requires
    assert_eq!(wire["generationConfig"]["maxOutputTokens"], 256);
    assert_eq!(wire["generationConfig"]["topP"], 0.9);
    assert_eq!(wire["generationConfig"]["stopSequences"][0], "END");
    assert_eq!(
        wire["tools"][0]["functionDeclarations"][0]["name"],
        "lookup"
    );

    // and no snake_case leftovers
    let text = wire.to_string();
    for wrong in [
        "generation_config",
        "max_output_tokens",
        "stop_sequences",
        "function_declarations",
        "\"top_p\"",
    ] {
        assert!(
            !text.contains(wrong),
            "snake_case leaked into Gemini payload: {wrong}"
        );
    }
}

// =============================================================================
// Anthropic: real API payload -> our types
// =============================================================================

#[test]
fn anthropic_non_stream_body_deserializes() {
    let resp: AnthropicChatResponse = serde_json::from_str(
        r#"{"id":"msg_01","type":"message","role":"assistant","model":"claude-3-5-sonnet",
            "content":[{"type":"text","text":"Hi!"}],
            "stop_reason":"end_turn","stop_sequence":null,
            "usage":{"input_tokens":10,"output_tokens":3}}"#,
    )
    .expect("must parse a real Anthropic body");

    assert_eq!(resp.usage.input_tokens, 10);
    assert_eq!(resp.usage.output_tokens, 3);
    assert_eq!(resp.content[0].text.as_deref(), Some("Hi!"));
}

#[test]
fn anthropic_request_serializes_wire_shape() {
    let req = OpenAIChatRequest {
        model: "claude".to_string(),
        messages: vec![
            OpenAIMessage {
                role: "system".to_string(),
                content: Some(MessageContent::String("be terse".to_string())),
                ..Default::default()
            },
            OpenAIMessage {
                role: "user".to_string(),
                content: Some(MessageContent::String("hi".to_string())),
                ..Default::default()
            },
        ],
        max_tokens: Some(128),
        stop: Some(vec!["STOP".to_string()]),
        ..Default::default()
    };

    let wire = serde_json::to_value(convert_openai_to_anthropic(&req, Default::default()).unwrap())
        .unwrap();
    assert_eq!(wire["system"], "be terse");
    assert_eq!(wire["max_tokens"], 128);
    assert_eq!(wire["stop_sequences"][0], "STOP");
    assert!(wire["messages"].as_array().unwrap().len() == 1);
}

/// A Claude Code style inbound Messages request with thinking, top_k,
/// metadata and a named tool_choice — the payload shapes §3.5 must not lose.
const ANTHROPIC_INBOUND_FULL: &str = r#"{
  "model": "claude-sonnet-4-5",
  "max_tokens": 16000,
  "top_k": 20,
  "metadata": { "user_id": "user_abc" },
  "thinking": { "type": "enabled", "budget_tokens": 8000 },
  "tool_choice": { "type": "tool", "name": "get_weather" },
  "tools": [{
    "name": "get_weather",
    "description": "Get weather",
    "input_schema": { "type": "object", "properties": { "city": { "type": "string" } } }
  }],
  "messages": [{ "role": "user", "content": "Weather in Paris?" }]
}"#;

#[test]
fn anthropic_inbound_thinking_top_k_metadata_tool_choice_survive() {
    let req: AnthropicMessagesRequest =
        serde_json::from_str(ANTHROPIC_INBOUND_FULL).expect("must parse a real Claude Code body");
    let chat = lumina::convert::convert_anthropic_messages_to_chat(&req, Default::default())
        .expect("conversion must succeed");

    // top_k and metadata ride the internal request.
    assert_eq!(
        chat.top_k,
        Some(20),
        "top_k must not be dropped at the door"
    );
    assert_eq!(
        chat.metadata.as_ref().and_then(|m| m.get("user_id")),
        Some(&serde_json::json!("user_abc")),
        "metadata must not be dropped at the door"
    );
    // thinking enabled → reasoning_effort so reasoning upstreams think.
    assert_eq!(chat.reasoning_effort.as_deref(), Some("medium"));
    // named tool_choice → the OpenAI object shape.
    assert_eq!(
        chat.tool_choice,
        Some(OpenAIToolChoice::Object {
            type_: "function".to_string(),
            function: lumina::types::OpenAIToolChoiceFunction {
                name: "get_weather".to_string()
            }
        })
    );

    // And the full outbound wire shape toward an Anthropic upstream keeps all
    // of it: top_k, metadata, thinking budget, named tool_choice.
    let wire = serde_json::to_value(
        lumina::convert::convert_openai_to_anthropic(&chat, Default::default()).unwrap(),
    )
    .unwrap();
    assert_eq!(wire["top_k"], 20);
    assert_eq!(wire["metadata"]["user_id"], "user_abc");
    assert_eq!(wire["thinking"]["type"], "enabled");
    assert!(
        wire["thinking"]["budget_tokens"].as_u64().unwrap() >= 1024,
        "the thinking budget must be usable, got {wire}"
    );
    assert_eq!(wire["tool_choice"]["type"], "tool");
    assert_eq!(wire["tool_choice"]["name"], "get_weather");
}

#[test]
fn anthropic_inbound_disabled_thinking_stays_off() {
    let raw = r#"{
        "model": "m", "max_tokens": 100,
        "thinking": { "type": "disabled" },
        "messages": [{ "role": "user", "content": "hi" }]
    }"#;
    let req: AnthropicMessagesRequest = serde_json::from_str(raw).unwrap();
    let chat =
        lumina::convert::convert_anthropic_messages_to_chat(&req, Default::default()).unwrap();
    assert!(
        chat.reasoning_effort.is_none(),
        "thinking disabled must not turn reasoning on"
    );
}

#[test]
fn anthropic_inbound_thinking_block_marks_reasoning() {
    // An assistant turn replayed with its reasoning (what Claude Code sends on
    // tool-use follow-ups) must signal "this conversation thinks".
    let raw = r#"{
        "model": "m", "max_tokens": 100,
        "messages": [
            { "role": "user", "content": "hi" },
            { "role": "assistant", "content": [
                { "type": "thinking", "thinking": "Because...", "signature": "sig" },
                { "type": "text", "text": "Hello" }
            ]},
            { "role": "user", "content": "more" }
        ]
    }"#;
    let req: AnthropicMessagesRequest = serde_json::from_str(raw).unwrap();
    let chat =
        lumina::convert::convert_anthropic_messages_to_chat(&req, Default::default()).unwrap();
    assert_eq!(chat.reasoning_effort.as_deref(), Some("medium"));
    // The replayed text must still be there.
    let assistant = &chat.messages[1];
    assert_eq!(assistant.role, "assistant");
    assert!(
        assistant
            .content
            .as_ref()
            .map(|c| c.as_string())
            .unwrap_or_default()
            .contains("Hello"),
        "text of a thinking turn must survive: {assistant:?}"
    );
}

#[test]
fn anthropic_cache_control_system_blocks_reach_anthropic_upstream() {
    // Claude Code sends block-form system prompts with cache_control; only an
    // Anthropic upstream can honour it, so the blocks must round-trip.
    let raw = r#"{
        "model": "m", "max_tokens": 100,
        "system": [
            { "type": "text", "text": "You are terse.", "cache_control": { "type": "ephemeral" } }
        ],
        "messages": [{ "role": "user", "content": "hi" }]
    }"#;
    let req: AnthropicMessagesRequest = serde_json::from_str(raw).unwrap();
    let chat =
        lumina::convert::convert_anthropic_messages_to_chat(&req, Default::default()).unwrap();

    let wire = serde_json::to_value(
        lumina::convert::convert_openai_to_anthropic(&chat, Default::default()).unwrap(),
    )
    .unwrap();
    let blocks = wire["system"].as_array().expect("block-form system");
    assert_eq!(blocks[0]["type"], "text");
    assert_eq!(blocks[0]["text"], "You are terse.");
    assert_eq!(blocks[0]["cache_control"]["type"], "ephemeral");
}

#[test]
fn anthropic_tool_conversation_round_trips_through_proxy() {
    // A multi-turn tool conversation (Claude Code mid-task) sent to an
    // Anthropic upstream must keep tool_use / tool_result on the wire.
    let raw = r#"{
        "model": "m", "max_tokens": 100,
        "tools": [{
            "name": "get_weather", "description": "d",
            "input_schema": { "type": "object" }
        }],
        "messages": [
            { "role": "user", "content": "Weather?" },
            { "role": "assistant", "content": [
                { "type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": { "city": "Paris" } }
            ]},
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "toolu_1", "content": "18C sunny" }
            ]}
        ]
    }"#;
    let req: AnthropicMessagesRequest = serde_json::from_str(raw).unwrap();
    let chat =
        lumina::convert::convert_anthropic_messages_to_chat(&req, Default::default()).unwrap();
    let wire = serde_json::to_value(
        lumina::convert::convert_openai_to_anthropic(&chat, Default::default()).unwrap(),
    )
    .unwrap();

    let assistant = &wire["messages"][1];
    assert_eq!(assistant["content"][0]["type"], "tool_use");
    assert_eq!(assistant["content"][0]["id"], "toolu_1");
    assert_eq!(assistant["content"][0]["name"], "get_weather");
    assert_eq!(assistant["content"][0]["input"]["city"], "Paris");

    let result = &wire["messages"][2];
    assert_eq!(result["role"], "user", "tool_result rides a user message");
    assert_eq!(result["content"][0]["type"], "tool_result");
    assert_eq!(result["content"][0]["tool_use_id"], "toolu_1");
    assert_eq!(result["content"][0]["content"], "18C sunny");
}

#[test]
fn anthropic_inbound_tool_choice_any_maps_to_required() {
    let raw = r#"{
        "model": "m", "max_tokens": 100,
        "tool_choice": { "type": "any" },
        "messages": [{ "role": "user", "content": "hi" }]
    }"#;
    let req: AnthropicMessagesRequest = serde_json::from_str(raw).unwrap();
    let chat =
        lumina::convert::convert_anthropic_messages_to_chat(&req, Default::default()).unwrap();
    assert_eq!(
        chat.tool_choice,
        Some(OpenAIToolChoice::String("required".to_string()))
    );
    // and back out toward Anthropic it is `any` again.
    let wire = serde_json::to_value(
        lumina::convert::convert_openai_to_anthropic(&chat, Default::default()).unwrap(),
    )
    .unwrap();
    assert_eq!(wire["tool_choice"]["type"], "any");
}

#[test]
fn anthropic_inbound_wire_system_and_stream_chunks() {
    // Real Anthropic SSE: id/model live on message_start only. Frames without
    // them used to fail parsing entirely.
    let frame: AnthropicStreamChunk = serde_json::from_str(
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Hmm"}}"#,
    )
    .expect("a content_block_delta frame without id/model must parse");
    let thinking = frame.delta.as_ref().and_then(|d| d.thinking.clone());
    assert_eq!(thinking, Some("Hmm".to_string()));

    let openai = lumina::convert::convert_anthropic_stream_chunk_to_openai(&frame, 1, "m");
    assert_eq!(
        openai.choices[0].delta.reasoning.as_deref(),
        Some("Hmm"),
        "thinking deltas surface as reasoning deltas"
    );
    assert_eq!(openai.choices[0].delta.content, None);
}

// =============================================================================
// Ollama
// =============================================================================

#[test]
fn ollama_response_deserializes() {
    let resp: OllamaChatResponse = serde_json::from_str(
        r#"{"model":"llama3","created_at":"2025-01-01T00:00:00Z",
            "message":{"role":"assistant","content":"hey"},
            "done":true,"eval_count":7,"prompt_eval_count":3}"#,
    )
    .unwrap();
    assert_eq!(resp.eval_count, Some(7));
    assert_eq!(resp.prompt_eval_count, Some(3));
    assert_eq!(resp.message.content, "hey");
}
