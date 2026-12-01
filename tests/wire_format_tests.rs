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

    let wire = serde_json::to_value(convert_openai_to_gemini(&req).unwrap()).unwrap();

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

    let wire = serde_json::to_value(convert_openai_to_anthropic(&req).unwrap()).unwrap();
    assert_eq!(wire["system"], "be terse");
    assert_eq!(wire["max_tokens"], 128);
    assert_eq!(wire["stop_sequences"][0], "STOP");
    assert!(wire["messages"].as_array().unwrap().len() == 1);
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
