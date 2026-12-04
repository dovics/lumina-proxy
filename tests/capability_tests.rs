//! Provider capability coverage for the parameters added after §3.2.
//!
//! Two things are checked here, and they need to be checked separately:
//!
//! 1. What actually leaves the proxy. A parameter that is parsed but never
//!    written into the upstream body is indistinguishable from one that was
//!    dropped at deserialization — both leave the upstream on its defaults.
//! 2. That the loss is *visible*. Silently narrowing a request is a bug even
//!    when narrowing is unavoidable, so every drop must show up in
//!    `X-Lumina-Dropped-Params`.

use lumina::config::ProviderType;
use lumina::convert::{
    convert_openai_to_anthropic, convert_openai_to_gemini, convert_openai_to_ollama,
};
use lumina::proxy::dropped_params::{dropped_params_owned, report_header};
use lumina::types::{OpenAIChatRequest, OpenAIToolChoice};

fn req(json: &str) -> OpenAIChatRequest {
    serde_json::from_str(json).expect("request should parse")
}

fn msg(model: &str) -> String {
    format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}]"#,)
}

// =============================================================================
// Parsing: the fields must survive deserialization at all
// =============================================================================

#[test]
fn new_sampling_fields_are_parsed() {
    let parsed = req(&format!(
        "{},\"n\":2,\"seed\":42,\"top_k\":40,\"parallel_tool_calls\":false}}",
        msg("m")
    ));
    assert_eq!(parsed.n, Some(2));
    assert_eq!(parsed.seed, Some(42));
    assert_eq!(parsed.top_k, Some(40));
    assert_eq!(parsed.parallel_tool_calls, Some(false));
}

#[test]
fn logprob_and_penalty_fields_are_parsed() {
    let parsed = req(&format!(
        "{},\"logprobs\":true,\"top_logprobs\":3,\
         \"logit_bias\":{{\"50256\":-100}},\
         \"presence_penalty\":0.5,\"frequency_penalty\":0.25}}",
        msg("m")
    ));
    assert_eq!(parsed.logprobs, Some(true));
    assert_eq!(parsed.top_logprobs, Some(3));
    assert_eq!(
        parsed.logit_bias.as_ref().and_then(|v| v.get("50256")),
        Some(&serde_json::json!(-100))
    );
    assert_eq!(parsed.presence_penalty, Some(0.5));
    assert_eq!(parsed.frequency_penalty, Some(0.25));
}

#[test]
fn unknown_fields_are_captured_rather_than_lost() {
    let parsed = req(&format!("{},\"some_future_param\":{{\"a\":1}}}}", msg("m")));
    assert!(
        parsed.extra.contains_key("some_future_param"),
        "an unrecognised parameter must be recorded so it can be reported"
    );
}

// =============================================================================
// Ollama: sampling settings must live inside `options`
// =============================================================================

#[test]
fn ollama_puts_every_sampling_field_in_options() {
    let parsed = req(&format!(
        "{},\"temperature\":0.3,\"top_p\":0.8,\"top_k\":20,\"seed\":9,\
         \"presence_penalty\":0.1,\"frequency_penalty\":0.2,\"max_tokens\":77}}",
        msg("m")
    ));
    let out = convert_openai_to_ollama(&parsed, Default::default()).unwrap();
    let options = out.options.as_ref().expect("options present");

    assert_eq!(options.temperature, Some(0.3));
    assert_eq!(options.top_p, Some(0.8));
    assert_eq!(options.top_k, Some(20));
    assert_eq!(options.seed, Some(9));
    assert_eq!(options.presence_penalty, Some(0.1));
    assert_eq!(options.frequency_penalty, Some(0.2));
    assert_eq!(options.num_predict, Some(77));

    // The wire format is the contract: Ollama reads `options.num_predict` and
    // ignores a top-level `num_predict` entirely.
    let wire = serde_json::to_value(&out).expect("serialises");
    assert_eq!(wire["options"]["num_predict"], 77);
    assert_eq!(wire["options"]["temperature"], 0.3);
    assert!(
        wire.get("num_predict").is_none(),
        "num_predict at the top level is ignored by Ollama: {wire}"
    );
    assert!(
        wire.get("temperature").is_none(),
        "temperature at the top level is ignored by Ollama: {wire}"
    );
}

#[test]
fn ollama_omits_options_when_nothing_is_set() {
    let parsed = req(&format!("{}}}", msg("m")));
    let out = convert_openai_to_ollama(&parsed, Default::default()).unwrap();
    let wire = serde_json::to_value(&out).expect("serialises");
    assert!(
        wire.get("options").is_none(),
        "an empty options object should not be sent: {wire}"
    );
}

// =============================================================================
// Anthropic: top_k, tool_choice and thinking
// =============================================================================

#[test]
fn anthropic_maps_top_k_and_tool_choice_object() {
    let parsed = req(&format!(
        "{},\"top_k\":15,\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"lookup\"}}}}}}",
        msg("m")
    ));
    let out = convert_openai_to_anthropic(&parsed, Default::default()).unwrap();

    assert_eq!(out.top_k, Some(15));
    match out.tool_choice {
        Some(lumina::types::AnthropicToolChoice::Tool { name }) => assert_eq!(name, "lookup"),
        other => panic!("expected a named tool choice, got {other:?}"),
    }
}

#[test]
fn anthropic_translates_required_tool_choice_to_any() {
    // OpenAI spells "must call a tool" as `required`; Anthropic spells it `any`.
    let parsed = req(&format!("{},\"tool_choice\":\"required\"}}", msg("m")));
    let out = convert_openai_to_anthropic(&parsed, Default::default()).unwrap();
    assert_eq!(
        out.tool_choice,
        Some(lumina::types::AnthropicToolChoice::Any)
    );
}

#[test]
fn anthropic_turns_reasoning_effort_into_a_thinking_budget() {
    let parsed = req(&format!("{},\"reasoning_effort\":\"high\"}}", msg("m")));
    let out = convert_openai_to_anthropic(&parsed, Default::default()).unwrap();
    let thinking = out.thinking.expect("thinking enabled");
    assert_eq!(thinking.type_, "enabled");
    assert!(
        thinking.budget_tokens.unwrap_or(0) >= 1024,
        "budget must be usable"
    );
}

#[test]
fn anthropic_without_reasoning_effort_sends_no_thinking() {
    let parsed = req(&format!("{}}}", msg("m")));
    let out = convert_openai_to_anthropic(&parsed, Default::default()).unwrap();
    assert!(out.thinking.is_none());
}

// =============================================================================
// Gemini: topK, candidateCount, seed
// =============================================================================

#[test]
fn gemini_maps_top_k_n_and_seed() {
    let parsed = req(&format!("{},\"top_k\":30,\"n\":2,\"seed\":123}}", msg("m")));
    let out = convert_openai_to_gemini(&parsed, Default::default()).unwrap();
    let config = out.generation_config.expect("generation config present");
    assert_eq!(config.top_k, Some(30));
    assert_eq!(config.candidate_count, Some(2));
    assert_eq!(config.seed, Some(123));
}

#[test]
fn gemini_builds_a_generation_config_for_a_lone_new_field() {
    // The block used to be created only when temperature/top_p/stop/max_tokens
    // were present, so a `top_k`-only request lost the whole config.
    let parsed = req(&format!("{},\"top_k\":12}}", msg("m")));
    let out = convert_openai_to_gemini(&parsed, Default::default()).unwrap();
    let config = out.generation_config.expect("generation config present");
    assert_eq!(config.top_k, Some(12));
}

// =============================================================================
// Dropped-parameter reporting
// =============================================================================

#[test]
fn passthrough_upstreams_report_no_losses() {
    let parsed = req(&format!(
        "{},\"logit_bias\":{{\"1\":1}},\"logprobs\":true,\"seed\":3,\"user\":\"u\"}}",
        msg("m")
    ));
    for provider in [ProviderType::OpenAi, ProviderType::OpenAiCompatible] {
        assert!(
            dropped_params_owned(&parsed, provider).is_empty(),
            "{provider:?} forwards the body verbatim and loses nothing"
        );
    }
}

#[test]
fn anthropic_reports_parameters_it_cannot_express() {
    let parsed = req(&format!(
        "{},\"seed\":1,\"logprobs\":true,\"logit_bias\":{{\"1\":1}},\
         \"store\":true,\"metadata\":{{\"k\":\"v\"}}}}",
        msg("m")
    ));
    let report = dropped_params_owned(&parsed, ProviderType::Anthropic);

    for expected in ["seed", "logprobs", "logit_bias", "store"] {
        assert!(
            report.iter().any(|r| r == expected),
            "expected {expected} in {report:?}"
        );
    }
    // Fields Anthropic *does* support must never be reported: metadata is
    // forwarded since the Anthropic outbound request carries it.
    assert!(!report.iter().any(|r| r == "top_k"));
    assert!(!report.iter().any(|r| r == "metadata"));
}

#[test]
fn ollama_reports_n_and_logprobs() {
    let parsed = req(&format!("{},\"n\":3,\"logprobs\":true}}", msg("m")));
    let report = dropped_params_owned(&parsed, ProviderType::Ollama);
    assert!(report.iter().any(|r| r == "n"));
    assert!(report.iter().any(|r| r == "logprobs"));
}

#[test]
fn gemini_reports_only_what_it_lacks() {
    let parsed = req(&format!(
        "{},\"n\":2,\"seed\":5,\"top_k\":9,\"logit_bias\":{{\"1\":1}}}}",
        msg("m")
    ));
    let report = dropped_params_owned(&parsed, ProviderType::Gemini);
    assert!(report.iter().any(|r| r == "logit_bias"));
    for supported in ["n", "seed", "top_k"] {
        assert!(
            !report.iter().any(|r| r == supported),
            "Gemini supports {supported}, it must not be reported: {report:?}"
        );
    }
}

#[test]
fn unknown_parameters_are_reported_for_every_non_passthrough_provider() {
    let parsed = req(&format!("{},\"brand_new_param\":1}}", msg("m")));
    for provider in [
        ProviderType::Ollama,
        ProviderType::Anthropic,
        ProviderType::Gemini,
    ] {
        let report = dropped_params_owned(&parsed, provider);
        assert!(
            report.iter().any(|r| r == "brand_new_param"),
            "{provider:?} should report an unrecognised parameter: {report:?}"
        );
    }
}

#[test]
fn report_header_lists_names_and_is_absent_when_clean() {
    let clean = req(&format!("{}}}", msg("m")));
    let report = dropped_params_owned(&clean, ProviderType::Anthropic);
    assert!(report_header(&report).is_none());

    let lossy = req(&format!("{},\"seed\":1,\"logprobs\":true}}", msg("m")));
    let report = dropped_params_owned(&lossy, ProviderType::Anthropic);
    let (name, value) = report_header(&report).expect("header present");
    assert_eq!(name, "X-Lumina-Dropped-Params");
    assert_eq!(value, "logprobs,seed");
}

#[test]
fn tool_choice_none_is_reported_for_anthropic() {
    // The field maps, but the *value* has no Anthropic equivalent — reporting
    // only the field would miss this.
    let mut parsed = req(&format!("{}}}", msg("m")));
    parsed.tool_choice = Some(OpenAIToolChoice::String("none".to_string()));
    let report = dropped_params_owned(&parsed, ProviderType::Anthropic);
    assert!(report.iter().any(|r| r == "tool_choice"), "{report:?}");
}
