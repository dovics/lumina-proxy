//! Reporting parameters the proxy accepted but could not forward.
//!
//! The proxy speaks OpenAI's schema downstream and five different schemas
//! upstream. Some OpenAI parameters have no equivalent anywhere else — there is
//! no `logit_bias` in Anthropic's API, no `logprobs` in Ollama's. Dropping them
//! is unavoidable; dropping them *silently* is not. A caller whose sampler
//! settings disappeared has no way to tell a misconfigured client from a proxy
//! that quietly ignored the request.
//!
//! So every request that loses a parameter gets an `X-Lumina-Dropped-Params`
//! response header naming what was lost, plus a debug log line. This module only
//! *decides* what is lost; the handlers attach the result.
//!
//! The rules are per-provider because "supported" is a provider property, not a
//! global one: `seed` is fine on OpenAI-compatible upstreams and meaningless on
//! Anthropic. Encoding that here, once, keeps the decision testable without a
//! network, and keeps it out of the conversion functions, which should stay
//! focused on shape rather than policy.

use crate::config::ProviderType;
use crate::types::OpenAIChatRequest;

/// Response header carrying the comma-separated list of dropped parameters.
pub const DROPPED_PARAMS_HEADER: &str = "X-Lumina-Dropped-Params";

/// Parameters this request carries that `provider` cannot honour.
///
/// Ordered as in [`OpenAIChatRequest`] so the output is stable, which makes both
/// the header and the tests deterministic.
pub fn dropped_params(req: &OpenAIChatRequest, provider: ProviderType) -> Vec<&'static str> {
    let mut dropped = Vec::new();

    // Every provider-specific path re-serializes into its own struct, so
    // anything not modelled there is gone. The passthrough paths
    // (openai, openai-compatible) forward the request verbatim, so nothing is
    // lost there.
    let passthrough = matches!(
        provider,
        ProviderType::OpenAi | ProviderType::OpenAiCompatible
    );
    if passthrough {
        return dropped;
    }

    match provider {
        ProviderType::Ollama => {
            // Ollama's chat API has no logprobs, no per-token bias, no tool
            // choice control, no response persistence and no speculative
            // decoding. `n` is unsupported too: Ollama returns exactly one
            // message per call.
            if req.logprobs.is_some() {
                dropped.push("logprobs");
            }
            if req.top_logprobs.is_some() {
                dropped.push("top_logprobs");
            }
            if req.logit_bias.is_some() {
                dropped.push("logit_bias");
            }
            if req.parallel_tool_calls.is_some() {
                dropped.push("parallel_tool_calls");
            }
            if req.tool_choice.is_some() {
                dropped.push("tool_choice");
            }
            if req.user.is_some() {
                dropped.push("user");
            }
            if req.metadata.is_some() {
                dropped.push("metadata");
            }
            if req.store.is_some() {
                dropped.push("store");
            }
            if req.prediction.is_some() {
                dropped.push("prediction");
            }
            if req.reasoning_effort.is_some() {
                dropped.push("reasoning_effort");
            }
            if req.n.is_some() {
                dropped.push("n");
            }
        }
        ProviderType::Anthropic => {
            // Anthropic has no logprobs, no per-token bias, no seed, and no
            // response persistence. `top_k` and `tool_choice` are mapped, and
            // `reasoning_effort` becomes a thinking budget.
            if req.logprobs.is_some() {
                dropped.push("logprobs");
            }
            if req.top_logprobs.is_some() {
                dropped.push("top_logprobs");
            }
            if req.logit_bias.is_some() {
                dropped.push("logit_bias");
            }
            if req.seed.is_some() {
                dropped.push("seed");
            }
            if req.parallel_tool_calls.is_some() {
                dropped.push("parallel_tool_calls");
            }
            if req.user.is_some() {
                dropped.push("user");
            }
            if req.metadata.is_some() {
                dropped.push("metadata");
            }
            if req.store.is_some() {
                dropped.push("store");
            }
            if req.prediction.is_some() {
                dropped.push("prediction");
            }
            if req.n.is_some() {
                dropped.push("n");
            }
            if req.presence_penalty.is_some() {
                dropped.push("presence_penalty");
            }
            if req.frequency_penalty.is_some() {
                dropped.push("frequency_penalty");
            }
        }
        ProviderType::Gemini => {
            // Gemini honours `n` (candidateCount), `top_k` and `seed`, but has
            // no logprobs, no per-token bias and no tool-choice-by-name object.
            if req.logprobs.is_some() {
                dropped.push("logprobs");
            }
            if req.top_logprobs.is_some() {
                dropped.push("top_logprobs");
            }
            if req.logit_bias.is_some() {
                dropped.push("logit_bias");
            }
            if req.parallel_tool_calls.is_some() {
                dropped.push("parallel_tool_calls");
            }
            if req.user.is_some() {
                dropped.push("user");
            }
            if req.metadata.is_some() {
                dropped.push("metadata");
            }
            if req.store.is_some() {
                dropped.push("store");
            }
            if req.prediction.is_some() {
                dropped.push("prediction");
            }
            if req.reasoning_effort.is_some() {
                dropped.push("reasoning_effort");
            }
            if req.presence_penalty.is_some() {
                dropped.push("presence_penalty");
            }
            if req.frequency_penalty.is_some() {
                dropped.push("frequency_penalty");
            }
        }
        ProviderType::OpenAi | ProviderType::OpenAiCompatible => {}
    }

    // `tool_choice: "none"` has no Anthropic equivalent even though the field
    // itself is mapped, so name the value we could not express rather than
    // letting the caller believe it took effect.
    if provider == ProviderType::Anthropic
        && matches!(
            req.tool_choice,
            Some(crate::types::OpenAIToolChoice::String(ref s)) if s == "none"
        )
    {
        dropped.push("tool_choice");
    }

    dropped
}

/// Like [`dropped_params`], but also includes unknown top-level fields captured
/// by `#[serde(flatten)]`, which need owned strings to name.
///
/// Only non-passthrough providers report them: `#[serde(flatten)]` re-emits the
/// extras when the request is serialized, so an openai-compatible upstream
/// really does receive them. Reporting those would be the opposite failure —
/// naming a loss that never happened.
pub fn dropped_params_owned(req: &OpenAIChatRequest, provider: ProviderType) -> Vec<String> {
    let mut report: Vec<String> = dropped_params(req, provider)
        .into_iter()
        .map(str::to_string)
        .collect();
    if !matches!(
        provider,
        ProviderType::OpenAi | ProviderType::OpenAiCompatible
    ) {
        report.extend(req.extra.keys().cloned());
    }
    report
}

/// Build the header value for a report, or `None` when nothing was dropped.
pub fn report_header(report: &[String]) -> Option<(String, String)> {
    if report.is_empty() {
        None
    } else {
        Some((DROPPED_PARAMS_HEADER.to_string(), report.join(",")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> OpenAIChatRequest {
        OpenAIChatRequest {
            model: "m".to_string(),
            messages: Vec::new(),
            temperature: None,
            top_p: None,
            max_tokens: None,
            max_completion_tokens: None,
            stream: None,
            stream_options: None,
            stop: None,
            tools: None,
            tool_choice: None,
            presence_penalty: None,
            frequency_penalty: None,
            response_format: None,
            reasoning_effort: None,
            n: None,
            seed: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            parallel_tool_calls: None,
            user: None,
            metadata: None,
            store: None,
            prediction: None,
            top_k: None,
            extra: Default::default(),
        }
    }

    #[test]
    fn passthrough_providers_drop_nothing() {
        let mut req = base();
        req.logit_bias = Some(serde_json::json!({"1": 2}));
        req.logprobs = Some(true);
        req.user = Some("u".to_string());

        assert!(dropped_params(&req, ProviderType::OpenAi).is_empty());
        assert!(dropped_params(&req, ProviderType::OpenAiCompatible).is_empty());
    }

    #[test]
    fn ollama_reports_what_it_cannot_express() {
        let mut req = base();
        req.logprobs = Some(true);
        req.logit_bias = Some(serde_json::json!({}));
        req.n = Some(2);
        // Ollama does honour these, so they must not be reported.
        req.seed = Some(7);
        req.top_k = Some(40);

        let report = dropped_params(&req, ProviderType::Ollama);
        assert!(report.contains(&"logprobs"));
        assert!(report.contains(&"logit_bias"));
        assert!(report.contains(&"n"));
        assert!(!report.contains(&"seed"));
        assert!(!report.contains(&"top_k"));
    }

    #[test]
    fn anthropic_reports_seed_and_logprobs_but_keeps_top_k() {
        let mut req = base();
        req.seed = Some(1);
        req.logprobs = Some(true);
        req.top_k = Some(5);

        let report = dropped_params(&req, ProviderType::Anthropic);
        assert_eq!(report, vec!["logprobs", "seed"]);
    }

    #[test]
    fn anthropic_reports_tool_choice_none() {
        let mut req = base();
        req.tool_choice = Some(crate::types::OpenAIToolChoice::String("none".to_string()));

        let report = dropped_params(&req, ProviderType::Anthropic);
        assert_eq!(report, vec!["tool_choice"]);
    }

    #[test]
    fn gemini_keeps_n_and_seed() {
        let mut req = base();
        req.n = Some(3);
        req.seed = Some(42);
        req.top_k = Some(20);

        let report = dropped_params(&req, ProviderType::Gemini);
        assert!(!report.contains(&"n"));
        assert!(!report.contains(&"seed"));
        assert!(!report.contains(&"top_k"));
    }

    #[test]
    fn unknown_fields_are_reported_as_owned() {
        let mut req = base();
        req.extra
            .insert("future_param".to_string(), serde_json::json!(1));

        let report = dropped_params_owned(&req, ProviderType::Anthropic);
        assert_eq!(report, vec!["future_param"]);
    }

    #[test]
    fn unknown_fields_are_not_reported_for_passthrough_providers() {
        // `#[serde(flatten)]` re-emits the extras, so the upstream receives
        // them; naming them as dropped would be a false alarm.
        let mut req = base();
        req.extra
            .insert("future_param".to_string(), serde_json::json!(1));

        for provider in [ProviderType::OpenAi, ProviderType::OpenAiCompatible] {
            let report = dropped_params_owned(&req, provider);
            assert!(
                report.is_empty(),
                "{provider:?} forwards unknown fields, so nothing was dropped: {report:?}"
            );
        }
    }

    #[test]
    fn header_is_absent_when_nothing_is_dropped() {
        let req = base();
        assert!(report_header(&[]).is_none());

        let report = dropped_params_owned(&req, ProviderType::Gemini);
        assert!(report_header(&report).is_none());
    }

    #[test]
    fn header_joins_names_with_commas() {
        let mut req = base();
        req.seed = Some(1);
        req.logprobs = Some(true);

        let report = dropped_params_owned(&req, ProviderType::Anthropic);
        let (name, value) = report_header(&report).expect("some report");
        assert_eq!(name, DROPPED_PARAMS_HEADER);
        assert_eq!(value, "logprobs,seed");
    }
}
