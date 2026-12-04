//! Format conversion functions between OpenAI standard and provider-native formats

use crate::config::ToolImageFallback;
use crate::types::*;
use std::time::{SystemTime, UNIX_EPOCH};

// =============================================================================
// Vision / multi-modal content helpers
// =============================================================================

/// Text replacing an image that a tool result carried but the target provider
/// cannot express. English by design: it must be readable by the model, which
/// is exactly what makes a downgrade visible rather than silent.
pub const TOOL_IMAGE_PLACEHOLDER: &str =
    "[image omitted: an image was returned by the tool, but this model cannot view images]";

/// An image as the OpenAI-facing request described it, normalized across the
/// two shapes clients actually send.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum VisionImage {
    /// A URL the upstream should fetch (often a `data:` URI carrying base64).
    Url(String),
    /// Base64 media plus its MIME type (Anthropic's native shape).
    Base64 { media_type: String, data: String },
}

/// Pull the image out of one inbound OpenAI `image_url` part.
pub(crate) fn openai_image_from_part(part: &serde_json::Value) -> Result<VisionImage, ProxyError> {
    let url = part
        .pointer("/image_url/url")
        .and_then(|u| u.as_str())
        .ok_or_else(|| {
            ProxyError::UnsupportedContent(format!(
                "image_url part is missing image_url.url: {}",
                part
            ))
        })?;
    if let Some(data) = url.strip_prefix("data:") {
        // OpenAI's data-URL form: `data:image/png;base64,<payload>`.
        let Some((meta, encoded)) = data.split_once(",") else {
            return Err(ProxyError::UnsupportedContent(format!(
                "image_url data URL has no base64 payload: {:.80}",
                url
            )));
        };
        let media_type = meta
            .split(';')
            .next()
            .filter(|m| !m.is_empty())
            .unwrap_or("application/octet-stream")
            .to_string();
        Ok(VisionImage::Base64 {
            media_type,
            data: encoded.to_string(),
        })
    } else {
        Ok(VisionImage::Url(url.to_string()))
    }
}

/// Pull the image out of one Anthropic `image` block (inbound Messages API).
fn anthropic_image_from_block(block: &serde_json::Value) -> Result<VisionImage, ProxyError> {
    let source_type = block
        .pointer("/source/type")
        .and_then(|t| t.as_str())
        .unwrap_or("");
    match source_type {
        "base64" => {
            let media_type = block
                .pointer("/source/media_type")
                .and_then(|t| t.as_str())
                .unwrap_or("application/octet-stream")
                .to_string();
            let data = block
                .pointer("/source/data")
                .and_then(|t| t.as_str())
                .ok_or_else(|| {
                    ProxyError::UnsupportedContent(
                        "anthropic image block with base64 source has no data".to_string(),
                    )
                })?;
            Ok(VisionImage::Base64 {
                media_type,
                data: data.to_string(),
            })
        }
        "url" => {
            let url = block
                .pointer("/source/url")
                .and_then(|t| t.as_str())
                .ok_or_else(|| {
                    ProxyError::UnsupportedContent(
                        "anthropic image block with url source has no url".to_string(),
                    )
                })?;
            Ok(VisionImage::Url(url.to_string()))
        }
        other => Err(ProxyError::UnsupportedContent(format!(
            "anthropic image block has unsupported source type {:?}",
            other
        ))),
    }
}

/// Split an OpenAI message's content into its text and, when present, its
/// images.
fn message_text_and_images(
    content: Option<&MessageContent>,
) -> Result<(String, Vec<VisionImage>), ProxyError> {
    let Some(content) = content else {
        return Ok((String::new(), Vec::new()));
    };
    match content {
        MessageContent::String(s) => Ok((s.clone(), Vec::new())),
        MessageContent::Array(parts) => {
            let mut text_parts: Vec<&str> = Vec::new();
            let mut images: Vec<VisionImage> = Vec::new();
            for part in parts {
                match part.get("type").and_then(|t| t.as_str()).unwrap_or("text") {
                    "text" => {
                        if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                            text_parts.push(t);
                        }
                    }
                    "image_url" => images.push(openai_image_from_part(part)?),
                    other => {
                        return Err(ProxyError::UnsupportedContent(format!(
                            "content part type {:?} cannot be represented for this provider",
                            other
                        )));
                    }
                }
            }
            Ok((text_parts.join(" "), images))
        }
    }
}

// =============================================================================
// OpenAI → Ollama Conversion
// =============================================================================

/// Convert an OpenAI-format chat request to Ollama-native format.
///
/// Images ride along as base64 in the message's `images` array — Ollama's chat
/// API accepts them for vision models and ignores nothing silently: a part
/// this function cannot express returns `Err` instead of vanishing. Images in
/// tool messages are handled per `fallback` (placeholder inlined into the
/// text; promote has nothing to promote *into*, so it degrades to the same
/// placeholder), because Ollama's tool messages are plain text too.
pub fn convert_openai_to_ollama(
    req: &OpenAIChatRequest,
    fallback: ToolImageFallback,
) -> Result<OllamaChatRequest, ProxyError> {
    let mut messages = Vec::with_capacity(req.messages.len());
    for m in &req.messages {
        let (content, images) = message_text_and_images(m.content.as_ref())?;
        let mut message = OllamaMessage::text(m.role.clone(), content);
        if m.role == "tool" && !images.is_empty() {
            // Tool results are plain text here; images ride per the route's
            // fallback policy.
            match fallback {
                ToolImageFallback::Reject => {
                    return Err(ProxyError::UnsupportedContent(
                        "tool result carries image content; Ollama tool messages are text-only (set route tool_image_fallback to placeholder or prefer_promote to forward it)"
                            .to_string(),
                    ));
                }
                ToolImageFallback::Placeholder | ToolImageFallback::PreferPromote => {
                    for _ in &images {
                        tracing::info!(
                            tool_use_id = %m.tool_call_id.clone().unwrap_or_default(),
                            "tool message image(s) replaced with placeholder text (route tool_image_fallback)"
                        );
                    }
                    let mut lines = message.images.len();
                    let _ = &mut lines;
                    message.content = if message.content.is_empty() {
                        TOOL_IMAGE_PLACEHOLDER.repeat(images.len())
                    } else {
                        let mut c = message.content.clone();
                        for _ in &images {
                            c.push('\n');
                            c.push_str(TOOL_IMAGE_PLACEHOLDER);
                        }
                        c
                    };
                }
            }
        } else {
            message.images = images
                .into_iter()
                .map(|img| match img {
                    // Ollama reads images as base64 only. An http(s) URL would have
                    // to be fetched here — a proxy must not make outbound fetches
                    // the caller never asked for, so a plain URL is an explicit
                    // error instead.
                    VisionImage::Url(u) => Err(ProxyError::UnsupportedContent(format!(
                        "Ollama accepts only base64 images; cannot forward image URL {:.120}",
                        u
                    ))),
                    VisionImage::Base64 { data, .. } => Ok(data),
                })
                .collect::<Result<Vec<_>, _>>()?;
        }
        messages.push(message);
    }

    // Convert OpenAI tools to Ollama tools format
    let tools = req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .filter(|t| t.function.is_some())
            .map(|t| OllamaTool {
                type_: "function".to_string(),
                function: OllamaToolFunction {
                    name: t.function.as_ref().unwrap().name.clone(),
                    description: t.function.as_ref().unwrap().description.clone(),
                    parameters: t.function.as_ref().unwrap().parameters.clone(),
                },
            })
            .collect()
    });

    let options = OllamaOptions {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        num_predict: req.output_token_limit(),
        seed: req.seed,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        stop: req.stop.clone(),
    };

    Ok(OllamaChatRequest {
        model: req.model.clone(),
        messages,
        options: if options.is_empty() {
            None
        } else {
            Some(options)
        },
        stream: req.stream,
        tools,
    })
}

/// Convert an Ollama-native non-streaming response to OpenAI-format
pub fn convert_ollama_to_openai(resp: &OllamaChatResponse, model: &str) -> OpenAIChatResponse {
    let now = current_timestamp();

    OpenAIChatResponse {
        id: format!("ollama-{}", now),
        object: "chat.completion".to_string(),
        created: now,
        model: model.to_string(),
        choices: vec![OpenAIChoice {
            index: 0,
            message: Some(OpenAIMessage {
                role: resp.message.role.clone(),
                content: Some(MessageContent::String(resp.message.content.clone())),
                ..Default::default()
            }),
            delta: None,
            finish_reason: if resp.done {
                Some("stop".to_string())
            } else {
                None
            },
        }],
        usage: OpenAIUsage {
            prompt_tokens: resp.prompt_eval_count.unwrap_or(0),
            completion_tokens: resp.eval_count.unwrap_or(0),
            total_tokens: resp.prompt_eval_count.unwrap_or(0) + resp.eval_count.unwrap_or(0),
        },
    }
}

/// Convert an Ollama streaming chunk to OpenAI-format
pub fn convert_ollama_stream_chunk_to_openai(
    chunk: &OllamaStreamChunk,
    id: &str,
    created: u64,
    model: &str,
) -> OpenAIStreamChunk {
    let content = chunk.delta.as_ref().map(|d| d.content.clone());

    OpenAIStreamChunk {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![OpenAIStreamChoice {
            index: 0,
            delta: OpenAIDelta {
                role: if chunk.message.is_some() {
                    Some("assistant".to_string())
                } else {
                    None
                },
                content,
                ..Default::default()
            },
            finish_reason: if chunk.done {
                Some("stop".to_string())
            } else {
                None
            },
        }],
        usage: None,
    }
}

// =============================================================================
// OpenAI → Anthropic Conversion
// =============================================================================

/// Convert an OpenAI-format chat request to Anthropic-native format.
///
/// Images become Anthropic `image` blocks: base64 images are forwarded with
/// their media type, http(s) URLs cannot be represented in Anthropic's API
/// (it has no URL-image form) and are an explicit error. Text and images of
/// one message keep their relative order, which multi-modal prompts rely on.
/// Tool turns are translated too — assistant `tool_calls` become `tool_use`
/// blocks and `tool` role messages become `tool_result` blocks — because a
/// multi-turn tool conversation sent to an Anthropic upstream loses every
/// tool call otherwise: the upstream answers as if no tool had ever run.
///
/// Tool messages carrying images (from an OpenAI-style client, or lifted
/// through by an earlier conversion) are handled per `fallback`: rejected,
/// replaced by a placeholder line inside the `tool_result`, or promoted to a
/// user-carried `image` block right after the `tool_result` (Anthropic's only
/// legal home for them). Promoted images are always re-encoded as base64
/// blocks, so a URL that Anthropic cannot fetch is still a rejection.
pub fn convert_openai_to_anthropic(
    req: &OpenAIChatRequest,
    fallback: ToolImageFallback,
) -> Result<AnthropicChatRequest, ProxyError> {
    let mut system: Option<AnthropicSystemPrompt> = None;
    let mut messages: Vec<AnthropicMessage> = Vec::new();

    // Extract system message to top-level system field as required by Anthropic API
    for msg in &req.messages {
        if msg.role == "system" && system.is_none() {
            let (text, images) = message_text_and_images(msg.content.as_ref())?;
            if !images.is_empty() {
                return Err(ProxyError::UnsupportedContent(
                    "system message carries image content; Anthropic system prompts are text-only"
                        .to_string(),
                ));
            }
            // A system message that arrived as raw block parts — round-tripped
            // from an Anthropic client by the inbound direction, carrying
            // `cache_control` — is re-emitted as those exact blocks. Plain text
            // keeps the plain-string shape the API has always accepted.
            if let Some(MessageContent::Array(parts)) = msg.content.as_ref()
                && parts.iter().any(|p| p.get("cache_control").is_some())
            {
                system = Some(AnthropicSystemPrompt::Blocks(parts.clone()));
            } else {
                system = Some(AnthropicSystemPrompt::Text(text));
            }
        } else {
            let mut blocks: Vec<serde_json::Value> = Vec::new();

            // Assistant tool calls become `tool_use` blocks.
            if let Some(tool_calls) = &msg.tool_calls {
                for tc in tool_calls {
                    let function = tc.function.as_ref();
                    let name = function.and_then(|f| f.name.as_deref()).unwrap_or_default();
                    if name.is_empty() {
                        continue;
                    }
                    let arguments = function
                        .and_then(|f| f.arguments.as_deref())
                        .unwrap_or_default();
                    let input: serde_json::Value =
                        serde_json::from_str(arguments).unwrap_or_else(|_| serde_json::json!({}));
                    blocks.push(serde_json::json!({
                        "type": "tool_use",
                        "id": tc.id.clone().unwrap_or_else(|| {
                            format!("toolu_{}", current_timestamp())
                        }),
                        "name": name,
                        "input": input
                    }));
                }
            }

            if msg.role == "tool" {
                // A tool result follows its assistant tool_use; Anthropic wants
                // it as a user-carried `tool_result` block. Images have no
                // place inside `tool_result` content: they are rejected,
                // replaced by a placeholder line, or promoted to image blocks
                // in the same user message, per the route's
                // `tool_image_fallback`.
                let (text, images) = message_text_and_images(msg.content.as_ref())?;
                let tool_use_id = msg.tool_call_id.clone().unwrap_or_default();
                let mut promoted_blocks: Vec<serde_json::Value> = Vec::new();
                match fallback {
                    ToolImageFallback::Reject => {
                        if !images.is_empty() {
                            return Err(ProxyError::UnsupportedContent(
                                "tool result carries image content; Anthropic tool_result blocks are text-only (set route tool_image_fallback to placeholder or prefer_promote to forward it)"
                                    .to_string(),
                            ));
                        }
                        blocks.push(serde_json::json!({
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": text
                        }));
                    }
                    ToolImageFallback::Placeholder => {
                        if !images.is_empty() {
                            tracing::info!(
                                tool_use_id = %tool_use_id,
                                images = images.len(),
                                "tool message image(s) replaced with placeholder text (route tool_image_fallback: placeholder)"
                            );
                            let mut content_texts = Vec::with_capacity(images.len() + 1);
                            if !text.is_empty() {
                                content_texts
                                    .push(serde_json::json!({ "type": "text", "text": text }));
                            }
                            for _ in &images {
                                content_texts.push(serde_json::json!({
                                    "type": "text",
                                    "text": TOOL_IMAGE_PLACEHOLDER
                                }));
                            }
                            blocks.push(serde_json::json!({
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": content_texts
                            }));
                        } else {
                            blocks.push(serde_json::json!({
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": text
                            }));
                        }
                    }
                    ToolImageFallback::PreferPromote => {
                        blocks.push(serde_json::json!({
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": text
                        }));
                        for image in &images {
                            // The promoted `image` blocks ride the same user
                            // message right after the `tool_result` —
                            // Anthropic's legal shape for tool-produced
                            // images. A URL image has no representation on
                            // that wire: the promote policy's point is
                            // keeping the conversation alive, so it degrades
                            // to the placeholder instead of 422ing.
                            match anthropic_image_block(image) {
                                Ok(block) => promoted_blocks.push(block),
                                Err(_) => promoted_blocks.push(serde_json::json!({
                                    "type": "text",
                                    "text": TOOL_IMAGE_PLACEHOLDER
                                })),
                            }
                        }
                        blocks.extend(promoted_blocks);
                    }
                }
            } else {
                // A lift-marker user message (promoted tool_result images
                // preserved by the inbound conversion) merges into the
                // preceding user message that carries the `tool_result`:
                // Anthropic requires tool_result blocks to start the message
                // they sit in, and the images belong to that result.
                let is_lift_marker = msg.role == "user"
                    && msg.content.as_ref().is_some_and(|c| {
                        c.as_string()
                            .contains(crate::proxy::tool_image::LIFT_MARKER_PREFIX)
                    });
                if is_lift_marker {
                    let (text, images) = message_text_and_images(msg.content.as_ref())?;
                    let marker_text = text
                        .split(crate::proxy::tool_image::LIFT_MARKER_PREFIX)
                        .next()
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    if let Some(last) = messages.last_mut()
                        && last.role == "user"
                    {
                        let mut blocks = match std::mem::take(&mut last.content) {
                            AnthropicMessageContent::Blocks(blocks) => blocks,
                            AnthropicMessageContent::Text(s) => {
                                vec![serde_json::json!({ "type": "text", "text": s })]
                            }
                        };
                        if !marker_text.is_empty() {
                            blocks.push(serde_json::json!({
                                "type": "text",
                                "text": marker_text
                            }));
                        }
                        for image in images {
                            // Anthropic's wire cannot take URL images; under a
                            // degrading policy the image becomes the
                            // placeholder line (the lift's purpose — keeping
                            // the conversation alive — beats failing the whole
                            // request), while a `reject` route keeps the
                            // explicit error.
                            match anthropic_image_block(&image) {
                                Ok(block) => blocks.push(block),
                                Err(e) if fallback == ToolImageFallback::Reject => return Err(e),
                                Err(_) => blocks.push(serde_json::json!({
                                    "type": "text",
                                    "text": TOOL_IMAGE_PLACEHOLDER
                                })),
                            }
                        }
                        last.content = AnthropicMessageContent::Blocks(blocks);
                        continue;
                    }
                    // No preceding user message (defensive): degrade to a
                    // plain text note rather than an illegal shape.
                    blocks.push(serde_json::json!({
                        "type": "text",
                        "text": TOOL_IMAGE_PLACEHOLDER
                    }));
                    let content = AnthropicMessageContent::Blocks(blocks);
                    messages.push(AnthropicMessage {
                        role: msg.role.clone(),
                        content,
                    });
                    continue;
                }

                let (text, images) = message_text_and_images(msg.content.as_ref())?;
                if !text.is_empty() {
                    blocks.push(serde_json::json!({ "type": "text", "text": text }));
                }
                for image in images {
                    // Regular (non-tool) vision images keep the explicit
                    // error: §3.4's "refuse, don't silently drop" applies to
                    // what the user explicitly attached.
                    blocks.push(anthropic_image_block(&image)?);
                }
            }

            // Text-only messages keep the plain-string shape the API has always
            // accepted; only tool turns and images force the block-array form.
            let content = if blocks.len() == 1
                && blocks[0].get("type").and_then(|t| t.as_str()) == Some("text")
            {
                AnthropicMessageContent::Text(
                    blocks[0]
                        .get("text")
                        .and_then(|t| t.as_str())
                        .unwrap_or_default()
                        .to_string(),
                )
            } else if blocks.is_empty() {
                AnthropicMessageContent::Text(String::new())
            } else {
                AnthropicMessageContent::Blocks(blocks)
            };
            messages.push(AnthropicMessage {
                role: if msg.role == "tool" {
                    "user".to_string()
                } else {
                    msg.role.clone()
                },
                content,
            });
        }
    }

    // Anthropic requires max_tokens to be present, so default to 4096 if not specified
    let max_tokens = req.output_token_limit().unwrap_or(4096);

    // Convert OpenAI tools to Anthropic tools format
    let tools = req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .filter(|t| t.function.is_some())
            .map(|t| AnthropicTool {
                name: t.function.as_ref().unwrap().name.clone(),
                description: t.function.as_ref().unwrap().description.clone(),
                input_schema: t
                    .function
                    .as_ref()
                    .unwrap()
                    .parameters
                    .clone()
                    .unwrap_or(serde_json::json!({})),
            })
            .collect()
    });

    // OpenAI `tool_choice` -> Anthropic's differently-shaped object.
    let tool_choice = req.tool_choice.as_ref().and_then(|tc| match tc {
        OpenAIToolChoice::String(s) => match s.as_str() {
            "auto" => Some(AnthropicToolChoice::Auto),
            // OpenAI's "required" means "must call some tool"; Anthropic spells
            // that "any". "none" has no Anthropic equivalent, so it is dropped
            // (and reported by `dropped_params`).
            "required" => Some(AnthropicToolChoice::Any),
            _ => None,
        },
        OpenAIToolChoice::Object { function, .. } => Some(AnthropicToolChoice::Tool {
            name: function.name.clone(),
        }),
    });

    // `reasoning_effort` -> Anthropic extended thinking. The budgets are
    // Anthropic's documented minimums; a caller asking for more reasoning gets
    // a proportional budget rather than a silently ignored hint.
    let thinking = req.reasoning_effort.as_deref().and_then(|effort| {
        let budget = match effort {
            "low" => 2048,
            "medium" => 8192,
            "high" => 16384,
            _ => return None,
        };
        Some(AnthropicThinking {
            type_: "enabled".to_string(),
            budget_tokens: Some(budget),
        })
    });

    Ok(AnthropicChatRequest {
        model: req.model.clone(),
        messages,
        system,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens,
        stream: req.stream,
        stop_sequences: req.stop.clone(),
        tools,
        top_k: req.top_k,
        tool_choice,
        thinking,
        metadata: req.metadata.clone(),
    })
}

/// Render an image as an Anthropic `image` content block.
///
/// Anthropic's API has no way to reference an image by URL (files must be
/// uploaded through their Files API first), so a plain http(s) URL is an
/// explicit error rather than a silently dropped block.
fn anthropic_image_block(image: &VisionImage) -> Result<serde_json::Value, ProxyError> {
    match image {
        VisionImage::Base64 { media_type, data } => Ok(serde_json::json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": data
            }
        })),
        VisionImage::Url(url) => Err(ProxyError::UnsupportedContent(format!(
            "Anthropic accepts only base64 images; cannot forward image URL {:.120}",
            url
        ))),
    }
}

/// Convert an Anthropic-native non-streaming response to OpenAI-format
pub fn convert_anthropic_to_openai(
    resp: &AnthropicChatResponse,
    model: &str,
) -> OpenAIChatResponse {
    // Concatenate all text content blocks
    let content = resp
        .content
        .iter()
        .filter_map(|c| c.text.as_ref())
        .cloned()
        .collect::<Vec<_>>()
        .join("");

    let finish_reason = match resp.stop_reason.as_deref() {
        Some("end_turn") | Some("stop_sequence") => Some("stop".to_string()),
        Some("max_tokens") => Some("length".to_string()),
        Some(other) => Some(other.to_string()),
        None => None,
    };

    OpenAIChatResponse {
        id: resp.id.clone(),
        object: "chat.completion".to_string(),
        created: current_timestamp(),
        model: model.to_string(),
        choices: vec![OpenAIChoice {
            index: 0,
            message: Some(OpenAIMessage {
                role: "assistant".to_string(),
                content: Some(MessageContent::String(content)),
                ..Default::default()
            }),
            delta: None,
            finish_reason,
        }],
        usage: OpenAIUsage {
            prompt_tokens: resp.usage.input_tokens,
            completion_tokens: resp.usage.output_tokens,
            total_tokens: resp.usage.input_tokens + resp.usage.output_tokens,
        },
    }
}

/// Convert an Anthropic streaming chunk to OpenAI-format
/// Convert an Anthropic streaming chunk to OpenAI-format
///
/// Real Anthropic SSE frames only sometimes carry text: `content_block_delta`
/// frames carry the payload, `message_delta` the stop reason, and
/// `content_block_start` / `ping` / `content_block_stop` frames carry none.
/// Frames with nothing convertible yield an empty delta chunk instead of a
/// parse error, so a real Anthropic stream no longer has half its frames
/// discarded as unparseable.
pub fn convert_anthropic_stream_chunk_to_openai(
    chunk: &AnthropicStreamChunk,
    created: u64,
    model: &str,
) -> OpenAIStreamChunk {
    let text = chunk.delta.as_ref().and_then(|d| d.text.clone());
    let thinking = chunk.delta.as_ref().and_then(|d| d.thinking.clone());
    let stop_reason = chunk
        .delta
        .as_ref()
        .and_then(|d| d.stop_reason.as_deref())
        .or(chunk.stop_reason.as_deref());

    let finish_reason = match stop_reason {
        Some("end_turn") | Some("stop_sequence") => Some("stop".to_string()),
        Some("max_tokens") => Some("length".to_string()),
        Some(other) => Some(other.to_string()),
        None => None,
    };

    OpenAIStreamChunk {
        id: chunk.id.clone(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![OpenAIStreamChoice {
            index: 0,
            delta: OpenAIDelta {
                role: if text.is_some() {
                    Some("assistant".to_string())
                } else {
                    None
                },
                content: text,
                // Extended-thinking deltas surface as OpenAI reasoning deltas;
                // clients that ignore the field simply skip it.
                reasoning: thinking,
                ..Default::default()
            },
            finish_reason,
        }],
        usage: None,
    }
}

// =============================================================================
// OpenAI → Gemini Conversion
// =============================================================================

/// Convert an OpenAI-format chat request to Gemini-native format.
///
/// Images become Gemini parts: base64 images (`data:` URLs) map to
/// `inlineData`, http(s) URLs map to `fileData`. A `functionResponse` part is
/// single-part text, so image parts inside tool messages follow the route's
/// fallback: rejected (the default) or replaced by a visible placeholder —
/// promotion has no valid home there without breaking the function
/// call/response pairing, so `prefer_promote` degrades to the placeholder.
pub fn convert_openai_to_gemini(
    req: &OpenAIChatRequest,
    fallback: ToolImageFallback,
) -> Result<GeminiChatRequest, ProxyError> {
    let mut contents = Vec::with_capacity(req.messages.len());
    for m in &req.messages {
        if m.role == "tool" {
            // Tool results must be a single functionResponse part; images have
            // no representation there and follow the route's fallback policy.
            let (text, images) = message_text_and_images(m.content.as_ref())?;
            let mut response_text = text;
            if !images.is_empty() {
                match fallback {
                    ToolImageFallback::Reject => {
                        return Err(ProxyError::UnsupportedContent(
                            "tool result carries image content; Gemini functionResponse parts are text-only (set route tool_image_fallback to placeholder or prefer_promote to forward it)"
                                .to_string(),
                        ));
                    }
                    ToolImageFallback::Placeholder | ToolImageFallback::PreferPromote => {
                        // functionResponse is single-part text; promotion has
                        // no valid home here (an image would have to leave the
                        // function call/response pairing), so promote degrades
                        // to the same visible placeholder.
                        for _ in &images {
                            tracing::info!(
                                tool_use_id = %m.tool_call_id.clone().unwrap_or_default(),
                                "tool message image(s) replaced with placeholder text (route tool_image_fallback)"
                            );
                        }
                        for _ in &images {
                            if !response_text.is_empty() {
                                response_text.push('\n');
                            }
                            response_text.push_str(TOOL_IMAGE_PLACEHOLDER);
                        }
                    }
                }
            }
            contents.push(GeminiContent {
                role: "model".to_string(),
                parts: vec![GeminiPart {
                    function_response: Some(GeminiFunctionResponse {
                        name: m.name.clone().unwrap_or_default(),
                        response: response_text,
                    }),
                    ..Default::default()
                }],
            });
            continue;
        }

        let (text, images) = message_text_and_images(m.content.as_ref())?;
        let mut parts: Vec<GeminiPart> = Vec::new();
        if !text.is_empty() {
            parts.push(GeminiPart {
                text: Some(text),
                ..Default::default()
            });
        }
        for image in images {
            parts.push(gemini_image_part(&image)?);
        }
        if parts.is_empty() {
            parts.push(GeminiPart {
                text: Some(String::new()),
                ..Default::default()
            });
        }

        contents.push(GeminiContent {
            // Gemini uses "model" instead of "assistant"
            role: if m.role == "assistant" {
                "model".to_string()
            } else {
                m.role.clone()
            },
            parts,
        });
    }

    // Build the config first and keep it only when it carries something: an
    // emptiness check per field would silently drop any field added later (a
    // `top_k`-only request used to lose the whole block that way).
    let generation_config = {
        let config = GeminiGenerationConfig {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            max_output_tokens: req.output_token_limit(),
            stop_sequences: req.stop.clone(),
            candidate_count: req.n,
            seed: req.seed,
        };
        if config == GeminiGenerationConfig::default() {
            None
        } else {
            Some(config)
        }
    };

    // Convert OpenAI tools to Gemini tools format
    let tools = req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .filter(|t| t.function.is_some())
            .map(|t| GeminiTool {
                function_declarations: vec![GeminiFunctionDeclaration {
                    name: t.function.as_ref().unwrap().name.clone(),
                    description: t.function.as_ref().unwrap().description.clone(),
                    parameters: t.function.as_ref().unwrap().parameters.clone(),
                }],
            })
            .collect()
    });

    Ok(GeminiChatRequest {
        contents,
        generation_config,
        tools,
    })
}

/// Render an image as a Gemini part.
///
/// `data:` URLs become `inlineData` (base64 + MIME); http(s) URLs become
/// `fileData`, which the Gemini API fetches itself.
fn gemini_image_part(image: &VisionImage) -> Result<GeminiPart, ProxyError> {
    match image {
        VisionImage::Base64 { media_type, data } => Ok(GeminiPart {
            inline_data: Some(GeminiInlineData {
                mime_type: media_type.clone(),
                data: data.clone(),
            }),
            ..Default::default()
        }),
        VisionImage::Url(url) => Ok(GeminiPart {
            file_data: Some(GeminiFileData {
                file_uri: url.clone(),
                mime_type: None,
            }),
            ..Default::default()
        }),
    }
}

/// Convert a Gemini-native non-streaming response to OpenAI-format
pub fn convert_gemini_to_openai(
    resp: &GeminiChatResponse,
    model: &str,
    created: u64,
) -> OpenAIChatResponse {
    let now = if created == 0 {
        current_timestamp()
    } else {
        created
    };
    let id = format!("gemini-{}", now);

    let choices = resp
        .candidates
        .iter()
        .enumerate()
        .map(|(idx, candidate)| {
            // Concatenate all text parts
            let content = candidate
                .content
                .parts
                .iter()
                .filter_map(|p| p.text.as_ref())
                .cloned()
                .collect::<Vec<_>>()
                .join("");

            let finish_reason = match candidate.finish_reason.as_deref() {
                Some("STOP") => Some("stop".to_string()),
                Some("MAX_TOKENS") => Some("length".to_string()),
                Some(other) => Some(other.to_string().to_lowercase()),
                None => None,
            };

            OpenAIChoice {
                index: idx as u32,
                message: Some(OpenAIMessage {
                    role: "assistant".to_string(),
                    content: Some(MessageContent::String(content)),
                    ..Default::default()
                }),
                delta: None,
                finish_reason,
            }
        })
        .collect();

    let usage = match resp.usage_metadata.as_ref() {
        Some(meta) => OpenAIUsage {
            prompt_tokens: meta.prompt_token_count,
            completion_tokens: meta.candidates_token_count,
            total_tokens: meta.total_token_count,
        },
        None => OpenAIUsage::default(),
    };

    OpenAIChatResponse {
        id,
        object: "chat.completion".to_string(),
        created: now,
        model: model.to_string(),
        choices,
        usage,
    }
}

/// Convert a Gemini streaming chunk to OpenAI-format
pub fn convert_gemini_stream_chunk_to_openai(
    chunk: &GeminiStreamChunk,
    id: &str,
    created: u64,
    model: &str,
) -> OpenAIStreamChunk {
    let choices = chunk
        .candidates
        .iter()
        .enumerate()
        .map(|(idx, candidate)| {
            let content = candidate
                .content
                .parts
                .iter()
                .filter_map(|p| p.text.as_ref())
                .cloned()
                .collect::<Vec<_>>()
                .join("");

            let finish_reason = match candidate.finish_reason.as_deref() {
                Some("STOP") => Some("stop".to_string()),
                Some("MAX_TOKENS") => Some("length".to_string()),
                Some(other) => Some(other.to_string().to_lowercase()),
                None => None,
            };

            OpenAIStreamChoice {
                index: idx as u32,
                delta: OpenAIDelta {
                    role: if !content.is_empty() {
                        Some("assistant".to_string())
                    } else {
                        None
                    },
                    content: if content.is_empty() {
                        None
                    } else {
                        Some(content)
                    },
                    ..Default::default()
                },
                finish_reason,
            }
        })
        .collect();

    OpenAIStreamChunk {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices,
        usage: None,
    }
}

// =============================================================================
// Helper Functions
// =============================================================================

/// Get current timestamp in seconds since UNIX epoch
fn current_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// =============================================================================
// OpenAI Responses API ↔ Chat Completions Conversion
// =============================================================================

/// Convert a Responses API request to Chat Completions API request
pub fn convert_responses_to_chat(req: &ResponsesRequest) -> OpenAIChatRequest {
    let mut messages = Vec::new();

    // Add instructions as system message first
    if let Some(instructions) = &req.instructions {
        messages.push(OpenAIMessage {
            role: "system".to_string(),
            content: Some(MessageContent::String(instructions.clone())),
            ..Default::default()
        });
    }

    // Convert input to messages
    match &req.input {
        Some(ResponseInput::String(s)) => messages.push(OpenAIMessage {
            role: "user".to_string(),
            content: Some(MessageContent::String(s.clone())),
            ..Default::default()
        }),
        Some(ResponseInput::Messages(msgs)) => {
            messages.extend(msgs.clone());
        }
        Some(ResponseInput::Raw(value)) => {
            // Try to parse raw JSON as an array of messages
            if let Some(arr) = value.as_array() {
                let parsed_messages: Vec<OpenAIMessage> = arr
                    .iter()
                    .map(|v| {
                        // Try to deserialize each item as OpenAIMessage
                        serde_json::from_value(v.clone()).unwrap_or_else(|_| {
                            // Fallback: create a simple user message
                            OpenAIMessage {
                                role: "user".to_string(),
                                content: Some(MessageContent::String(v.to_string())),
                                ..Default::default()
                            }
                        })
                    })
                    .collect();
                messages.extend(parsed_messages);
            } else {
                // Not an array - create a single message with string representation
                messages.push(OpenAIMessage {
                    role: "user".to_string(),
                    content: Some(MessageContent::String(value.to_string())),
                    ..Default::default()
                });
            }
        }
        None => {}
    };

    // Normalize Responses-API content parts into Chat Completions parts:
    // `input_text` becomes `text`, and `input_image` parts (the Responses API's
    // image shape) become `image_url` parts. The array is kept structured —
    // flattening it to a string used to drop images on this path.
    let messages: Vec<OpenAIMessage> = messages
        .into_iter()
        .map(|mut msg| {
            if let Some(MessageContent::Array(parts)) = &msg.content {
                let normalized: Vec<serde_json::Value> = parts
                    .iter()
                    .map(|part| {
                        match part.get("type").and_then(|t| t.as_str()) {
                            Some("input_text") => serde_json::json!({
                                "type": "text",
                                "text": part.get("text").cloned().unwrap_or(serde_json::Value::Null)
                            }),
                            Some("input_image") => {
                                // Responses API image part → Chat Completions
                                // image part, keeping URL and detail fields.
                                let url = part
                                    .pointer("/image_url")
                                    .and_then(|u| u.as_str())
                                    .unwrap_or_default();
                                let mut out = serde_json::json!({
                                    "type": "image_url",
                                    "image_url": { "url": url }
                                });
                                if let Some(detail) = part.get("detail") {
                                    out["image_url"]["detail"] = detail.clone();
                                }
                                out
                            }
                            _ => part.clone(),
                        }
                    })
                    .collect();
                msg.content = Some(MessageContent::Array(normalized));
            }
            msg
        })
        .collect();

    // Filter out tools without function field and ensure parameters has type: "object"
    let tools = req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .filter(|t| t.function.is_some())
            .map(|t| {
                let mut tool = t.clone();
                if let Some(ref mut function) = tool.function
                    && let Some(ref mut params) = function.parameters
                    && params.is_object()
                    && !params.as_object().unwrap().contains_key("type")
                    && let Some(obj) = params.as_object_mut()
                {
                    obj.insert(
                        "type".to_string(),
                        serde_json::Value::String("object".to_string()),
                    );
                }
                tool
            })
            .collect()
    });

    // Convert text.format to response_format
    let response_format = req.text.as_ref().and_then(|t| t.format.clone());

    // Extract reasoning_effort from reasoning
    let reasoning_effort = req.reasoning.as_ref().and_then(|r| r.effort.clone());

    OpenAIChatRequest {
        model: req.model.clone(),
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_completion_tokens: req.max_output_tokens,
        stream: req.stream,
        tools,
        tool_choice: req.tool_choice.clone(),
        response_format,
        reasoning_effort,
        ..Default::default()
    }
}

/// Convert a Chat Completions response to Responses API format
pub fn convert_chat_to_responses(resp: &OpenAIChatResponse, created_at: i64) -> ResponsesResponse {
    // Extract message content from first choice
    let (content_text, finish_reason) = resp
        .choices
        .first()
        .map(|choice| {
            let text = choice
                .message
                .as_ref()
                .and_then(|m| m.content.clone())
                .unwrap_or_default();
            (text, choice.finish_reason.clone())
        })
        .unwrap_or_default();

    // Determine status based on finish_reason
    let status = match finish_reason.as_deref() {
        Some("stop") | Some("length") | Some("tool_calls") => "completed",
        _ => "completed",
    };

    // Convert usage
    let usage = ResponseUsage {
        input_tokens: resp.usage.prompt_tokens,
        input_tokens_details: None,
        output_tokens: resp.usage.completion_tokens,
        output_tokens_details: None,
        total_tokens: resp.usage.total_tokens,
    };

    ResponsesResponse {
        id: resp.id.clone(),
        object: "response".to_string(),
        created_at,
        model: resp.model.clone(),
        error: None,
        incomplete_details: None,
        instructions: None,
        metadata: None,
        output: vec![ResponseOutputItem {
            output_type: "message".to_string(),
            id: Some("msg_0".to_string()),
            status: Some("completed".to_string()),
            role: Some("assistant".to_string()),
            content: Some(vec![ResponseContentPart {
                content_type: "output_text".to_string(),
                text: Some(content_text.as_string()),
                annotations: None,
            }]),
        }],
        parallel_tool_calls: None,
        temperature: None,
        tool_choice: None,
        tools: None,
        top_p: None,
        max_output_tokens: None,
        previous_response_id: None,
        reasoning: None,
        status: status.to_string(),
        text: None,
        truncation: None,
        usage: Some(usage),
        user: None,
        store: None,
    }
}

/// Convert streaming Chat Completions chunk to Responses API format
/// Returns the event type and JSON data
pub fn convert_chat_stream_chunk_to_responses(
    chunk: &OpenAIStreamChunk,
    response_id: &str,
    created_at: i64,
) -> Vec<(String, serde_json::Value)> {
    let mut events = Vec::new();
    let item_id_prefix = &response_id[0..std::cmp::min(8, response_id.len())];

    for choice in &chunk.choices {
        // Handle text content delta
        if let Some(ref content) = choice.delta.content
            && !content.is_empty()
        {
            let delta_event = serde_json::json!({
                "type": "response.output_text.delta",
                "item_id": format!("item_{}", item_id_prefix),
                "output_index": 0,
                "content_index": 0,
                "delta": content,
                "created_at": created_at
            });
            events.push(("response.output_text.delta".to_string(), delta_event));
        }

        // Handle tool calls delta
        if let Some(ref tool_calls) = choice.delta.tool_calls {
            tracing::debug!(
                "convert_chat_stream_chunk_to_responses: processing {} tool_calls, chunk_id={}",
                tool_calls.len(),
                chunk.id
            );
            for tool_call in tool_calls {
                let call_index = tool_call.index.unwrap_or(0);
                let output_index = call_index + 1; // +1 because text is index 0
                let func_item_id = format!("func_{}_{}", item_id_prefix, output_index);
                let call_id = tool_call
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("call_{}", item_id_prefix));

                tracing::debug!(
                    "convert_chat_stream_chunk_to_responses: tool_call call_index={}, func_item_id={}, call_id={}",
                    call_index,
                    func_item_id,
                    call_id
                );

                if let Some(ref function) = tool_call.function {
                    // Send initial function_call event if function name is present
                    if let Some(ref name) = function.name {
                        tracing::debug!(
                            "convert_chat_stream_chunk_to_responses: emitting response.function_call event, name={}",
                            name
                        );
                        let func_event = serde_json::json!({
                            "type": "response.function_call",
                            "output_index": output_index,
                            "item": {
                                "id": func_item_id,
                                "type": "function_call",
                                "name": name,
                                "call_id": call_id,
                                "arguments": ""
                            },
                            "created_at": created_at
                        });
                        events.push(("response.function_call".to_string(), func_event));
                    }

                    // Send function call arguments delta
                    if let Some(ref args) = function.arguments
                        && !args.is_empty()
                    {
                        tracing::debug!(
                            "convert_chat_stream_chunk_to_responses: emitting response.function_call_arguments.delta event, args_len={}",
                            args.len()
                        );
                        let delta_event = serde_json::json!({
                            "type": "response.function_call_arguments.delta",
                            "item_id": func_item_id,
                            "output_index": output_index,
                            "delta": args,
                            "created_at": created_at
                        });
                        events.push((
                            "response.function_call_arguments.delta".to_string(),
                            delta_event,
                        ));
                    }
                }
            }
        }
    }

    if !events.is_empty() {
        tracing::debug!(
            "convert_chat_stream_chunk_to_responses: returning {} events for chunk_id={}",
            events.len(),
            chunk.id
        );
    }

    events
}

/// Create initial response.created event for streaming
pub fn create_response_created_event(
    id: &str,
    model: &str,
    created_at: i64,
) -> (String, serde_json::Value) {
    let event = serde_json::json!({
        "type": "response.created",
        "response": {
            "id": id,
            "object": "response",
            "created_at": created_at,
            "model": model,
            "status": "in_progress",
            "output": [],
            "usage": {}
        }
    });
    ("response.created".to_string(), event)
}

/// Create response.output_item.done event
pub fn create_response_output_item_done_event(
    id: &str,
    created_at: i64,
) -> (String, serde_json::Value) {
    let event = serde_json::json!({
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "id": id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": []
        },
        "created_at": created_at
    });
    ("response.output_item.done".to_string(), event)
}

/// Format a Responses API event as SSE line
pub fn format_responses_sse_event(event_type: &str, data: &serde_json::Value) -> String {
    format!(
        "event: {}\ndata: {}\n\n",
        event_type,
        serde_json::to_string(data).unwrap()
    )
}

/// Format the final [DONE] SSE line
pub fn format_responses_sse_done() -> String {
    "data: [DONE]\n\n".to_string()
}

// =============================================================================
// Inbound Anthropic Messages API ↔ OpenAI Chat Completions
// =============================================================================

/// Convert an inbound Anthropic Messages API request (sent by Anthropic SDK
/// clients) into the internal OpenAI-format request.
///
/// `image` blocks are translated into OpenAI `image_url` parts (base64
/// sources become data URLs), so a vision-capable upstream receives the same
/// picture the client sent. Images inside `tool_result` blocks are preserved
/// as a *lift*: a user message carrying `image_url` parts is inserted right
/// after the tool message (the OpenAI convention for tool-produced images),
/// tagged with a traceable marker. Only the route's explicit `reject`
/// (or the default, which is `reject`) refuses here with 422; the degrading
/// rewrite — placeholder text, folded lifts — happens per upstream attempt in
/// `proxy::tool_image`, so failover candidates with different capabilities
/// each get the request in the shape they can actually express.
pub fn convert_anthropic_messages_to_chat(
    req: &AnthropicMessagesRequest,
    fallback: ToolImageFallback,
) -> Result<OpenAIChatRequest, ProxyError> {
    let mut messages: Vec<OpenAIMessage> = Vec::new();
    // Images lifted out of `tool_result` blocks under `PreferPromote`, waiting
    // to ride the user message that must follow their tool message.
    let mut promoted: Vec<VisionImage> = Vec::new();
    // `thinking` blocks (an assistant turn replayed with its reasoning) and the
    // top-level `thinking` config both feed the same signal: the request wants
    // reasoning. The exact budget cannot survive the OpenAI-shaped intermediate
    // format, so it quantizes up to an effort tier at the end of this function.
    let mut thinking_seen = false;

    if let Some(system) = &req.system {
        let text = system.as_text();
        // Block-form system prompts often carry `cache_control` annotations,
        // which only an Anthropic upstream can honour. Keep those blocks raw in
        // the system message so the outbound Anthropic direction re-emits them
        // verbatim; everything else flattens to text as before.
        let keep_blocks = match system {
            AnthropicSystemPrompt::Blocks(blocks)
                if blocks.iter().any(|b| b.get("cache_control").is_some()) =>
            {
                Some(blocks.clone())
            }
            _ => None,
        };
        match keep_blocks {
            Some(blocks) => messages.push(OpenAIMessage {
                role: "system".to_string(),
                content: Some(MessageContent::Array(blocks)),
                ..Default::default()
            }),
            None => {
                if !text.trim().is_empty() {
                    messages.push(OpenAIMessage {
                        role: "system".to_string(),
                        content: Some(MessageContent::String(text)),
                        ..Default::default()
                    });
                }
            }
        }
    }

    if let Some(cfg) = &req.thinking
        && cfg.type_ == "enabled"
    {
        thinking_seen = true;
        // `type: disabled` (or an unknown variant) simply leaves the flag off.
    }

    for msg in &req.messages {
        match &msg.content {
            AnthropicInputContent::Text(text) => messages.push(OpenAIMessage {
                role: msg.role.clone(),
                content: Some(MessageContent::String(text.clone())),
                ..Default::default()
            }),
            AnthropicInputContent::Blocks(blocks) => {
                let mut text_parts: Vec<String> = Vec::new();
                let mut tool_calls: Vec<OpenAIToolCall> = Vec::new();
                let mut image_parts: Vec<serde_json::Value> = Vec::new();

                for block in blocks {
                    match block.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(|t| t.as_str()) {
                                text_parts.push(t.to_string());
                            }
                        }
                        "thinking" => {
                            // The budget itself has no OpenAI equivalent (the
                            // internal format carries only an effort tier);
                            // remember that the client asked for thinking.
                            thinking_seen = true;
                        }
                        "tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default()
                                .to_string();
                            let name = block
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default()
                                .to_string();
                            let input = block
                                .get("input")
                                .cloned()
                                .unwrap_or_else(|| serde_json::json!({}));
                            tool_calls.push(OpenAIToolCall {
                                index: Some(tool_calls.len() as u32),
                                id: Some(id),
                                r#type: Some("function".to_string()),
                                function: Some(OpenAIToolCallFunction {
                                    name: Some(name),
                                    arguments: Some(input.to_string()),
                                }),
                            });
                        }
                        "image" => {
                            // Translate to the OpenAI part shape now, so the
                            // rest of the pipeline treats this like any other
                            // vision request. Base64 sources become data URLs;
                            // URL sources are kept verbatim.
                            let image = anthropic_image_from_block(block)?;
                            let url = match image {
                                VisionImage::Base64 { media_type, data } => {
                                    format!("data:{};base64,{}", media_type, data)
                                }
                                VisionImage::Url(url) => url,
                            };
                            image_parts.push(serde_json::json!({
                                "type": "image_url",
                                "image_url": { "url": url }
                            }));
                        }
                        "tool_result" => {
                            // Tool results are separate OpenAI "tool"
                            // messages. Nested images are preserved as lift
                            // candidates here: which route policy applies is
                            // re-decided per upstream attempt (failover can
                            // move the request to a vision-capable
                            // candidate), so this conversion keeps the
                            // request faithful and only `reject` refuses
                            // outright. The per-attempt pass
                            // (`proxy::tool_image`) inlines the placeholder
                            // or demotes lifts for upstreams that cannot
                            // carry them.
                            let tool_use_id = block
                                .get("tool_use_id")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default()
                                .to_string();
                            let result_text = match block.get("content") {
                                Some(serde_json::Value::String(s)) => s.clone(),
                                Some(serde_json::Value::Array(arr)) => {
                                    let mut tool_images: Vec<VisionImage> = Vec::new();
                                    let mut tool_texts: Vec<String> = Vec::new();
                                    for part in arr {
                                        match part.get("type").and_then(|t| t.as_str()) {
                                            Some("image") => {
                                                let image = anthropic_image_from_block(part)?;
                                                match fallback {
                                                    ToolImageFallback::Reject => {
                                                        return Err(ProxyError::UnsupportedContent(
                                                            "tool_result carries an image; OpenAI tool messages cannot express it (set route tool_image_fallback to placeholder or prefer_promote to forward it instead)"
                                                                .to_string(),
                                                        ));
                                                    }
                                                    ToolImageFallback::Placeholder
                                                    | ToolImageFallback::PreferPromote => {
                                                        // Keep the image: the
                                                        // per-attempt pass
                                                        // decides between
                                                        // placeholder and
                                                        // promotion per
                                                        // upstream.
                                                        tool_images.push(image);
                                                    }
                                                }
                                            }
                                            _ => {
                                                if let Some(t) =
                                                    part.get("text").and_then(|t| t.as_str())
                                                {
                                                    tool_texts.push(t.to_string());
                                                }
                                            }
                                        }
                                    }
                                    promoted.extend(tool_images);
                                    tool_texts.join("\n")
                                }
                                Some(other) => other.to_string(),
                                None => String::new(),
                            };
                            messages.push(OpenAIMessage {
                                role: "tool".to_string(),
                                content: Some(MessageContent::String(result_text)),
                                tool_call_id: Some(tool_use_id.clone()),
                                ..Default::default()
                            });
                            if !promoted.is_empty() {
                                // The user message carrying the lifted images
                                // must come *after* the tool message it
                                // belongs to, and before whatever turn the
                                // client sent next. The trailing marker text
                                // makes the lift identifiable downstream (the
                                // per-attempt pass folds it back into the
                                // tool message when the upstream cannot
                                // express images).
                                let mut parts: Vec<serde_json::Value> = promoted
                                    .drain(..)
                                    .map(|image| {
                                        let url = match image {
                                            VisionImage::Base64 { media_type, data } => {
                                                format!("data:{};base64,{}", media_type, data)
                                            }
                                            VisionImage::Url(url) => url,
                                        };
                                        serde_json::json!({
                                            "type": "image_url",
                                            "image_url": { "url": url }
                                        })
                                    })
                                    .collect();
                                parts.push(serde_json::json!({
                                    "type": "text",
                                    "text": crate::proxy::tool_image::tool_image_lift_marker(
                                        &tool_use_id
                                    )
                                }));
                                messages.push(OpenAIMessage {
                                    role: "user".to_string(),
                                    content: Some(MessageContent::Array(parts)),
                                    ..Default::default()
                                });
                            }
                        }
                        other => {
                            tracing::debug!(
                                block_type = other,
                                "Ignoring unsupported Anthropic content block on inbound request"
                            );
                        }
                    }
                }

                if text_parts.is_empty() && tool_calls.is_empty() && image_parts.is_empty() {
                    continue;
                }

                // Text first, then images, preserving the client's reading order
                // when the request interleaved them.
                let mut parts: Vec<serde_json::Value> = text_parts
                    .into_iter()
                    .map(|t| serde_json::json!({ "type": "text", "text": t }))
                    .collect();
                parts.extend(image_parts);

                messages.push(OpenAIMessage {
                    role: msg.role.clone(),
                    content: if parts.is_empty() {
                        None
                    } else {
                        Some(MessageContent::Array(parts))
                    },
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                    ..Default::default()
                });
            }
        }
    }

    let tools = req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .map(|t| OpenAITool {
                id: None,
                r#type: "function".to_string(),
                function: Some(OpenAIToolFunction {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters: Some(
                        t.input_schema
                            .clone()
                            .unwrap_or_else(|| serde_json::json!({"type": "object"})),
                    ),
                    strict: None,
                }),
            })
            .collect::<Vec<_>>()
    });

    let tool_choice = req.tool_choice.as_ref().and_then(|tc| {
        if let Some(s) = tc.as_str() {
            match s {
                "auto" => Some(OpenAIToolChoice::String("auto".to_string())),
                "any" => Some(OpenAIToolChoice::String("required".to_string())),
                "none" => Some(OpenAIToolChoice::String("none".to_string())),
                _ => None,
            }
        } else if let Some(name) = tc.get("name").and_then(|n| n.as_str()) {
            Some(OpenAIToolChoice::Object {
                type_: "function".to_string(),
                function: OpenAIToolChoiceFunction {
                    name: name.to_string(),
                },
            })
        } else {
            // Object form `{"type": "any" | "auto" | "none"}`: the type field
            // carries the whole meaning; `tool` was handled by the name branch
            // above.
            match tc.get("type").and_then(|t| t.as_str()) {
                Some("any") => Some(OpenAIToolChoice::String("required".to_string())),
                Some("auto") => Some(OpenAIToolChoice::String("auto".to_string())),
                Some("none") => Some(OpenAIToolChoice::String("none".to_string())),
                _ => None,
            }
        }
    });

    let reasoning_effort = if thinking_seen {
        // Anthropic's smallest documented budget sits above what every current
        // reasoning upstream treats as "low"; ask for medium so the reasoning
        // upstream actually thinks instead of no-oping the hint.
        Some("medium".to_string())
    } else {
        None
    };

    Ok(OpenAIChatRequest {
        model: req.model.clone(),
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_tokens,
        stream: req.stream,
        stop: req.stop_sequences.clone(),
        tools,
        tool_choice,
        top_k: req.top_k,
        reasoning_effort,
        metadata: req.metadata.clone(),
        ..Default::default()
    })
}

/// Map an OpenAI finish_reason to an Anthropic stop_reason
pub fn map_finish_reason_to_stop_reason(finish_reason: Option<&str>) -> String {
    match finish_reason {
        Some("length") => "max_tokens".to_string(),
        Some("tool_calls") | Some("function_call") => "tool_use".to_string(),
        Some("stop_sequence") => "stop_sequence".to_string(),
        _ => "end_turn".to_string(),
    }
}

/// Convert an OpenAI-format chat response into an Anthropic Messages API response
pub fn convert_chat_to_anthropic_messages(resp: &OpenAIChatResponse) -> AnthropicMessagesResponse {
    let choice = resp.choices.first();
    let message = choice.and_then(|c| c.message.as_ref());

    let mut content: Vec<AnthropicOutputBlock> = Vec::new();

    let text = message
        .and_then(|m| m.content.as_ref())
        .map(|c| c.as_string())
        .unwrap_or_default();
    if !text.is_empty() {
        content.push(AnthropicOutputBlock::Text { text });
    }

    if let Some(tool_calls) = message.and_then(|m| m.tool_calls.as_ref()) {
        for tc in tool_calls {
            let name = tc
                .function
                .as_ref()
                .and_then(|f| f.name.clone())
                .unwrap_or_default();
            let arguments = tc
                .function
                .as_ref()
                .and_then(|f| f.arguments.clone())
                .unwrap_or_default();
            let input = serde_json::from_str::<serde_json::Value>(&arguments)
                .unwrap_or_else(|_| serde_json::json!({}));
            content.push(AnthropicOutputBlock::ToolUse {
                id: tc
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("toolu_{}", current_timestamp())),
                name,
                input,
            });
        }
    }

    if content.is_empty() {
        content.push(AnthropicOutputBlock::Text {
            text: String::new(),
        });
    }

    AnthropicMessagesResponse {
        id: resp.id.clone(),
        object_type: "message".to_string(),
        role: "assistant".to_string(),
        model: resp.model.clone(),
        content,
        stop_reason: Some(map_finish_reason_to_stop_reason(
            choice.and_then(|c| c.finish_reason.as_deref()),
        )),
        stop_sequence: None,
        usage: AnthropicUsage {
            input_tokens: resp.usage.prompt_tokens,
            output_tokens: resp.usage.completion_tokens,
        },
    }
}
