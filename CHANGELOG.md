# Changelog

All notable changes to Lumina-Proxy are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Default change: tool-result images are promoted instead of refused
  (breaking).** Claude Code sends images returned by tools (screenshots,
  `Read` on images, MCP tools) back embedded in `tool_result` blocks on the
  next `/v1/messages` request; the proxy used to refuse the whole
  conversation with a 422. The default is now `tool_image_fallback:
  "prefer_promote"`: the image is lifted into a user message right after the
  tool message, so a vision-capable upstream receives the real picture.
  Routes gain a `vision` declaration for the model behind them:
  `vision: false` (text-only models) degrades the image to a visible
  placeholder on the first request — no trial and error, no fragile
  error-driven learning. Undeclared `vision` is judged statically from the
  provider's wire shape (promoted on passthrough and Anthropic — as `image`
  blocks beside the `tool_result`; degraded to the placeholder on Gemini
  `functionResponse` and Ollama tool messages, which have no valid home for
  a promoted image). A URL image an Anthropic upstream cannot represent
  degrades to the placeholder as well. `tool_image_fallback: "placeholder"`
  and `"reject"` (the historical 422, now an explicit spelling) remain
  available. Degradation is always observable — an info log with route /
  tool-use id / image count plus an `X-Lumina-Dropped-Params` response entry
  (`tool_result.image->placeholder` or `tool_result.image->user`) — never a
  silent drop. The policy applies per upstream attempt: on failover each
  candidate re-judges by its own route config. Explicitly attached
  (non-tool) images keep the explicit refusal when the upstream cannot take
  them.

- **Per-route `reasoning_effort_override`: a map for effort dialects.**
  Reasoning gateways disagree on the `reasoning_effort` vocabulary — OpenAI's
  official tiers are `low/medium/high`, but the DeepSeek V4.1 gateway only
  accepts `low/high/xhigh/max` and 400s on `medium`, which is exactly what
  `/v1/messages` sends for every Claude Code thinking request. A route can now
  carry a rewrite map (`reasoning_effort_override: { medium: "high" }`);
  listed values are replaced before the request is serialized, unlisted values
  pass through untouched, and requests without the field are never injected
  with one. The map is applied once on the internal request, so it covers
  streaming, non-streaming, the provider conversions and the native Responses
  passthrough, and it follows each failover candidate's own map. Keys/values
  are free-form strings — no tier whitelist, since the valid set is an
  upstream dialect.

- **Distribution: multi-arch Docker images, ARM Linux install, hardened
  systemd units, `--check` self-test.** Docker images are now published to
  `ghcr.io/dovics/lumina-proxy` (amd64 + arm64, one manifest) on every
  `main` push and version tag — previously CI only built the image and
  pushed nothing; `docker pull` now works and the runtime stage lost the
  unused `openssl-dev` build path (TLS is rustls everywhere). The Docker
  build also no longer fails on the dashboard asset: `include_str!`d files
  are copied into the build context (`assets/stats_dashboard.html`). ARM
  Linux (Raspberry Pi / ARM cloud hosts) gets a first-class release
  artifact: `lumina-linux-aarch64.tar.gz` (no-tray build, cross-compiled on
  CI, smoke-run under QEMU), and `install.sh` fetches it automatically on
  aarch64 hosts instead of dying. The installer can now self-check before
  installing (`bash -s --check`: prerequisites, artifact download, binary
  execution, config-parse smoke — no system changes). Generated systemd
  units gain `RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX`,
  `PrivateTmp=true` and `MemoryMax=2G` hardening suggestions.
  `config.yaml.local.example` gives Docker Compose users a
  copy-and-fill config (`*.local` is already gitignored). (ROADMAP §5)

- **Statistics dashboard: `GET /stats` + `GET /v1/admin/stats` + `GET /healthz`
  and an in-flight gauge.** Observing the proxy no longer means `curl` + `jq`
  over `stats.jsonl`. `/v1/admin/stats` is the JSON aggregation API — since-
  process-start rows per `model + provider + upstream` (request/success/error
  counts, 4xx/5xx split, retries, token totals, duration p50/p95/p99, TTFT,
  TPOT, last request ID), plus the in-flight request count and buffer
  occupancy. `/stats` serves a zero-dependency dashboard (one self-contained
  HTML file, vanilla JS, no CDN, `include_str!`d into the binary) that works
  fully offline: it prompts once for the `auth_token`, keeps it in
  `localStorage`, and fetches the JSON same-origin — the shell carries no data
  and no secrets, auth stays on the data endpoint. The tray menu gains an
  "Open Dashboard" item that opens the page in the default browser. `/healthz`
  answers process liveness without auth, so a monitor can reach it before it
  can authenticate. The in-flight gauge counts a request from middleware entry
  until its response **body** finishes — a streaming chat completion that
  holds the connection for minutes after the handler returns still counts as
  in-flight; stats/dashboard requests are excluded so the reported number
  never includes the reading of it. Failed upstream attempts (failover
  retries, 5xx responses) are recorded as their own attempt-level metrics, so
  the dashboard can show upstream error rates and failover frequency that the
  success path never sees. (ROADMAP §4.1)
- **Passthrough endpoints: `/v1/embeddings`, `/v1/completions`,
  `/v1/audio/transcriptions`.** RAG pipelines, legacy SDKs and voice tooling
  no longer have to leave the proxy. Requests are forwarded to the model's
  upstream **without format conversion** — the body is forwarded verbatim
  except the `model` alias rewrite, and the upstream's own response (or its
  error, status code included) is returned as received. Routes whose provider
  does not speak the OpenAI wire format (anthropic/gemini/ollama) answer 422
  naming that limit instead of silently converting or dropping, and failover
  still applies across the model's OpenAI-shaped upstreams. Multipart audio
  uploads are forwarded with their original boundary and `Content-Type`; the
  body is buffered up to 64 MB (above the 25 MB limit every mainstream audio
  API applies) — true streaming is impossible because the route is picked
  from the `model` form field, which SDKs place *after* the file part, and
  oversized uploads get a named 422 instead of unbounded buffering.
  Statistics record every served passthrough request (endpoint as the model
  dimension, upstream usage preferred over local estimates — embeddings
  report `prompt_tokens`, transcriptions their usage when in verbose mode).
  A chat-only `url` route cannot serve passthrough endpoints (a chat URL says
  nothing about where embeddings live); a `base_url` route composes them.
- **Anthropic inbound: thinking, `top_k`, `metadata`, named `tool_choice` and
  `cache_control` are honoured instead of ignored.** A Claude Code conversation
  (the documented primary client of `POST /v1/messages`) leaned on all of
  these, and every one of them vanished at the door. The top-level `thinking`
  config and per-message `thinking` blocks now map to `reasoning_effort`, so a
  routed reasoning-capable upstream actually thinks; `top_k` maps to Anthropic
  `top_k` and Gemini `topK`; `metadata` passes through to Anthropic upstreams;
  `tool_choice` maps in both directions (`any` ↔ `required`, named tool to
  named tool, `none` reported as dropped where the upstream has no
  equivalent). Block-form system prompts keep their raw shape so
  `cache_control` annotations survive to same-provider upstreams, and OpenAI
  → Anthropic requests now translate tool turns (`tool_calls` → `tool_use`,
  `tool` messages → `tool_result`): a multi-turn tool conversation sent to an
  Anthropic upstream used to lose every tool call and continue as if none had
  ever run. Streaming Anthropic upstreams are parsed in their real event
  shape (`id`/`model` live on `message_start` only — every other frame used to
  fail parsing and be silently discarded), and `thinking_delta` frames are
  counted as output tokens and forwarded to Anthropic clients as thinking
  blocks; OpenAI-side clients see them as `delta.reasoning`.
- **Vision: images are forwarded instead of silently dropped.**
  `MessageContent` keeps the structured content parts of an array-form message
  instead of flattening them to their text, and each provider gets the image in
  its own wire shape: openai-compatible receives the `image_url` parts
  verbatim; Anthropic upstreams get an `image` block with a base64 source
  (data URLs) — a plain http(s) image URL has no Anthropic representation and
  is rejected instead of dropped; Gemini gets `inlineData` for base64 and
  `fileData` for http(s) URLs; Ollama gets the base64 payload in the message's
  `images` array and rejects URL-only images. The Anthropic Messages API
  inbound path (`POST /v1/messages`) now parses `"image"` blocks too — they
  were ignored entirely before — and the Responses API translates
  `input_image` parts into `image_url` parts instead of flattening them away.
  When an upstream cannot express an image, the proxy answers **422
  Unprocessable Entity** naming the content and the limit (failover still
  applies: an image-only request succeeds on the model's vision-capable
  upstream) — an answer that quietly ignores the picture is worse than an
  error. Images nested in Anthropic `tool_result` blocks have no OpenAI
  representation and are rejected the same way.
- **Request IDs: every request is traceable end to end.** Every response now
  carries an `x-request-id` header: the client's own ID when it sent one
  (echoed verbatim, forwarded to the upstream so its logs can be correlated
  too), or a generated `{timestamp}-{counter}-{pid}` ID that is unique per
  request — replacing the old hardcoded `req_{pid}`, which gave every request
  in a process the same useless value. The ID is attached to a `request`
  tracing span wrapping the whole handler chain (so every log line a request
  produces carries `request_id`, including auth rejections that never reach a
  handler), forwarded to upstreams on every endpoint (chat streaming and
  non-streaming, Responses, Anthropic Messages, embeddings/completions/audio
  passthrough, models probing), and recorded in statistics: each stats.jsonl
  row now carries `last_request_id`, the ID of the most recent request in the
  aggregation window, joining a stats line with the log lines and upstream
  records of that request.
- **CORS is hot-reloadable.** The CORS layer was built once from the startup
  config snapshot, so changing `server.cors` and reloading had no effect —
  silently, with not even a reload warning. CORS is now read from the config
  on every request: a reload applies it to the very next request, preflights
  are still answered without a token, and origin lists (including `["*"]`)
  behave as before.
- **`rotation: "size"` rotates by size.** The log rotation setting silently
  fell back to daily rotation (tracing-appender 0.2 only supports time-based
  rotation). Size rotation is now real: when the active log file would exceed
  `max_size_mb`, older generations shift up (`<path>.1`, `<path>.2`, ...), the
  generation beyond `max_files` is deleted, and a fresh active file takes
  over — the active log always stays at the configured path. `validate()`
  rejects the incoherent combinations instead of guessing: `rotation: "size"`
  with `max_size_mb` missing or 0, and `max_files: 0`.
- **Restart-only config changes are machine-readable.** `POST
  /v1/admin/reload-config` returns a `restart_required` array listing the
  config paths whose change a restart must apply (`server.port`, `logging`,
  `server.proxy`, `http_forward_proxy`, statistics file settings) — empty when
  every change applied immediately — and `GET /v1/admin/config` exposes the
  `restart_required_sections` set up front, so automation can tell a hot
  reload from a partial one without parsing the English warnings.

### Fixed

- **Auth tokens are compared in constant time.** Both the main auth
  middleware and the HTTP forward proxy's `Proxy-Authorization` check used a
  plain `==`, whose early exit leaks match length through response timing.
  Low stakes on a local proxy, but the fix is one `subtle` call each.
- **`statistics.enabled` without `stats_file` is rejected at load time**
  instead of failing minutes later when the stats writer initializes.
- **`prd.md` realigned with the implementation.** The milestone checkboxes
  (§5), the config example (§4.4 — still showed the long-gone
  `statistics.file_path` / `buffer_seconds`), the Rust config structs (§4.4.1),
  the stats JSONL schema (§4.6 — one line per request, which has been an
  aggregated row per `model+provider+upstream` since v0.3.x), and the
  conversion tables that claimed `presence_penalty` is dropped (it maps to
  Ollama `options.presence_penalty`) all describe what the proxy actually
  does now. The config-struct sketch points at `src/config.rs` as the source
  of truth.

## [0.3.1] - 2026-12-01

### Added

- **`stream_options.include_usage` is honoured.** Clients that ask for a final
  usage chunk now get the OpenAI-mandated `choices: []` summary before
  `[DONE]`. When the upstream already reports usage (openai-compatible
  passthrough), the proxy stays silent rather than appending a second,
  estimate-based summary — a real count always wins over a local estimate.
- **`max_completion_tokens` is forwarded.** The field current OpenAI models read
  for output length was absent from `OpenAIChatRequest`, so serde discarded it
  and the upstream applied its own default. That is a silent failure with a
  nasty symptom on reasoning models: the thinking chain consumes the default
  budget and the client receives an empty message. It now maps to Anthropic
  `max_tokens`, Gemini `maxOutputTokens`, Ollama `num_predict`, and travels
  verbatim for openai-compatible; `max_tokens` remains the fallback.

- **Requests are no longer narrowed silently.** `n`, `seed`, `top_k`,
  `logprobs`, `top_logprobs`, `logit_bias`, `parallel_tool_calls`, `user`,
  `metadata`, `store`, `prediction`, `presence_penalty` and `frequency_penalty`
  are now part of `OpenAIChatRequest`; unknown fields are captured by a
  `#[serde(flatten)]` map instead of vanishing at deserialization. Each is
  mapped to the providers that have an equivalent — `n` to Gemini's
  `candidateCount`, `seed` to Ollama and Gemini, `top_k` to Ollama, Gemini and
  Anthropic, `reasoning_effort` to an Anthropic thinking budget, `tool_choice`
  to Anthropic's object (`required` becomes `any`), penalties to Ollama's
  `options` — and every parameter that a provider cannot express is reported in
  an `X-Lumina-Dropped-Params` response header and a debug log. A caller can now
  tell a request that was honoured from one the proxy had to narrow; before,
  both looked identical. `openai` and `openai-compatible` upstreams receive the
  body verbatim and never set the header.

- **Bounded statistics buffering** — each `model + provider + upstream` key
  buffers at most `statistics.max_buffer_entries_per_key` full records per
  aggregation window (default 10000). Past that limit the buffer keeps exact
  request counts, success/error counts, token totals and averages, and
  estimates duration quantiles from a fixed-size uniform random sample
  (reservoir sampling) instead of every value. Such rows carry
  `quantiles_sampled: true` so a reader never mistakes an estimate for an exact
  percentile. Previously the buffer grew without limit between flushes: a busy
  proxy with a 60s window could accumulate hundreds of thousands of records per
  key and eventually exhaust memory.

### Fixed

- **Streaming usage was overwritten with estimates on every frame.**
  `is_first_chunk` was tracked per poll instead of per frame, and several frames
  usually arrive in a single TCP read. Every frame therefore had its `usage`
  replaced by the local tokenizer's estimate, destroying the upstream's real
  counts (an upstream reporting 34/13/47 was served as 1/0/1). The flag now
  clears after the first frame.
- **Gemini dropped the output limit when nothing else was configured.** The
  `generationConfig` object was only built when temperature, top_p or stop were
  present, so a request that set only `max_completion_tokens` lost it entirely,
  and the same bug later swallowed a `top_k`-only request. The block is now
  built first and kept whenever it carries any field.
- **Ollama ignored every sampling parameter.** `temperature`, `top_p`,
  `num_predict` and `stop` were serialized as siblings of `model`, but Ollama
  reads them from `options` — so a request that set a temperature, a top_p and
  an output limit had none of the three take effect, with no error anywhere.
  They now travel in the `options` object.

- **Prompt token counting leaked memory on every request.** `count_prompt_tokens`
  cloned the entire BPE vocabulary to count one prompt; the clone was dropped
  but its tens of megabytes of resident memory were not returned to the OS.
  Measured on a release build, 3000 requests grew RSS by ~150 MB, and it stayed
  there — indistinguishable from a slow leak to anyone watching the process.
  The tokenizer is now borrowed. The same 3000 requests now grow RSS by ~30 MB
  and stay flat over 8000+ requests.
- The `use_native_responses` passthrough counted prompt tokens for statistics
  even when statistics were disabled; it now skips the work entirely.

## [0.3.0] - 2026-11-27

### Added

- **Upstream failover** — when the weighted-chosen upstream fails, the request
  is retried against the model's other upstreams instead of surfacing the
  error. Retryable failures are connection errors and the statuses in
  `retry.retry_on_status` (default `[429, 502, 503, 504]`); a 4xx such as 400 or
  401 is never retried, because every upstream would reject it identically.
  Applies to streaming too, but only before the first byte reaches the client —
  a mid-stream failure is surfaced rather than splicing two responses together.
  Config: `retry.enabled`, `retry.max_retries`, `retry.retry_on_status`,
  `retry.backoff_ms`, `retry.backoff_max_ms`.
- **Upstream timeouts** — `server.connect_timeout_secs` (default 10),
  `server.request_timeout_secs` (default 300, non-streaming) and
  `server.stream_idle_timeout_secs` (default 120). The last one aborts a stream
  that stops producing data, which previously hung forever on a half-open
  connection. A dead upstream now fails fast instead of inheriting the full
  request timeout.
- **`/v1/models` caching** — payloads are cached for
  `server.models_cache_ttl_secs` (default 60, `0` disables) and invalidated on
  config reload. Upstream probes now run concurrently rather than serially, so
  a config with N models costs one round trip rather than N.

### Fixed

- Non-streaming statistics recorded the local tiktoken estimate instead of the
  upstream's reported `usage` — a request the upstream billed as 11 prompt
  tokens was recorded as 1.
- Startup used `Config::load_from_file` (parse only), so an invalid config was
  accepted and only failed on the first request. Startup now runs the same
  validation as a hot reload: a zero-weight route or a route with neither `url`
  nor `base_url` stops the process immediately with a named error.

### Testing

- End-to-end test infrastructure over the real router: `MockUpstream` speaks
  each provider's true wire format and records every request, so tests can
  assert what Lumina actually sent upstream. 31 e2e tests cover the provider
  matrix, inbound protocol equivalence, auth, error propagation, failover,
  timeouts, caching, statistics and hot reload. Server assembly moved to
  `src/server.rs` so tests exercise the real middleware and handlers.

## [0.2.0] - 2026-11-27

First release since v0.1.0. Adds a second inbound protocol, weighted upstreams,
a standalone forward proxy, and fixes several defects that made whole provider
paths fail at runtime.

### Added

- **Anthropic Messages API inbound** — `/v1/messages` and
  `/v1/messages/count_tokens`, including SSE streaming and `tool_use` blocks, so
  any Anthropic SDK client (and Claude Code) can point at Lumina directly.
  Authentication accepts `x-api-key` in addition to `Authorization: Bearer`.
- **Weighted multi-upstream routing** — several routes may share one
  `model_name`; traffic is split by `weight`, and `enabled: false` drains an
  upstream without removing it. `upstream_model` aliases the name sent upstream.
- **Standalone HTTP forward proxy** — HTTP forwarding plus HTTPS CONNECT
  tunnelling on its own port, with target-port allow/deny lists and its own
  `Proxy-Authorization` token.
- **One-click Linux install** — `install.sh` registers a systemd service in user
  or system mode, with Arch Linux build support in CI.
- **Claude Code setup guide** — `docs/claude-code-setup.md`.
- `ROADMAP.md` — prioritised plan derived from a code audit; every item cites
  the file and evidence behind it.

### Fixed

- **Provider auth headers** — every outbound request sent
  `Authorization: Bearer <key>`, which only OpenAI-style APIs accept. Anthropic
  now gets `x-api-key` + `anthropic-version`, Gemini gets `x-goog-api-key`.
  Previously any direct route to either official endpoint returned 401.
- **Gemini wire format** — all Gemini structs were declared in snake_case while
  the API speaks camelCase, so `generationConfig`, `functionDeclarations`,
  `usageMetadata` and `finishReason` silently deserialized to nothing. Requests
  carried keys Gemini ignores and every response reported 0 tokens.
- **Gemini non-streaming** — `build_backend_url` always produced the
  `:streamGenerateContent` endpoint, then the non-streaming path parsed that SSE
  body as JSON and returned 502. URL building now distinguishes
  `:generateContent` from `:streamGenerateContent`.
- **Statistics never ran** — `StatsWriter::start_aggregation_task` was defined
  but never called, so `stats.jsonl` was never written regardless of traffic.
  Now started at boot and when statistics are enabled via config reload.
- **Native Responses statistics** — the `use_native_responses` passthrough
  forwarded bytes without counting tokens or writing a metric. Streaming is now
  instrumented (bytes forwarded untouched) and non-streaming reads upstream
  `usage`.
- **Config validation gaps** — routes with no reachable endpoint, and routes
  with `weight: 0`, are now rejected at load time instead of failing on the
  first request.

### Tests

- `tests/wire_format_tests.rs` — parses real provider payloads, including an
  assertion that no snake_case key leaks into a Gemini request. The Rust-side
  struct construction in the older tests could never catch that class of bug.
- `tests/regression_tests.rs` — statistics end-to-end (file actually appears),
  disabled statistics writing nothing, and the config-validation gaps above.

## [0.1.0]

Initial release: unified OpenAI-compatible entry point, routing to OpenAI,
Ollama, Anthropic, Gemini and OpenAI-compatible backends, bidirectional format
conversion with streaming, token statistics, hot config reload, system tray, and
cross-platform CI builds.
