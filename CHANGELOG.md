# Changelog

All notable changes to Lumina-Proxy are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
