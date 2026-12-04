# Lumina-Proxy

[![Build](https://github.com/dovics/lumina-proxy/actions/workflows/build.yml/badge.svg)](https://github.com/dovics/lumina-proxy/actions/workflows/build.yml)
[![Release](https://github.com/dovics/lumina-proxy/actions/workflows/release.yml/badge.svg)](https://github.com/dovics/lumina-proxy/actions/workflows/release.yml)

A high-performance LLM routing proxy supporting multiple backend providers with hot config reload and Windows system tray integration.

## Features

- 🌐 **Multi-provider Support**: OpenAI, Anthropic, Gemini, Ollama, and OpenAI-compatible APIs
- 🔄 **Hot Config Reload**: Update configuration via API or system tray without restart
- 📊 **Token Statistics**: Accurate token usage counting and persistence
- 🔒 **Authentication**: Optional API token authentication protection
- 🖥️ **Cross-Platform System Tray**: Native system tray for Windows, macOS, and Linux with quick actions
- ⚡ **High Performance**: Built on Axum and Tokio async runtime
- 📝 **Flexible Logging**: Console and file logging with date/size rotation
- 🔀 **Model Aliasing**: Map client model names to upstream model names

## Supported Providers

| Provider | Type | Endpoint |
|----------|------|----------|
| OpenAI | `openai` | `/v1/chat/completions` |
| Anthropic | `anthropic` | `/v1/messages` |
| Google Gemini | `gemini` | `streamGenerateContent` |
| Ollama | `ollama` | `/api/chat` |
| OpenAI-compatible | `openai-compatible` | Custom URL |

## Quick Start

### Download Pre-built Binaries

You can download pre-built binaries from the [Releases](https://github.com/dovics/lumina-proxy/releases) page:

- **Windows**: `lumina-windows-x86_64.tar.gz` (with system tray support)
- **Linux**: `lumina-linux-x86_64.tar.gz`
- **Linux (Arch)**: `lumina-arch-x86_64.tar.gz`
- **macOS (Intel)**: `lumina-macos-x86_64.tar.gz`
- **macOS (Apple Silicon)**: `lumina-macos-aarch64.tar.gz`

### One-click Install on Linux (systemd)

The install script downloads the latest release and registers a systemd service
with auto-start on boot. It runs in two modes, chosen automatically:

**User mode (no sudo)** — installs into your home directory:

```bash
curl -fsSL https://raw.githubusercontent.com/dovics/lumina-proxy/main/install.sh | bash

# Pin a specific version:
curl -fsSL https://raw.githubusercontent.com/dovics/lumina-proxy/main/install.sh | VERSION=v0.1.0 bash

# Uninstall (keeps config/data by default; --purge removes everything):
curl -fsSL https://raw.githubusercontent.com/dovics/lumina-proxy/main/install.sh | bash -s uninstall
```

| Path | Purpose |
|------|---------|
| `~/.local/bin/lumina` | Binary |
| `~/.config/lumina/config.yaml` | Config (never overwritten on upgrade; honors `$XDG_CONFIG_HOME`) |
| `~/.local/share/lumina/` | Working directory: `lumina.log`, `stats.jsonl` (honors `$XDG_DATA_HOME`) |
| `~/.config/systemd/user/lumina.service` | systemd **user** unit |

Manage with `systemctl --user {status,restart,stop} lumina`, logs via
`journalctl --user -u lumina -f`. Boot auto-start without logging in is enabled
via `loginctl enable-linger` (the script does this automatically; if polkit
denies it, run `sudo loginctl enable-linger $USER` once).

**System mode (sudo)** — installs system-wide and runs as a dedicated `lumina`
user:

```bash
curl -fsSL https://raw.githubusercontent.com/dovics/lumina-proxy/main/install.sh | sudo bash
curl -fsSL ... | sudo bash -s uninstall   # uninstall
```

| Path | Purpose |
|------|---------|
| `/usr/local/bin/lumina` | Binary |
| `/etc/lumina/config.yaml` | Config (never overwritten on upgrade) |
| `/var/lib/lumina/` | Working directory: `lumina.log`, `stats.jsonl` |
| `/etc/systemd/system/lumina.service` | systemd system unit |

Notes for both modes:

- Runtime libraries (GTK3/appindicator/libxdo, for the tray-enabled binary)
  must be present. System mode installs them automatically via the distro
  package manager; user mode checks for them and prints the exact `sudo
  apt/dnf/pacman/zypper install ...` command if anything is missing. The tray
  is skipped automatically on headless machines.
- After installing, edit the config file with your upstream API keys and
  restart the service (or hot-reload via `POST /v1/admin/reload-config`).
- Supported distros: Debian/Ubuntu, Fedora/RHEL/Rocky/Alma, Arch/Manjaro,
  openSUSE, on both **x86_64 and aarch64** (Raspberry Pi / ARM cloud hosts).
  The aarch64 artifact is a no-tray build and needs no GTK libraries at all.
  Run the self-test first if you want a dry run (checks prerequisites,
  downloads the artifact, verifies the binary and config parsing):

```bash
curl -fsSL https://raw.githubusercontent.com/dovics/lumina-proxy/main/install.sh | bash -s --check
```

### Docker

Multi-arch images (amd64 + arm64) are published to `ghcr.io/dovics/lumina-proxy`
on every `main` push and version tag:

```bash
docker pull ghcr.io/dovics/lumina-proxy:latest

# Run with your own config (see config.yaml.local.example):
docker run -d --name lumina -p 8080:8080 \
  -v "$PWD/config.yaml.local:/app/config.yaml:ro" \
  ghcr.io/dovics/lumina-proxy:latest
```

Or use the provided `docker-compose.yml` (it mounts `./config.yaml.local`).
The image is a no-tray build; the container listens on `0.0.0.0:8080` and
runs as a non-root user.

### Creating a Release

To create a new release, simply push a version tag:

```bash
git tag v0.1.0
git push origin v0.1.0
```

GitHub Actions will automatically build all platforms (Linux x86_64 +
aarch64, macOS x86_64 + Apple Silicon, Windows, Arch) and create a release
with the artifacts; the Docker workflow additionally publishes the
multi-arch ghcr.io image.

### Build from Source

```bash
cargo build --release
```

### Run

```bash
# Use default config file ./config.yaml
./target/release/lumina

# Or specify a config file path
./target/release/lumina /path/to/config.yaml
```

## Configuration

Refer to the `config.yaml` example:

```yaml
# Server configuration
server:
  port: 8080
  host: "0.0.0.0"
  auth_token: "your-secret-key"  # Optional

# Logging configuration
logging:
  level: "info"
  console: false
  file:
    enabled: true
    path: "./lumina.log"
    rotation: "daily"
    max_size_mb: 100
    max_files: 5

# Token statistics
statistics:
  enabled: true
  file_path: "./token_stats.jsonl"
  buffer_seconds: 1.0

# Route configuration
routes:
  - model_name: "gpt-4o"
    provider_type: "openai"
    base_url: "https://api.openai.com"
    api_key: "sk-xxxx"
    enabled: true

  - model_name: "claude-3-opus"
    provider_type: "anthropic"
    base_url: "https://api.anthropic.com"
    api_key: "sk-xxxx"
    enabled: true
```

### Model Aliasing

Map client-requested model names to different upstream model names:

```yaml
routes:
  - model_name: "gpt-4o"              # Client-requested model name
    upstream_model: "gpt-4o-2024-08-06"  # Actual upstream model name
    provider_type: "openai"
    base_url: "https://api.openai.com"
    api_key: "sk-xxxx"
    enabled: true
```

### Reasoning Effort Override

Reasoning gateways disagree on the `reasoning_effort` vocabulary: OpenAI's
official tiers are `low/medium/high`, while some gateways (e.g. the DeepSeek
V4.1 gateway) only accept `low/high/xhigh/max` and reject `medium` with a 400.
A route can carry a rewrite map instead of the proxy hardcoding one dialect:

```yaml
routes:
  - model_name: "deepseek-insightst"
    provider_type: "openai-compatible"
    url: "https://ds-prod.insightst.com/v1/chat/completions"
    reasoning_effort_override:
      medium: "high"   # the value a request carries → the value the upstream speaks
    enabled: true
```

- Keys and values are free-form strings — the proxy does not validate against
  any fixed tier list, since the valid set is an upstream dialect.
- Requests whose value is **not** listed pass through untouched.
- A request without `reasoning_effort` is never given one: the override
  rewrites, it does not inject.
- The map follows the route, so during failover each upstream candidate uses
  its own map.

### Tool-Result Image Fallback

Claude Code (and any Anthropic SDK client) sends images returned by tools —
screenshots, `Read` on an image file, MCP tools — back as images embedded in
`tool_result` blocks on the next request. The default policy is
`prefer_promote`: the image is lifted into a user message right after the tool
message (the OpenAI-ecosystem convention), so a vision-capable upstream
receives the real picture. A route can pick a different treatment:

| `tool_image_fallback` | `vision` | tool_result carries an image |
|---|---|---|
| `reject` | any | 422 (the historical behaviour, explicit) |
| `placeholder` | any | forwarded with a visible placeholder line |
| `prefer_promote` (default) | `true` | lifted into a following user message — the image reaches the upstream |
| `prefer_promote` (default) | `false` | placeholder text — a text-only route succeeds on the **first** request, no trial and error |
| `prefer_promote` (default) | undeclared | static judgement by wire shape: promoted where the provider can carry it (passthrough, Anthropic as image blocks), degraded to the placeholder where it cannot (Gemini `functionResponse`, Ollama tool messages) |

```yaml
routes:
  - model_name: "glm-insightst"
    provider_type: "openai-compatible"
    url: "https://example.com/v1/chat/completions"
    vision: false                        # text-only model: declare it, first request succeeds
    tool_image_fallback: "prefer_promote"  # the default, spelled out
    enabled: true
```

- **Default change**: `prefer_promote` is the default as of this release
  (previously a `tool_result` image failed the whole conversation with a
  422). A text-only openai-compatible upstream without a `vision: false`
  declaration will receive the promoted image and may 400 or silently ignore
  it — the proxy cannot distinguish these, so text-only routes should
  declare `vision: false`.
- The placeholder text names what was omitted and why (in English, so the
  model understands it): `[image omitted: an image was returned by the tool,
  but this model cannot view images]`.
- Degradation is observable: one info log per degraded request (route,
  tool-use id, image count) and an `X-Lumina-Dropped-Params` response entry
  (`tool_result.image->placeholder` or `tool_result.image->user`).
- On the Anthropic upstream shape a promoted image rides the same user
  message as its `tool_result`, as `image` blocks; a URL image Anthropic
  cannot represent degrades to the placeholder instead of failing the
  request.
- The policy is per attempt: with failover, each candidate applies its own
  route's `tool_image_fallback`/`vision` — a `vision: true` first candidate
  failing over to `vision: false` re-judges per its own declaration.
- Applies to `/v1/messages` inbound (`tool_result` images) and the
  conversion paths toward Anthropic/Gemini/Ollama upstreams (tool-message
  images). Passthrough providers (openai / openai-compatible) forward
  regular images untouched. Explicitly attached (non-tool) images keep the
  explicit refusal when the upstream cannot take them.

## API Endpoints

### Proxy Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/chat/completions` | Chat completions (streaming and non-streaming) |
| POST | `/v1/completions` | Legacy text completions — passthrough, no format conversion |
| POST | `/v1/embeddings` | Embeddings — passthrough, no format conversion |
| POST | `/v1/audio/transcriptions` | Audio transcription (multipart upload) — passthrough |
| POST | `/v1/responses` | OpenAI Responses API (streaming and non-streaming) |
| POST | `/v1/messages` | Anthropic Messages API for Anthropic SDK clients (streaming and non-streaming) |
| POST | `/v1/messages/count_tokens` | Anthropic token counting endpoint |
| GET | `/v1/models` | List available models |

### Using Anthropic SDKs

Any Anthropic client (Anthropic Python/TS SDK, Claude Code, `curl`) can point at
Lumina and use any model configured in `routes`: the request is translated to the
internal OpenAI pipeline, routed per your `weight`/`enabled` rules, and the
response (including SSE streaming and `tool_use` blocks) is translated back.

```bash
curl -s http://localhost:8080/v1/messages \
  -H "x-api-key: $LUMINA_TOKEN" \
  -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  -d '{"model":"claude-3-5-sonnet","max_tokens":256,"messages":[{"role":"user","content":"Hi"}]}'
```

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://localhost:8080", api_key="<lumina auth_token>")
msg = client.messages.create(
    model="claude-3-5-sonnet", max_tokens=256,
    messages=[{"role": "user", "content": "Hi"}],
)
```

`x-api-key: <auth_token>` is accepted anywhere `Authorization: Bearer <auth_token>`
is accepted, so Anthropic clients authenticate the same way they would against
api.anthropic.com.

### Passthrough Endpoints (Embeddings / Legacy Completions / Audio)

`/v1/embeddings`, `/v1/completions` and `/v1/audio/transcriptions` are
forwarded to the model's upstream **without format conversion**: the request
body is passed through verbatim (only the `model` alias is rewritten per
route) and the upstream's response is returned as received.

- Works for routes with `provider_type: openai` / `openai-compatible` and a
  `base_url`; the endpoint path (`/v1/embeddings`, …) is appended to it.
- A route with only a chat `url` (no `base_url`) cannot serve these
  endpoints — a chat endpoint URL says nothing about where embeddings live.
- anthropic/gemini/ollama routes have no OpenAI passthrough form; such a
  request is answered **422** naming the limit, with failover to any
  OpenAI-shaped upstream the model also has.

```bash
curl -s http://localhost:8080/v1/embeddings \
  -H "Authorization: Bearer $LUMINA_TOKEN" \
  -H "content-type: application/json" \
  -d '{"model":"text-embedding-3-small","input":"hello"}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="<lumina auth_token>")
vector = client.embeddings.create(model="text-embedding-3-small", input="hello")

audio = open("meeting.mp3", "rb")
transcript = client.audio.transcriptions.create(model="whisper", file=audio)
```

### Admin Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/admin/reload-config` | Reload configuration file |
| GET | `/v1/admin/config` | Get current configuration (redacted) |
| GET | `/v1/admin/stats` | Statistics since process start (JSON; auth required) |
| GET | `/stats` | Statistics dashboard (self-contained HTML shell, no data) |
| GET | `/healthz` | Process liveness check (open, for monitors) |

**Reload config example**:
```bash
curl -X POST http://localhost:8080/v1/admin/reload-config
```

**Statistics dashboard**: open `http://localhost:8080/stats` in a browser, or
use the tray menu's "Open Dashboard" item. The page itself carries no data —
it prompts once for the `auth_token` (kept in the browser's `localStorage`)
and fetches `/v1/admin/stats` same-origin, so the token never appears in the
page source. Scripts can consume the same JSON directly:

```bash
curl -H "Authorization: Bearer <lumina auth_token>" http://localhost:8080/v1/admin/stats
```

## Cross-Platform System Tray

Lumina displays a system tray icon on **Windows, macOS, and Linux** with:
- View server address
- Quick config reload
- Open config file in default editor
- Open the statistics dashboard in the default browser
- Show current config summary
- Exit application
- **Internationalization**: Chinese/English menu based on system language (LANG environment variable)

### Platform-Specific Requirements

#### Linux
Install system dependencies before building:
```bash
# Ubuntu/Debian
sudo apt-get install libayatana-appindicator3-dev
```

Requires a desktop environment supporting AppIndicator (GNOME, KDE, Xfce, etc.). In headless environments, Lumina automatically falls back to running without the tray.

#### macOS
No additional dependencies. For proper Dock icon behavior (no Dock icon shown), build as a proper app bundle with Info.plist containing `LSUIElement = true`. In SSH/CI environments, Lumina automatically falls back to running without the tray.

#### Windows
No additional dependencies required. Uses native Win32 API. Defaults to Chinese UI for backward compatibility.

## Architecture

```
┌─────────────────┐     ┌─────────────────┐
│  Client App     │────▶│  Lumina Proxy   │
│ (OpenAI or      │     │   (Axum HTTP)   │
│  Anthropic SDK) │     └────────┬────────┘
└─────────────────┘              │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   OpenAI API    │     │  Anthropic API  │     │     Ollama      │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

Core components:
- **`ProxyState`**: Lock-free atomic config updates using `ArcSwap`
- **Config Validation**: Automatically validates config on reload, retains old config on failure
- **Token Statistics**: Accurate input/output token counting with async flushing

## CI/CD

GitHub Actions automatically builds and tests the project on every push and pull request:

| Platform | Target | Notes |
|----------|--------|-------|
| Windows x64 | `x86_64-pc-windows-msvc` | ✓ Embedded icon, system tray support |
| Linux x64 | `x86_64-unknown-linux-gnu` | |
| macOS Intel | `x86_64-apple-darwin` | |
| macOS Apple Silicon | `aarch64-apple-darwin` | |

Build artifacts are available for download from the Actions page after each successful build.

## Tech Stack

- **Web Framework**: [Axum](https://github.com/tokio-rs/axum)
- **Runtime**: [Tokio](https://tokio.rs/)
- **Configuration**: `serde` + `serde_yaml`
- **Atomic Updates**: `arc-swap`
- **System Tray**: `tray-icon` + `tao` (Windows, macOS, Linux)
- **Token Counting**: `tiktoken-rs`
- **CI/CD**: GitHub Actions

## License

MIT License
