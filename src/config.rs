use anyhow::Result;
use chrono::Utc;
use serde::Deserialize;
use std::fs;

/// Rotation strategy for log files
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RotationStrategy {
    /// Rotate daily
    Daily,
    /// Rotate when file reaches max size
    Size,
    /// Never rotate
    Never,
}

/// Provider type for LLM backend
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum ProviderType {
    /// OpenAI API
    #[serde(rename = "openai")]
    OpenAi,
    /// Ollama local API
    #[serde(rename = "ollama")]
    Ollama,
    /// Anthropic API
    #[serde(rename = "anthropic")]
    Anthropic,
    /// Google Gemini API
    #[serde(rename = "gemini")]
    Gemini,
    /// OpenAI-compatible API (e.g., vLLM, llama-cpp-python, etc.)
    #[serde(rename = "openai-compatible")]
    OpenAiCompatible,
}

/// File logging configuration
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FileLoggingConfig {
    /// Whether file logging is enabled
    pub enabled: bool,
    /// Path to the log file
    pub path: Option<String>,
    /// Rotation strategy
    pub rotation: Option<RotationStrategy>,
    /// Maximum size in megabytes before rotation (only for Size strategy)
    pub max_size_mb: Option<u64>,
    /// Maximum number of rotated files to keep
    pub max_files: Option<u32>,
}

/// Logging configuration
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct LoggingConfig {
    /// Log level (trace, debug, info, warn, error)
    pub level: String,
    /// Whether to enable console logging (default: false)
    #[serde(default)]
    pub console: bool,
    /// File logging configuration
    pub file: Option<FileLoggingConfig>,
}

/// HTTP proxy configuration
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ProxyConfig {
    /// HTTP proxy URL (e.g., http://proxy.example.com:8080)
    pub http: Option<String>,
    /// HTTPS proxy URL (e.g., http://proxy.example.com:8080)
    pub https: Option<String>,
}

/// CORS configuration
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CorsConfig {
    /// Whether CORS is enabled
    pub enabled: bool,
    /// Allowed origins (e.g., ["http://localhost:3000", "https://example.com"])
    /// Use ["*"] to allow all origins
    pub origins: Option<Vec<String>>,
    /// Allowed methods (e.g., ["GET", "POST", "OPTIONS"])
    /// Defaults to ["GET", "POST", "OPTIONS"] if not specified
    pub methods: Option<Vec<String>>,
    /// Allowed headers (e.g., ["Content-Type", "Authorization"])
    /// Defaults to ["Content-Type", "Authorization"] if not specified
    pub headers: Option<Vec<String>>,
}

/// HTTP forward proxy configuration
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct HttpForwardProxyConfig {
    /// Whether the HTTP forward proxy is enabled
    pub enabled: bool,
    /// Port to listen on for proxy requests
    pub port: u16,
    /// Host address to bind to
    pub host: String,
    /// Authentication token for proxy access (optional)
    pub auth_token: Option<String>,
    /// Maximum concurrent connections (default: 1024)
    pub max_connections: Option<usize>,
    /// Idle timeout in seconds for CONNECT tunnels (default: 60)
    pub idle_timeout_secs: Option<u64>,
    /// Maximum request body size in bytes (default: 100MB)
    pub max_request_body_size: Option<usize>,
    /// Allowed target ports (None means use default whitelist)
    pub allowed_target_ports: Option<Vec<u16>>,
    /// Blocked target ports (None means use default blacklist)
    pub blocked_target_ports: Option<Vec<u16>>,
}

impl HttpForwardProxyConfig {
    /// Get default allowed target ports
    pub fn default_allowed_ports() -> Vec<u16> {
        vec![
            80, 443, 8080, 8081, 8082, 8083, 8084, 8085, 8086, 8087, 8088, 8089, 8090,
        ]
    }

    /// Get default blocked target ports
    pub fn default_blocked_ports() -> Vec<u16> {
        vec![22, 3306, 5432, 6379, 27017]
    }

    /// Get effective allowed ports (configured or default)
    pub fn allowed_ports(&self) -> Vec<u16> {
        self.allowed_target_ports
            .clone()
            .unwrap_or_else(Self::default_allowed_ports)
    }

    /// Get effective blocked ports (configured or default)
    pub fn blocked_ports(&self) -> Vec<u16> {
        self.blocked_target_ports
            .clone()
            .unwrap_or_else(Self::default_blocked_ports)
    }

    /// Check if a target port is allowed
    pub fn is_port_allowed(&self, port: u16) -> bool {
        let blocked = self.blocked_ports();
        if blocked.contains(&port) {
            return false;
        }
        self.allowed_ports().contains(&port)
    }
}

/// Server configuration
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ServerConfig {
    /// Port to listen on
    pub port: u16,
    /// Host address to bind to
    pub host: String,
    /// Authentication token required for requests (optional)
    pub auth_token: Option<String>,
    /// HTTP proxy configuration for outgoing requests
    pub proxy: Option<ProxyConfig>,
    /// CORS configuration
    pub cors: Option<CorsConfig>,
    /// Timeout for establishing a TCP/TLS connection to an upstream, in
    /// seconds (default 10). Distinct from `request_timeout_secs`: a hanging
    /// TCP handshake otherwise inherits the (possibly very long) request
    /// timeout and a single dead upstream stalls a request for minutes.
    #[serde(default)]
    pub connect_timeout_secs: Option<u64>,
    /// Total timeout for a non-streaming upstream request, in seconds
    /// (default 300). Ignored for streaming responses, which are governed by
    /// `stream_idle_timeout_secs` instead.
    #[serde(default)]
    pub request_timeout_secs: Option<u64>,
    /// Abort a streaming response when no bytes arrive for this many seconds
    /// (default 120). Guards against a silently half-open upstream connection.
    #[serde(default)]
    pub stream_idle_timeout_secs: Option<u64>,
    /// How long a `/v1/models` payload is cached, in seconds (default 60).
    /// Set to 0 to disable caching and probe upstreams on every request.
    #[serde(default)]
    pub models_cache_ttl_secs: Option<u64>,
}

impl ServerConfig {
    /// Effective connect timeout (default 10s)
    pub fn connect_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.connect_timeout_secs.unwrap_or(10))
    }

    /// Effective total request timeout (default 300s)
    pub fn request_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.request_timeout_secs.unwrap_or(300))
    }

    /// Effective streaming idle timeout (default 120s)
    pub fn stream_idle_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.stream_idle_timeout_secs.unwrap_or(120))
    }
}

/// Serde helper: `true` when the field is absent.
fn default_true() -> bool {
    true
}

/// Default number of retries when every enabled upstream fails.
fn default_max_retries() -> u32 {
    2
}

/// Default upstream statuses that trigger a failover attempt.
fn default_retry_on_status() -> Vec<u16> {
    vec![429, 502, 503, 504]
}

/// Failover configuration.
///
/// When a chosen upstream fails in a way that is safe to retry (connection
/// error, or one of `retry_on_status` returned before anything was streamed to
/// the client), the proxy tries the remaining candidates for the same model
/// instead of surfacing the error.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RetryConfig {
    /// Whether failover is attempted at all (default true)
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// How many *additional* upstreams to try after the first one fails
    /// (default 2). The total attempts per request is capped by the number of
    /// enabled candidates for the model, so this only limits wasted work.
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
    /// Upstream HTTP statuses that count as a retryable failure (default
    /// `[429, 502, 503, 504]`). A 4xx such as 400 or 401 is a request problem
    /// that every upstream would repeat, so it is never retried.
    #[serde(default = "default_retry_on_status")]
    pub retry_on_status: Vec<u16>,
    /// Backoff before the first retry, in milliseconds (default 100). Doubles
    /// each attempt up to `backoff_max_ms`.
    #[serde(default)]
    pub backoff_ms: Option<u64>,
    /// Ceiling for the exponential backoff, in milliseconds (default 2000)
    #[serde(default)]
    pub backoff_max_ms: Option<u64>,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_retries: default_max_retries(),
            retry_on_status: default_retry_on_status(),
            backoff_ms: None,
            backoff_max_ms: None,
        }
    }
}

impl RetryConfig {
    /// Whether a given upstream status should trigger a failover attempt
    pub fn is_retryable_status(&self, status: u16) -> bool {
        self.retry_on_status.contains(&status)
    }

    /// Backoff delay before retry number `attempt` (0-based)
    pub fn backoff_for_attempt(&self, attempt: u32) -> std::time::Duration {
        let base = self.backoff_ms.unwrap_or(100);
        let cap = self.backoff_max_ms.unwrap_or(2000);
        let shift = attempt.min(16);
        std::time::Duration::from_millis(base.saturating_mul(1u64 << shift).min(cap))
    }
}

/// Statistics configuration
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct StatisticsConfig {
    /// Whether statistics collection is enabled
    pub enabled: bool,
    /// Path to aggregated stats file (JSONL format)
    pub stats_file: Option<String>,
    /// Aggregation interval in seconds (default: 60)
    pub aggregation_interval_secs: Option<u64>,
    /// Maximum full request records buffered per `model + provider + upstream`
    /// before this flush interval (default 10000). Past that limit the buffer
    /// keeps exact counts, token totals and averages, but estimates duration
    /// quantiles from a fixed-size uniform sample, so memory stays bounded
    /// however much traffic arrives. Lowering it trades quantile precision for
    /// a smaller footprint.
    #[serde(default)]
    pub max_buffer_entries_per_key: Option<u64>,
}

impl StatisticsConfig {
    /// Effective per-key buffer limit (default 10000), clamped to at least 1 so
    /// a configured 0 cannot disable aggregation entirely.
    pub fn effective_max_buffer_entries(&self) -> u64 {
        self.max_buffer_entries_per_key.unwrap_or(10_000).max(1)
    }
}

/// What a route does with images embedded in `tool_result` blocks (Anthropic
/// inbound) or tool messages (OpenAI inbound).
///
/// Tool-result images have no native representation in OpenAI tool messages
/// (plain string content) nor in Anthropic `tool_result` blocks, so a
/// screenshot-style tool used against a text-only upstream used to kill the
/// whole conversation with a 422. Per-route policy picks between refusing and
/// degrading — degradation is always *visible* (placeholder text the model can
/// read, plus a `X-Lumina-Dropped-Params` report), never a silent drop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToolImageFallback {
    /// Refuse the request with 422. `reject` is its explicit spelling.
    Reject,
    /// Replace each embedded image with an explicit one-line placeholder and
    /// forward the rest, so the conversation continues and the model knows an
    /// image was omitted (and why).
    Placeholder,
    /// Lift images out of the tool result into a user message right after it
    /// (the OpenAI-ecosystem convention for tool-produced images), so a
    /// vision-capable upstream receives the real picture. Text stays in the
    /// tool message. This is the default; a route that cannot see images
    /// declares `vision: false` and gets the placeholder instead — first
    /// request succeeds, no trial and error.
    #[default]
    PreferPromote,
}

/// Whether the model behind a route can see images. The proxy cannot probe
/// this statically, so it is a declaration: absent is read as "let the proxy
/// judge from the wire shape" (see `effective_vision`); text-only models
/// should declare `vision: false` so tool-result images degrade to the
/// placeholder on the first request instead of possibly hitting the upstream
/// with an image it will reject or silently ignore.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
pub struct VisionFlag(#[serde(default, deserialize_with = "deserialize_vision")] pub Option<bool>);

fn deserialize_vision<'de, D>(deserializer: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Some(bool::deserialize(deserializer)?))
}

impl VisionFlag {
    /// The declared value, if any.
    pub fn declared(&self) -> Option<bool> {
        self.0
    }
}

/// Default weight for a route when `weight` is not specified in config
fn default_weight() -> u32 {
    1
}

/// Route configuration for a model to backend provider.
///
/// Multiple routes may share the same `model_name` - each route is an upstream
/// candidate, and traffic is distributed across enabled candidates according
/// to their `weight` (weighted random selection).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RouteConfig {
    /// Model name pattern (exact match for now)
    pub model_name: String,
    /// Optional override: actual model name to send to upstream provider
    /// If empty or not present, uses `model_name`
    #[serde(default)]
    pub upstream_model: Option<String>,
    /// Type of provider
    pub provider_type: ProviderType,
    /// Base URL for the API (alternative to url)
    pub base_url: Option<String>,
    /// Full URL for the API (alternative to base_url)
    pub url: Option<String>,
    /// API key for authentication (optional for local providers like Ollama)
    #[serde(default)]
    pub api_key: Option<String>,
    /// Whether to use native Responses API endpoint instead of Chat Completions
    /// Only relevant for OpenAI-compatible providers that support both endpoints
    #[serde(default)]
    pub use_native_responses: bool,
    /// Relative weight for weighted load balancing across routes with the same
    /// `model_name`. Higher weight receives proportionally more traffic.
    /// Defaults to 1; must be >= 1 (use `enabled: false` to drain an upstream).
    #[serde(default = "default_weight")]
    pub weight: u32,
    /// Per-route rewrite table for `reasoning_effort` values: the key is the
    /// value a request carries, the value is what is sent upstream instead.
    /// Reasoning gateways disagree on the effort vocabulary (OpenAI's official
    /// tiers are low/medium/high; the DeepSeek V4.1 gateway only accepts
    /// low/high/xhigh/max), and the proxy should not hardcode one dialect.
    /// Values not listed in the map pass through untouched, and a request
    /// without `reasoning_effort` is never given one — this rewrites, it does
    /// not inject.
    #[serde(default)]
    pub reasoning_effort_override: Option<std::collections::HashMap<String, String>>,
    /// What to do with images embedded in tool results on this route
    /// (`prefer_promote` = the default, lift into a following user message;
    /// `placeholder` = forward with a visible placeholder line; `reject` =
    /// 422, the historical behaviour as an explicit spelling).
    #[serde(default)]
    pub tool_image_fallback: ToolImageFallback,
    /// Whether the model behind this route can see images. Absent: the proxy
    /// judges from the static wire shape of this provider/direction.
    #[serde(default)]
    pub vision: VisionFlag,
    /// Whether this route is enabled
    pub enabled: bool,
}

impl RouteConfig {
    /// Whether a promoted/inline tool image may actually be sent upstream on
    /// this route. Declared `vision` wins; otherwise the static wire shape
    /// decides: can this provider/direction carry an image at all?
    /// (Anthropic outbound cannot take URL images, but the promote path only
    /// sends base64 data URLs from the inbound lift, so Anthropic counts as
    /// image-capable here; Gemini carries inline base64 and file URLs;
    /// Ollama carries base64. The truly blind spots are none — every
    /// provider's wire can hold a base64 image somewhere.)
    pub fn effective_vision(&self) -> bool {
        if let Some(v) = self.vision.declared() {
            return v;
        }
        // Undeclared: every provider wire shape can carry a (base64) image,
        // so promotion proceeds — the route opted into the default knowing
        // the trade-off documented in README (a text-only upstream may 400
        // or silently ignore the image).
        true
    }

    /// The value to send upstream instead of `effort`, per this route's
    /// `reasoning_effort_override` map. `None` when no rewrite applies: the
    /// route has no map, or `effort` is not listed in it.
    pub fn override_reasoning_effort(&self, effort: &str) -> Option<&str> {
        self.reasoning_effort_override
            .as_ref()
            .and_then(|map| map.get(effort))
            .map(String::as_str)
    }

    /// Get the effective upstream model name - returns upstream_model if set and non-empty, otherwise model_name
    pub fn upstream_model(&self) -> &str {
        self.upstream_model
            .as_ref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.model_name)
    }

    /// Human-readable label identifying this upstream (base_url or full url),
    /// used for logging and per-upstream statistics aggregation
    pub fn upstream_label(&self) -> &str {
        self.base_url
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| self.url.as_deref().filter(|s| !s.is_empty()))
            .unwrap_or("")
    }
}

/// Main configuration structure
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Config {
    /// Server configuration
    pub server: ServerConfig,
    /// HTTP forward proxy configuration (optional)
    pub http_forward_proxy: Option<HttpForwardProxyConfig>,
    /// Logging configuration
    pub logging: LoggingConfig,
    /// Statistics configuration
    pub statistics: StatisticsConfig,
    /// List of routes mapping models to backends
    pub routes: Vec<RouteConfig>,
    /// Failover configuration (absent means defaults)
    #[serde(default)]
    pub retry: Option<RetryConfig>,
    /// Configuration version (incremented on each reload)
    #[serde(skip)]
    pub version: u64,
    /// Timestamp when this configuration was loaded
    #[serde(skip)]
    pub loaded_at: chrono::DateTime<chrono::Utc>,
}

impl Config {
    /// Load configuration from a YAML file
    pub fn load_from_file(path: &str) -> Result<Self> {
        let content = fs::read_to_string(path)?;
        let mut config: Self = serde_yaml::from_str(&content)?;
        config.version = 1;
        config.loaded_at = Utc::now();
        Ok(config)
    }

    /// Validate configuration
    pub fn validate(&self) -> Result<(), String> {
        // Validate server port (u16 is already 0-65535)
        if self.server.port == 0 {
            return Err("Server port cannot be 0. Must be between 1 and 65535".to_string());
        }

        // Validate server host
        if self.server.host.is_empty() {
            return Err("Server host cannot be empty".to_string());
        }

        // Validate routes is not empty
        if self.routes.is_empty() {
            return Err("Routes list cannot be empty".to_string());
        }

        // Validate each route. Multiple routes may share a model_name - they
        // act as weighted upstream candidates for that model.
        for route in &self.routes {
            if route.model_name.is_empty() {
                return Err("Route model_name cannot be empty".to_string());
            }
            if route.weight == 0 {
                return Err(format!(
                    "Route weight for model '{}' must be >= 1 (set enabled: false to disable an upstream)",
                    route.model_name
                ));
            }
            if let Some(upstream) = &route.upstream_model
                && upstream.is_empty()
            {
                return Err(format!(
                    "Upstream model for '{}' cannot be empty (remove the field if not used)",
                    route.model_name
                ));
            }

            // A route with no reachable endpoint fails on the first request
            // instead of at load time, which turns a config typo into a 500
            // minutes later. Catch it here.
            let has_base_url = route
                .base_url
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
            let has_url = route.url.as_deref().is_some_and(|s| !s.trim().is_empty());
            let endpoints_ok = match route.provider_type {
                // These build their path from base_url and cannot work without it.
                ProviderType::Ollama | ProviderType::Anthropic | ProviderType::Gemini => {
                    has_base_url
                }
                ProviderType::OpenAi | ProviderType::OpenAiCompatible => has_base_url || has_url,
            };
            if !endpoints_ok {
                return Err(match route.provider_type {
                    ProviderType::Ollama | ProviderType::Anthropic | ProviderType::Gemini => {
                        format!(
                            "{:?} route for model '{}' requires base_url",
                            route.provider_type, route.model_name
                        )
                    }
                    _ => format!(
                        "Route for model '{}' requires either url or base_url",
                        route.model_name
                    ),
                });
            }
        }

        // Validate logging: rotation/size combinations must be coherent, so
        // a config never silently means something other than what it says.
        if let Some(file) = &self.logging.file
            && file.enabled
        {
            let rotation = file.rotation.unwrap_or(RotationStrategy::Never);
            if rotation == RotationStrategy::Size {
                let mb = file.max_size_mb.unwrap_or(0);
                if mb == 0 {
                    return Err(
                        "logging.file.max_size_mb must be >= 1 when rotation is \"size\""
                            .to_string(),
                    );
                }
            }
            if let Some(max_files) = file.max_files
                && max_files == 0
            {
                return Err(
                    "logging.file.max_files must be >= 1 (0 would delete every rotated file)"
                        .to_string(),
                );
            }
        }

        // Validate statistics: an enabled collector without a file can only
        // fail at startup, minutes after the config was accepted. Catch it
        // here instead.
        if self.statistics.enabled && self.statistics.stats_file.is_none() {
            return Err("statistics.enabled requires statistics.stats_file to be set".to_string());
        }

        // Validate logging level
        let valid_levels = ["trace", "debug", "info", "warn", "error"];
        if !valid_levels.contains(&self.logging.level.to_lowercase().as_str()) {
            return Err(format!(
                "Invalid log level: {}. Valid levels are: {}",
                self.logging.level,
                valid_levels.join(", ")
            ));
        }

        // Validate HTTP forward proxy config if enabled
        if let Some(proxy) = &self.http_forward_proxy
            && proxy.enabled
        {
            if proxy.port == 0 {
                return Err("HTTP forward proxy port cannot be 0".to_string());
            }
            if proxy.port == self.server.port {
                return Err(format!(
                    "HTTP forward proxy port ({}) cannot be the same as main server port ({})",
                    proxy.port, self.server.port
                ));
            }
            if proxy.host.is_empty() {
                return Err("HTTP forward proxy host cannot be empty".to_string());
            }
            if let Some(max_conn) = proxy.max_connections
                && max_conn == 0
            {
                return Err("HTTP forward proxy max_connections cannot be 0".to_string());
            }
            if let Some(timeout) = proxy.idle_timeout_secs
                && timeout == 0
            {
                return Err("HTTP forward proxy idle_timeout_secs cannot be 0".to_string());
            }
        }

        Ok(())
    }

    /// Load configuration from a YAML file and validate it
    pub fn load_and_validate(path: &str) -> Result<Self, String> {
        let content =
            fs::read_to_string(path).map_err(|e| format!("Failed to read config file: {}", e))?;

        let mut config: Self = serde_yaml::from_str(&content)
            .map_err(|e| format!("Failed to parse config file: {}", e))?;

        config.validate()?;
        config.version = 1;
        config.loaded_at = Utc::now();
        Ok(config)
    }

    /// Find all enabled upstream candidates for a given model name,
    /// in configuration order
    pub fn find_backends_for_model(&self, model: &str) -> Vec<&RouteConfig> {
        self.routes
            .iter()
            .filter(|route| route.enabled && route.model_name == model)
            .collect()
    }

    /// Pick an upstream for the given model using weighted random selection
    /// across all enabled candidates. Returns None if no route matches.
    pub fn pick_backend_for_model(&self, model: &str) -> Option<&RouteConfig> {
        let candidates = self.find_backends_for_model(model);
        select_weighted_backend(&candidates, &mut rand::thread_rng())
    }

    /// All enabled candidates for `model`, weighted-shuffled so the first entry
    /// is the same upstream `pick_backend_for_model` would choose, and the rest
    /// are the failover order.
    ///
    /// Weighted selection answers "who serves this request"; this answers "who
    /// serves it, and who do we try if they fail". Keeping the two consistent
    /// matters: a model with weight 9:1 should still prefer the heavy upstream
    /// as its first attempt, and only fall back to the light one on failure.
    pub fn ordered_candidates_for_model(&self, model: &str) -> Vec<&RouteConfig> {
        let candidates = self.find_backends_for_model(model);
        weighted_shuffle(&candidates, &mut rand::thread_rng())
    }

    /// Effective failover settings, defaulting when the section is absent.
    pub fn retry_config(&self) -> RetryConfig {
        self.retry.clone().unwrap_or_default()
    }
}

/// Weighted shuffle: produces a permutation in which each route's chance of
/// appearing early is proportional to its weight.
///
/// Implemented as repeated weighted selection without replacement, so the head
/// of the result is distributed exactly like `select_weighted_backend`.
pub fn weighted_shuffle<'a, R: rand::Rng>(
    candidates: &[&'a RouteConfig],
    rng: &mut R,
) -> Vec<&'a RouteConfig> {
    let mut remaining: Vec<&'a RouteConfig> = candidates.to_vec();
    let mut ordered = Vec::with_capacity(remaining.len());

    while !remaining.is_empty() {
        match select_weighted_backend(&remaining, rng) {
            Some(chosen) => {
                if let Some(pos) = remaining.iter().position(|r| std::ptr::eq(*r, chosen)) {
                    ordered.push(remaining.remove(pos));
                } else {
                    // Defensive: should be unreachable, but never loop forever.
                    ordered.append(&mut remaining);
                }
            }
            None => {
                // Every remaining candidate has weight 0; validation rejects
                // that, so drop them rather than spin.
                break;
            }
        }
    }

    ordered
}

/// Select one candidate from a list of routes using weighted random selection.
/// Each candidate's chance is proportional to its `weight`. Returns None if
/// the list is empty. The RNG is passed in so tests can use a seeded rng.
pub fn select_weighted_backend<'a, R: rand::Rng>(
    candidates: &[&'a RouteConfig],
    rng: &mut R,
) -> Option<&'a RouteConfig> {
    let total_weight: u64 = candidates.iter().map(|r| u64::from(r.weight)).sum();
    if total_weight == 0 {
        return None;
    }

    let mut roll = rng.gen_range(0..total_weight);
    for route in candidates {
        let weight = u64::from(route.weight);
        if roll < weight {
            return Some(route);
        }
        roll -= weight;
    }

    // Unreachable given roll < total_weight, but fall back to the last candidate
    candidates.last().copied()
}
