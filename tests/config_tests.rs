use lumina::config::{Config, ProviderType, select_weighted_backend};
use rand::SeedableRng;

#[test]
fn test_parse_valid_config() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"
  auth_token: "test-token"

logging:
  level: "info"
  console: true
  file:
    enabled: true
    path: "./lumina.log"
    rotation: "daily"
    max_files: 5

statistics:
  enabled: true
  stats_file: "./stats.jsonl"
  aggregation_interval_secs: 60

routes:
  - model_name: "llama3:8b"
    provider_type: "ollama"
    base_url: "http://localhost:11434"
    api_key: "ollama"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    config
        .validate()
        .expect("a documented, copy-pasteable config must validate");
    assert_eq!(config.server.port, 8080);
    assert_eq!(config.server.host, "0.0.0.0");
    assert_eq!(config.server.auth_token, Some("test-token".to_string()));
    assert_eq!(config.routes.len(), 1);

    let route = &config.routes[0];
    assert_eq!(route.model_name, "llama3:8b");
    assert!(matches!(route.provider_type, ProviderType::Ollama));
    assert_eq!(route.base_url, Some("http://localhost:11434".to_string()));
    assert_eq!(route.api_key, Some("ollama".to_string()));
    assert!(route.enabled);
}

#[test]
fn test_all_provider_types_deserialization() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  console: true

statistics:
  enabled: false

routes:
  - model_name: "gpt-4o"
    provider_type: "openai"
    api_key: "sk-test"
    enabled: true

  - model_name: "llama3:8b"
    provider_type: "ollama"
    base_url: "http://localhost:11434"
    api_key: "ollama"
    enabled: true

  - model_name: "claude-3-opus"
    provider_type: "anthropic"
    api_key: "sk-ant-test"
    enabled: true

  - model_name: "gemini-pro"
    provider_type: "gemini"
    api_key: "google-test"
    enabled: true

  - model_name: "custom-model"
    provider_type: "openai-compatible"
    base_url: "http://localhost:8000/v1"
    api_key: "test-key"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    assert_eq!(config.routes.len(), 5);

    let routes = &config.routes;
    assert!(matches!(routes[0].provider_type, ProviderType::OpenAi));
    assert!(matches!(routes[1].provider_type, ProviderType::Ollama));
    assert!(matches!(routes[2].provider_type, ProviderType::Anthropic));
    assert!(matches!(routes[3].provider_type, ProviderType::Gemini));
    assert!(matches!(
        routes[4].provider_type,
        ProviderType::OpenAiCompatible
    ));
}

#[test]
fn test_find_backends_for_model() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  console: true

statistics:
  enabled: false

routes:
  - model_name: "gpt-4o"
    provider_type: "openai"
    base_url: "https://primary.example.com"
    api_key: "sk-test"
    weight: 3
    enabled: true

  - model_name: "gpt-4o"
    provider_type: "openai-compatible"
    base_url: "https://secondary.example.com"
    api_key: "sk-test"
    weight: 1
    enabled: true

  - model_name: "gpt-4o"
    provider_type: "openai"
    base_url: "https://disabled.example.com"
    api_key: "sk-test"
    enabled: false

  - model_name: "llama3:8b"
    provider_type: "ollama"
    base_url: "http://localhost:11434"
    api_key: "ollama"
    enabled: true

  - model_name: "disabled-model"
    provider_type: "openai"
    api_key: "sk-test"
    enabled: false
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();

    // Returns all enabled candidates in config order
    let candidates = config.find_backends_for_model("gpt-4o");
    assert_eq!(candidates.len(), 2);
    assert_eq!(
        candidates[0].upstream_label(),
        "https://primary.example.com"
    );
    assert_eq!(
        candidates[1].upstream_label(),
        "https://secondary.example.com"
    );

    // Weighted pick always returns one of the enabled candidates
    for _ in 0..100 {
        let picked = config.pick_backend_for_model("gpt-4o").unwrap();
        assert_eq!(picked.model_name, "gpt-4o");
        assert!(picked.enabled);
    }

    // Single-upstream model works as before
    let found = config.find_backends_for_model("llama3:8b");
    assert_eq!(found.len(), 1);
    assert!(matches!(found[0].provider_type, ProviderType::Ollama));

    // Disabled-only model yields no candidates
    assert!(config.find_backends_for_model("disabled-model").is_empty());
    assert!(config.pick_backend_for_model("disabled-model").is_none());

    // Non-existent model
    assert!(config.find_backends_for_model("non-existent").is_empty());
    assert!(config.pick_backend_for_model("non-existent").is_none());
}

#[test]
fn test_duplicate_model_names_are_valid() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  console: true

statistics:
  enabled: false

routes:
  - model_name: "gpt-4o"
    provider_type: "openai"
    base_url: "https://primary.example.com"
    api_key: "sk-test"
    enabled: true

  - model_name: "gpt-4o"
    provider_type: "openai-compatible"
    base_url: "https://secondary.example.com"
    api_key: "sk-test"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    // Duplicate model names are legal (multiple weighted upstreams)
    config
        .validate()
        .expect("duplicate model names should validate");
}

#[test]
fn test_rotation_size_without_max_size_mb_is_rejected() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  file:
    enabled: true
    path: "./app.log"
    rotation: "size"

statistics:
  enabled: false

routes:
  - model_name: "m"
    provider_type: "openai"
    base_url: "https://api.openai.com/v1"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    let err = config
        .validate()
        .expect_err("rotation size without max_size_mb must be rejected");
    assert!(
        err.contains("max_size_mb"),
        "error must name the offending field, got: {err}"
    );
}

#[test]
fn test_rotation_size_with_max_size_mb_is_accepted() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  file:
    enabled: true
    path: "./app.log"
    rotation: "size"
    max_size_mb: 100
    max_files: 5

statistics:
  enabled: false

routes:
  - model_name: "m"
    provider_type: "openai"
    base_url: "https://api.openai.com/v1"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    config
        .validate()
        .expect("coherent size-rotation config must validate");
}

#[test]
fn test_zero_max_files_is_rejected() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  file:
    enabled: true
    path: "./app.log"
    rotation: "size"
    max_size_mb: 100
    max_files: 0

statistics:
  enabled: false

routes:
  - model_name: "m"
    provider_type: "openai"
    base_url: "https://api.openai.com/v1"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    let err = config.validate().expect_err("max_files 0 must be rejected");
    assert!(
        err.contains("max_files"),
        "error must name the offending field, got: {err}"
    );
}

#[test]
fn test_enabled_statistics_without_stats_file_is_rejected() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"

statistics:
  enabled: true

routes:
  - model_name: "m"
    provider_type: "openai"
    base_url: "https://api.openai.com/v1"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    let err = config
        .validate()
        .expect_err("statistics enabled without stats_file must be rejected");
    assert!(
        err.contains("stats_file"),
        "error must name the offending field, got: {err}"
    );
}

#[test]
fn test_disabled_statistics_without_stats_file_is_accepted() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"

statistics:
  enabled: false

routes:
  - model_name: "m"
    provider_type: "openai"
    base_url: "https://api.openai.com/v1"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    config
        .validate()
        .expect("statistics disabled needs no stats_file");
}

#[test]
fn test_weight_defaults_to_one() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  console: true

statistics:
  enabled: false

routes:
  - model_name: "gpt-4o"
    provider_type: "openai"
    api_key: "sk-test"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    assert_eq!(config.routes[0].weight, 1);
}

#[test]
fn test_weight_zero_is_rejected() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  console: true

statistics:
  enabled: false

routes:
  - model_name: "gpt-4o"
    provider_type: "openai"
    base_url: "https://primary.example.com"
    api_key: "sk-test"
    weight: 0
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    let err = config.validate().expect_err("weight 0 should be rejected");
    assert!(
        err.contains("weight"),
        "error should mention weight: {}",
        err
    );
}

#[test]
fn test_weighted_selection_distribution() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  console: true

statistics:
  enabled: false

routes:
  - model_name: "lb-model"
    provider_type: "openai"
    base_url: "https://heavy.example.com"
    api_key: "sk-test"
    weight: 3
    enabled: true

  - model_name: "lb-model"
    provider_type: "openai"
    base_url: "https://light.example.com"
    api_key: "sk-test"
    weight: 1
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    let candidates = config.find_backends_for_model("lb-model");
    assert_eq!(candidates.len(), 2);

    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    let trials = 10_000;
    let mut heavy_hits = 0;
    for _ in 0..trials {
        let picked = select_weighted_backend(&candidates, &mut rng).unwrap();
        if picked.upstream_label() == "https://heavy.example.com" {
            heavy_hits += 1;
        }
    }

    let ratio = f64::from(heavy_hits) / trials as f64;
    // Weight 3:1 means ~75% of traffic to the heavy upstream; allow +/-5%
    assert!(
        (0.70..=0.80).contains(&ratio),
        "expected heavy upstream ratio ~0.75, got {}",
        ratio
    );
}

#[test]
fn test_select_weighted_with_empty_candidates() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    assert!(select_weighted_backend(&[], &mut rng).is_none());
}

#[test]
fn test_upstream_label_falls_back_to_url() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  console: true

statistics:
  enabled: false

routes:
  - model_name: "m1"
    provider_type: "openai-compatible"
    url: "https://example.com/chat/completions"
    api_key: "sk-test"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    // Falls back to `url` when `base_url` is absent
    assert_eq!(
        config.routes[0].upstream_label(),
        "https://example.com/chat/completions"
    );
}

#[test]
fn test_route_without_api_key() {
    let yaml = r#"
server:
  port: 8080
  host: "0.0.0.0"

logging:
  level: "info"
  console: true

statistics:
  enabled: false

routes:
  - model_name: "llama3:8b"
    provider_type: "ollama"
    base_url: "http://localhost:11434"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    assert_eq!(config.routes.len(), 1);
    let route = &config.routes[0];
    assert_eq!(route.model_name, "llama3:8b");
    assert!(route.api_key.is_none());
}

#[test]
fn test_load_from_file() {
    // Create a temporary config file for testing
    let temp_path = "./test_config.yaml";
    let content = r#"
server:
  port: 9000
  host: "127.0.0.1"
  auth_token: "file-test-token"

logging:
  level: "debug"
  console: true
  file:
    enabled: false

statistics:
  enabled: true
  stats_file: "./test_stats.jsonl"
  aggregation_interval_secs: 60

routes:
  - model_name: "test-model"
    provider_type: "openai"
    api_key: "test"
    enabled: true
"#;
    std::fs::write(temp_path, content).unwrap();

    let config = Config::load_from_file(temp_path).unwrap();
    assert_eq!(config.server.port, 9000);
    assert_eq!(config.server.host, "127.0.0.1");
    assert_eq!(
        config.server.auth_token,
        Some("file-test-token".to_string())
    );
    assert_eq!(config.routes.len(), 1);

    // Clean up
    std::fs::remove_file(temp_path).unwrap();
}

#[test]
fn test_http_forward_proxy_config_parsing() {
    let yaml = r#"
server:
  port: 3000
  host: 127.0.0.1

http_forward_proxy:
  enabled: true
  port: 8080
  host: 127.0.0.1
  auth_token: "test-secret"
  max_connections: 512
  idle_timeout_secs: 120
  max_request_body_size: 52428800
  allowed_target_ports: [80, 443, 8080]
  blocked_target_ports: [22, 3306]

logging:
  level: info

statistics:
  enabled: false

routes:
  - model_name: "gpt-4"
    provider_type: openai
    base_url: "https://api.openai.com/v1"
    enabled: true
"#;

    let config: Config = serde_yaml::from_str(yaml).unwrap();
    let proxy = config.http_forward_proxy.unwrap();

    assert!(proxy.enabled);
    assert_eq!(proxy.port, 8080);
    assert_eq!(proxy.host, "127.0.0.1");
    assert_eq!(proxy.auth_token, Some("test-secret".to_string()));
    assert_eq!(proxy.max_connections, Some(512));
    assert_eq!(proxy.idle_timeout_secs, Some(120));
    assert_eq!(proxy.allowed_target_ports, Some(vec![80, 443, 8080]));
    assert_eq!(proxy.blocked_target_ports, Some(vec![22, 3306]));
}

#[test]
fn test_http_forward_proxy_default_ports() {
    // Test that config without allowed/blocked ports uses defaults
    let yaml = r#"
server:
  port: 3000
  host: 127.0.0.1

http_forward_proxy:
  enabled: true
  port: 8080
  host: 127.0.0.1

logging:
  level: info

statistics:
  enabled: false

routes:
  - model_name: "gpt-4"
    provider_type: openai
    base_url: "https://api.openai.com/v1"
    enabled: true
"#;

    let config: Config = serde_yaml::from_str(yaml).unwrap();
    let proxy = config.http_forward_proxy.unwrap();

    // None means use defaults in code
    assert!(proxy.allowed_target_ports.is_none());
    assert!(proxy.blocked_target_ports.is_none());

    // Test default helper methods
    assert!(proxy.is_port_allowed(80));
    assert!(proxy.is_port_allowed(443));
    assert!(proxy.is_port_allowed(8080));
    assert!(!proxy.is_port_allowed(22));
    assert!(!proxy.is_port_allowed(3306));
}

// =============================================================================
// reasoning_effort_override: per-route effort dialect mapping
// =============================================================================

#[test]
fn test_reasoning_effort_override_parses_as_a_map() {
    let yaml = r#"
server:
  port: 8080
  host: "127.0.0.1"

logging:
  level: "info"
  console: false

statistics:
  enabled: false

routes:
  - model_name: "deepseek-insightst"
    provider_type: "openai-compatible"
    url: "https://ds-prod.insightst.com/v1/chat/completions"
    reasoning_effort_override:
      medium: "high"
      low: "xhigh"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    config
        .validate()
        .expect("the documented override config must validate");

    let route = &config.routes[0];
    let map = route.reasoning_effort_override.as_ref().unwrap();
    assert_eq!(map.get("medium").map(String::as_str), Some("high"));
    assert_eq!(map.get("low").map(String::as_str), Some("xhigh"));

    // The lookup helper: listed values map, unlisted values do not.
    assert_eq!(route.override_reasoning_effort("medium"), Some("high"));
    assert_eq!(route.override_reasoning_effort("high"), None);
}

#[test]
fn test_reasoning_effort_override_is_optional() {
    let yaml = r#"
server:
  port: 8080
  host: "127.0.0.1"

logging:
  level: "info"
  console: false

statistics:
  enabled: false

routes:
  - model_name: "m"
    provider_type: "openai-compatible"
    url: "https://upstream.example.com/v1/chat/completions"
    enabled: true
"#;
    let config: Config = serde_yaml::from_str(yaml).unwrap();
    assert!(config.routes[0].reasoning_effort_override.is_none());
    assert_eq!(config.routes[0].override_reasoning_effort("medium"), None);
}
