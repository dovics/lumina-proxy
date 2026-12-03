# 产品需求文档 (PRD): Rust 轻量级 LLM 路由代理

**项目代号**: `Lumina-Proxy`
**版本**: v0.1.0（初版 PRD；能力现状见 §5 顶部说明，规划以 ROADMAP.md 为准）
**目标**: 使用 Rust 构建一个内存占用极低、延迟近乎为零的 LLM 统一分发网关。

---

## 1. 产品背景
在本地运行多个大模型（如通过 Ollama）或调用多个云端 API（OpenAI, Anthropic, Google Gemini）时，客户端需要管理不同的端点和秘钥。本代理旨在提供一个**统一的入口**，通过简单的路由规则和高性能的流量拦截，实现模型管理与用量统计。

### 1.1 核心价值
- **统一入口**: 客户端只需配置一个端点，通过模型名称自动路由
- **格式兼容**: 上游始终使用标准 OpenAI 格式，代理自动转换为后端提供商格式
- **低开销**: 内存占用 < 20MB，额外延迟 < 5ms
- **可观测**: 统一统计所有请求的 Token 用量，持久化到文件便于分析

---

## 2. 核心功能需求

### 2.1 统一 API 接口
* **兼容性**: 模拟标准的 OpenAI Chat Completions API 协议 (`/v1/chat/completions`)。
* **对等入口**: 同时对外提供 Anthropic Messages API (`/v1/messages`、`/v1/messages/count_tokens`) 与 OpenAI Responses API (`/v1/responses`)，Anthropic SDK 客户端（含 Claude Code）可直接接入；鉴权同时接受 `Authorization: Bearer <token>` 与 `x-api-key: <token>`。
* **透传功能**: 支持流式 (Streaming) 和非流式响应。
* **入口唯一**: 所有模型都通过同一组 endpoint 访问，按 `model` 字段路由。

### 2.2 动态模型路由 (Routing)
* **路由规则**: 支持在配置文件中根据请求的 `model` 字段转发到不同的下游地址。
* **后端映射**: 每个模型名称精确匹配一个后端提供商、baseURL 或完整 URL 和 API Key。

### 2.3 自动格式转换
* **输入转换**: 上游 OpenAI 格式 → 转换为后端提供商的原生格式
* **输出转换**: 后端提供商格式 → 转换回标准 OpenAI 格式
* **流式支持**: 对流式响应逐块转换，不增加延迟
* **多提供商**: 原生支持 OpenAI, Anthropic, Gemini, Ollama 格式
* **OpenAI 兼容**: 对于声明兼容 OpenAI 的提供商，无需格式转换，直接透传

### 2.4 高性能 Token 统计
* **请求计算**: 转发前异步计算 Prompt Tokens。
* **流式计算**: 在不阻塞流的情况下，通过 SSE 拦截器实时累计 Completion Tokens。
* **无感统计**: 统计过程不应增加显著的响应延迟。
* **持久存储**: Token 统计结果持久化到 JSONL 文件便于后续分析。

### 2.5 轻量化配置管理
* **静态配置**: 通过 `config.yaml` 加载路由表。
* **资源占用**: 目标静态内存占用 < 20MB，处理延迟损耗 < 5ms（不含网络 IO）。

---

## 3. 非功能需求
* **高性能并发**: 基于 `Tokio` 异步运行时，支持数千个并发连接。
* **安全性**: 支持简单的 `Bearer Token` 校验，防止本地代理被非法外部访问。
* **可观测性**: 控制台实时输出每笔请求的模型名称、状态码及消耗的 Token 总数。
* **日志输出**: 同时输出到控制台和配置文件。
* **可靠性**: 格式转换失败时返回清晰错误信息，不崩溃。

---

## 4. 技术架构 (细化)

### 4.1 组件分层架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          Lumina-Proxy Architecture                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────┐   │
│  │  HTTP Server │ →  │ Auth Middle-  │ →  │  Request Router           │   │
│  │   (Axum)     │    │    ware       │    │                          │   │
│  └──────────────┘    └──────────────┘    └──────────────────────────┘   │
│                                    ↓                                      │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │              Format Conversion Layer                               │   │
│  │  • OpenAI → Provider Format (Outgoing) using provider SDK types   │   │
│  │  • Provider → OpenAI Format (Incoming)                             │   │
│  │  • Streaming-aware chunk-by-chunk conversion                       │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                    ↓                                      │
│  ┌──────────────────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │  Backend Selection       │ →  │ HTTP Client  │ →  │ Token Counter│   │
│  │  (from config)           │    │  (Reqwest)   │    │ (tiktoken-rs)│   │
│  └──────────────────────────┘    └──────────────┘    └──────────────┘   │
│                                    ↓                                      │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │              Response Interception & Incremental Token Counting     │   │
│  │  • Non-streaming: Count after completion                          │   │
│  │  • Streaming: Count on chunk arrival without blocking              │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                    ↓                                      │
│  ┌────────────────────┐      ┌────────────────────┐      ┌─────────────┐│
│  │  Structured Logging │  →   │ Token Persistence  │  →   │  Statistics ││
│  │  (Console + File)   │      │  (File-based JSONL) │      │  File       ││
│  └────────────────────┘       └────────────────────┘      └─────────────┘│
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### 4.1.1 组件职责表

| 组件 | 职责 | 关键依赖 |
|-----------|----------------|------------------|
| **HTTP Server** | 监听 incoming OpenAI 格式请求，处理连接生命周期 | `Axum`, `Tokio` |
| **Auth Middleware** | 如配置了 auth_token，验证 Bearer token | `Axum` middleware |
| **Request Router** | 从请求中提取 model name，匹配后端配置 | `Serde`, 静态配置 |
| **Format Conversion Layer** | OpenAI 与后端提供商之间的双向格式转换 | 使用各提供商 SDK 类型定义 |
| **HTTP Client** | 发送转换后的请求到后端，流式响应回传 | `Reqwest` with streaming |
| **Token Counter** | 发送前计算 prompt tokens，接收时累计 completion tokens | `tiktoken-rs` |
| **Response Interceptor** | 包装流式响应，增量计数 Token | `Tower` service |
| **Structured Logging** | 同时输出到控制台和文件，可配置级别 | `tracing`, `tracing-appender` |
| **Token Persistence** | 将 Token 统计追加写入换行 JSON 文件 | `tokio::fs` |

### 4.1.2 技术选型确认

| 组件 | 选型 | 理由 |
| :--- | :--- | :--- |
| **Runtime** | `Tokio` | 行业标准的异步执行引擎。 |
| **Web 框架** | `Axum` | 基于 Tower 抽象，对中间件支持极佳。 |
| **HTTP 客户端**| `Reqwest` | 功能完善，原生支持 `Stream` 转发。 |
| **Tokenizer** | `tiktoken-rs` | 针对 OpenAI 模型的极速分词器，对其他模型也有很好的近似。 |
| **配置解析** | `Serde` + `Yaml` | Rust 最强序列化框架。 |
| **日志** | `tracing` + `tracing-appender` | 结构化日志，支持文件轮转。 |
| **格式转换** | 官方 SDK 类型复用 | 利用官方维护的类型定义，减少手写错误，易于更新。 |

### 4.2 数据流

### 4.2.1 非流式请求流程

```
1. Client  → OpenAI Chat Completions Request → Server
2. Server  → Validate Authentication → Router
3. Router  → Extract model field → Find matching backend
4. Router  → Parse OpenAI request struct → Convert to provider request struct (via SDK)
5. Convert → Async token count prompt → Store prompt tokens → Send to backend
6. Backend  → Full response → Parse provider response → Convert to OpenAI format
7. Convert → Token count completion → Store completion tokens
8. Convert → Write statistics to log + file → Return response to client
9. Client  ← OpenAI-format response ← Server
```

**额外延迟目标**: 格式转换 + Token 计数 < 2ms

### 4.2.2 流式请求流程

```
1. Client  → OpenAI Chat Completions Request (stream: true) → Server
2. Server  → Validate Authentication → Router
3. Router  → Extract model field → Find matching backend
4. Router  → OpenAI format → Convert to provider request format
5. Converter → Token count prompt → Store prompt tokens → Send to backend
6. Backend  → Streaming chunks (SSE) → [Chunk Interceptor]
7. Interceptor 对每个 chunk:
   a. 解析 provider 格式 chunk
   b. 转换为 OpenAI 格式 chunk
   c. 将转换后的 chunk 转发给客户端（不等待计数）
   d. 提取 delta content → 增量 Token 计数 → 原子累加
8. 流结束时:
   a. 总计 Token 数已经就绪
   b. 写入统计到日志 + 文件
9. Client  ← OpenAI-format streaming chunks ← Server
```

**关键设计点**: Token 计数与客户端转发并行，不会阻塞流，延迟增加可忽略。

## 4.3 格式转换规则 (使用 SDK 类型)

### 4.3.1 Provider 支持矩阵

| 提供商类型 | 请求转换 | 响应转换 | 端点处理 |
|---------|---------|---------|---------|
| **openai** | 无需转换（原生） | 无需转换（原生） | 用户配置完整 URL 或 baseURL + path |
| **ollama** | 完整转换 | 完整转换 | 自动拼接 `/api/chat` 到 baseURL |
| **anthropic** | 完整转换 | 完整转换 | 用户配置 baseURL 自动拼接 `/v1/messages` |
| **gemini** | 完整转换 | 完整转换 | 用户配置 baseURL 自动拼接 path 并插入 model name |
| **openai-compatible** | 无需转换（兼容） | 无需转换（兼容） | 直接透传，用户配置完整 URL |

**openai-compatible**: 适用于任何声明兼容 OpenAI API 的服务（如 DeepSeek, 第三方兼容服务等）

### 4.3.2 OpenAI → Ollama (请求转出)

> 注：以下为代表性字段的映射示意，非穷举清单。完整的字段支持面（tools、vision、
> `top_k`、`seed`、`presence_penalty`、`frequency_penalty` 等）以 `src/convert.rs`
> 与 `tests/param_compat_tests.rs`、`tests/wire_format_tests.rs` 为准；无法映射的
> 参数会通过 `X-Lumina-Dropped-Params` 响应头显式报告，绝不静默丢弃。

| OpenAI 字段 | Ollama 等价字段 | 转换动作 |
|-------------|----------------|----------|
| `model` | `model` | 直接拷贝 |
| `messages[].role` | `messages[].role` | 直接拷贝 |
| `messages[].content` | `messages[].content`（图像进 `images[]`，仅 base64） | 转换 |
| `temperature` | `options.temperature` | 直接拷贝 |
| `top_p` | `options.top_p` | 直接拷贝 |
| `max_tokens` | `options.num_predict` | 字段重命名 |
| `stream` | `stream` | 直接拷贝 |
| `stop` | `options.stop` | 直接拷贝 |
| `presence_penalty` | `options.presence_penalty` | 直接拷贝 |
| `frequency_penalty` | `options.frequency_penalty` | 直接拷贝 |
| `tools` | `tools` | 结构转换 |

**示例**:

OpenAI 输入:
```json
{
  "model": "llama3",
  "messages": [{"role": "user", "content": "Hello!"}],
  "temperature": 0.7,
  "max_tokens": 100,
  "stream": true
}
```

转换为 Ollama:
```json
{
  "model": "llama3",
  "messages": [{"role": "user", "content": "Hello!"}],
  "temperature": 0.7,
  "num_predict": 100,
  "stream": true
}
```

### 4.3.3 Ollama → OpenAI (响应转回)

| Ollama 字段 | OpenAI 等价字段 | 转换动作 |
|-------------|----------------|----------|
| `model` | `model` | 直接拷贝 |
| `created_at` | `created` | ISO 时间转 Unix 时间戳 |
| `message.content` (非流) | `choices[0].message.content` | 提取到最终位置 |
| `delta.content` (流) | `choices[0].delta.content` | 移动到 delta 位置 |
| `done` | N/A (终止) | `true` 时发送 OpenAI `[DONE]` |
| `eval_count` | `usage.completion_tokens` | 如果可用直接使用 |
| `prompt_eval_count` | `usage.prompt_tokens` | 如果可用直接使用 |

**流式块转换**:
- Ollama 每个 chunk 带 `delta` 字段
- 每个 chunk 转为 OpenAI SSE chunk 放到 `choices[0].delta`
- `done: true` 最终 chunk 包含完整 `usage` 统计

### 4.3.4 OpenAI → Anthropic (请求转出)

> 注：代表性字段示意，非穷举。`tool_choice`、`top_k`、thinking 块、`cache_control`
> 等的完整映射见 `src/convert.rs`；无对应物的参数（如 `"none"` 型 `tool_choice`）
> 经 `X-Lumina-Dropped-Params` 显式报告。

| OpenAI 字段 | Anthropic 等价字段 | 转换动作 |
|-------------|-------------------|----------|
| `model` | `model` | 直接拷贝 |
| `messages[].role` | `messages[].role` | 转换: `user`/`assistant` 保留，`system` → 提取到 `system` 顶级字段 |
| `messages[].content` | `messages[].content` | 结构化块转换（含 `image`、`tool_use`、`tool_result`、`thinking`） |
| `temperature` | `temperature` | 直接拷贝 |
| `top_p` | `top_p` | 直接拷贝 |
| `max_tokens` | `max_tokens` | 直接拷贝 |
| `stream` | `stream` | 直接拷贝 |
| `stop` | `stop_sequences` | 重命名字段 |
| `tool_choice` | `tool_choice` | 语义映射 |
| `presence_penalty` / `frequency_penalty` | N/A | 丢弃（显式报告） |

**Anthropic endpoint**: `POST /v1/messages`

**System message 处理**: OpenAI 将 system 作为普通 message，Anthropic 顶级有 `system` 字段，提取合并。

### 4.3.5 Anthropic → OpenAI (响应转回)

| Anthropic 字段 | OpenAI 等价字段 | 转换动作 |
|----------------|-----------------|----------|
| `id` | `id` | 直接拷贝 |
| `model` | `model` | 直接拷贝 |
| `content[0].text` (non-stream) | `choices[0].message.content` | 提取 |
| `delta.text` (stream) | `choices[0].delta.content` | 移动到 delta 位置 |
| `usage.output_tokens` | `usage.completion_tokens` | 直接使用 |
| `usage.input_tokens` | `usage.prompt_tokens` | 直接使用 |
| `stop_reason` | `choices[0].finish_reason` | 映射转换 |

**流式块转换**:
- Anthropic 流式返回 `delta` 对象
- 每个 chunk 提取 `delta.text` 转换为 OpenAI delta format
- 最后一个 chunk 填入完整 usage 统计

### 4.3.6 OpenAI → Gemini (请求转出)

| OpenAI 字段 | Gemini 等价字段 | 转换动作 |
|-------------|----------------|----------|
| `model` | (in URL) | model 名插入 URL 路径 |
| `messages[].role` | `contents[].role` | `user` → `user`, `assistant` → `model` |
| `messages[].content` | `contents[].parts[].text` | 包装到 `parts[]` 数组 |
| `temperature` | `generationConfig.temperature` | 嵌套 |
| `top_p` | `generationConfig.top_p` | 嵌套 |
| `max_tokens` | `generationConfig.maxOutputTokens` | 重命名 + 嵌套 |
| `stream` | `alt=sse` | 处理在 URL |
| `stop` | `generationConfig.stopSequences` | 重命名 + 嵌套 |

**Gemini endpoint**: `POST /v1beta/models/{model}:streamGenerateContent?alt=sse`
- model name 从配置 model_name 获取，插入路径

### 4.3.7 Gemini → OpenAI (响应转回)

| Gemini 字段 | OpenAI 等价字段 | 转换动作 |
|-------------|-----------------|----------|
| `candidates[0].content.parts[0].text` (non-stream) | `choices[0].message.content` | 提取 |
| `candidates[0].content.parts[0].text` (stream) | `choices[0].delta.content` | 增量提取 |
| `usageMetadata.totalTokenCount` | `usage.total_tokens` | 使用总和（容错缺省） |
| `usageMetadata.promptTokenCount` | `usage.prompt_tokens` | 提取（可缺省） |
| `usageMetadata.candidatesTokenCount` | `usage.completion_tokens` | 提取（可缺省） |
| `finishReason` | `choices[0].finish_reason` | 转换映射 |

### 4.3.8 openai-compatible (透传)

对于标记为 `openai-compatible` 的后端（包括 DeepSeek 以及其他第三方兼容服务）:
- 请求无需转换，直接透传
- 响应无需转换，直接透传
- 只做 Token 计数和日志统计

## 4.4 配置文件格式 (完整细化)

```yaml
# 服务器配置
server:
  port: 8080
  host: "0.0.0.0"          # 默认: "0.0.0.0"
  auth_token: "local-secret-key"  # 可选，不设置则禁用认证
  # 以下超时项均为可选，括号内为默认值:
  # connect_timeout_secs: 10      # 连接上游超时
  # request_timeout_secs: 300     # 非流式请求总超时（流式不适用）
  # stream_idle_timeout_secs: 120 # 流式响应空闲超时
  # models_cache_ttl_secs: 60    # /v1/models 探测结果缓存秒数（0 禁用）
  # cors:                        # 可选，热重载生效
  #   enabled: true
  #   origins: ["http://localhost:3000"]   # ["*"] 允许所有来源
  #   methods: ["GET", "POST", "OPTIONS"]
  #   headers: ["Content-Type", "Authorization"]

# 日志配置
logging:
  level: "info"            # 级别: "trace", "debug", "info", "warn", "error"
  console: true            # 启用控制台输出
  file:
    enabled: true          # 启用文件日志
    path: "./lumina.log"   # 日志文件路径
    rotation: "daily"      # 轮转策略: "daily", "size", "never"
    #                       "size" 按大小轮转：达到 max_size_mb 后把当前文件挪为
    #                       <path>.1、<path>.2、...（保留 max_files 代），并开启新文件
    max_size_mb: 100       # 按大小轮转时的最大大小（仅 rotation: "size" 时使用）
    max_files: 5           # 保留最多多少个轮转文件

# 统计持久化配置（聚合 JSONL: 每 model+provider+upstream 一行，含分位数与 token 汇总）
statistics:
  enabled: true
  stats_file: "./stats.jsonl"          # 聚合统计文件路径（必填，当 enabled: true）
  aggregation_interval_secs: 60        # 聚合刷新间隔（秒，默认 60）
  # max_buffer_entries_per_key: 10000  # 单键缓冲上限，超过后分位数改由样本估算

# 路由配置
# 同一 model_name 可配置多条 route 作为加权 upstream：weight 加权随机选择，
# enabled: false 摘流，upstream_model 指定发往上游的别名。上游失败自动转移
# （retry 段控制，默认对 429/502/503/504 重试，指数退避）。
routes:
  - model_name: "gpt-4o"
    provider_type: "openai"          # openai | ollama | anthropic | gemini | openai-compatible
    base_url: "https://api.openai.com"
    api_key: "sk-xxxx"
    enabled: true

  - model_name: "claude-3-opus"
    provider_type: "anthropic"
    base_url: "https://api.anthropic.com"
    api_key: "sk-xxxx"
    enabled: true

  - model_name: "gemini-pro"
    provider_type: "gemini"
    base_url: "https://generativelanguage.googleapis.com"
    api_key: "xxxx"  # Gemini API key
    enabled: true

  - model_name: "deepseek-coder"
    provider_type: "openai-compatible"
    url: "https://api.deepseek.com/chat/completions"
    api_key: "sk-yyyy"
    enabled: true

  - model_name: "llama3:8b"
    provider_type: "ollama"
    base_url: "http://localhost:11434"  # Ollama 填写 base URL，自动拼接 /api/chat
    enabled: true
```

**配置说明**:
- 对于需要自动拼接 path 的提供商 (ollama, anthropic, gemini)，使用 `base_url`
- 对于 openai 和 openai-compatible，可以直接使用完整 `url`
- `api_key` 对本地服务（如 Ollama）可省略；`model_name` 精确匹配请求的 `model` 字段
- `use_native_responses: true` 可让支持 Responses API 的 openai-compatible 上游走原生端点

**校验**：`Config::validate()` 在加载与热重载前运行，无 endpoint 的 route、
`weight: 0`、`rotation: "size"` 但 `max_size_mb` 缺失、`max_files: 0`、启用统计但
缺 `stats_file` 等不一致组合都会被拒绝，旧配置继续生效。

**配置说明**:
- 对于需要自动拼接 path 的提供商 (ollama, anthropic, gemini)，使用 `base_url`
- 对于 openai 和 openai-compatible，可以直接使用完整 `url`

### 4.4.1 Rust 配置结构 (Serde)

> 以 `src/config.rs` 实际定义为准，以下为同步自实现的关键结构（省略字段注释）。
> 所有配置结构体均实现 `PartialEq`，供热重载对比与测试使用。

```rust
pub struct Config {
    pub server: ServerConfig,
    pub http_forward_proxy: Option<HttpForwardProxyConfig>,
    pub logging: LoggingConfig,
    pub statistics: StatisticsConfig,
    pub routes: Vec<RouteConfig>,
    pub retry: Option<RetryConfig>,   // 缺省即默认故障转移配置
    // 运行时字段（version / loaded_at）不参与反序列化
}

pub struct ServerConfig {
    pub port: u16,
    pub host: String,
    pub auth_token: Option<String>,
    pub proxy: Option<ProxyConfig>,            // 出站 HTTP(S) 代理
    pub cors: Option<CorsConfig>,              // 热重载生效
    pub connect_timeout_secs: Option<u64>,     // 默认 10
    pub request_timeout_secs: Option<u64>,     // 默认 300
    pub stream_idle_timeout_secs: Option<u64>, // 默认 120
    pub models_cache_ttl_secs: Option<u64>,    // 默认 60
}

pub struct LoggingConfig {
    pub level: String,
    pub console: bool,                 // 默认 false
    pub file: Option<FileLoggingConfig>,
}

pub struct FileLoggingConfig {
    pub enabled: bool,
    pub path: Option<String>,          // 默认 "./lumina.log"
    pub rotation: Option<RotationStrategy>, // 默认 Never
    pub max_size_mb: Option<u64>,      // rotation: "size" 时必填 >= 1
    pub max_files: Option<u32>,        // 默认 5；轮转文件保留数
}

pub struct StatisticsConfig {
    pub enabled: bool,
    pub stats_file: Option<String>,    // enabled: true 时必填
    pub aggregation_interval_secs: Option<u64>,       // 默认 60
    pub max_buffer_entries_per_key: Option<u64>, // 默认 10000，内存有界
}

pub struct RouteConfig {
    pub model_name: String,             // 精确匹配
    pub upstream_model: Option<String>, // 发往上游的别名
    pub provider_type: ProviderType,
    pub base_url: Option<String>,  // For providers that need auto-path
    pub url: Option<String>,       // For openai / openai-compatible
    pub api_key: Option<String>,   // 本地服务可省略
    pub use_native_responses: bool,
    pub weight: u32,               // 默认 1，>= 1
    pub enabled: bool,
}

pub enum ProviderType {
    OpenAi,
    Ollama,
    Anthropic,
    Gemini,
    OpenAiCompatible,
}

pub enum RotationStrategy {
    Daily,
    Size,   // 按 max_size_mb 真实按大小轮转，保留 max_files 代
    Never,
}
```

## 4.5 Token 计数方案

### 4.5.1 请求 / Prompt Token 计数

**算法**:
1. 请求解析转换后，提取所有 messages
2. 对每个 message，拼接 `role` + `content`
3. 使用 `tiktoken-rs` 选择对应编码:
   - OpenAI 模型: `cl100k_base` (精确)
   - Anthropic Claude: `cl100k_base` (良好近似)
   - Gemini 模型: `cl100k_base` (良好近似)
   - 其他模型: 默认使用 `cl100k_base` (误差在 1-2% 以内，可以接受)
4. 异步 spawn 计数任务，不阻塞发送（本身极快，< 1ms）
5. 发送到后端前等待计数完成，结果存储用于后续持久化

**近似处理说明**: 对于非 OpenAI 模型，没有官方分词器，使用 cl100k_base 给出的结果是很好的近似，满足统计需求。如果需要精确值，可以由用户在配置中指定编码。

### 4.5.2 流式响应 Token 计数

**核心挑战**: 不能把整个响应缓存在内存中，必须增量计数。

**算法**:
1. 每个 SSE chunk 到达并转换为 OpenAI 格式后:
   - 提取 delta `content`
   - **立即**将转换后的 chunk 转发给客户端
   - 异步对 delta content 做增量计数
   - 使用 `AtomicUsize` 原子加到运行总计
2. 流结束时，总计已经可用，直接持久化

**优点**:
- 客户端零额外延迟接收数据
- Token 计数与客户端接收并发进行
- 无论输出多长，内存占用保持恒定

**实现细节**:
- 使用 `AtomicUsize` 存储运行中的 completion token 计数
- 因为只有一个线程顺序处理 chunks，不需要锁
- 流完成时立即可用最终值

## 4.6 Token 统计持久化

### 4.6.1 文件格式: 换行分隔 JSON (JSONL)

按聚合窗口（默认 60s，`aggregation_interval_secs` 可调）写入，每行是一个
`model + provider + upstream` 键的聚合行（`AggregatedStats`）:

```json
{"period_start":"2026-11-30T01:32:44.603142894Z","period_end":"2026-11-30T01:32:45.603142894Z","model":"load","provider":"openaicompatible","upstream":"http://127.0.0.1:43499/v1/chat/completions","request_count":69,"success_count":69,"error_count":0,"avg_duration_ms":10605.1,"p50_duration_ms":10472.0,"p95_duration_ms":10972.0,"p99_duration_ms":10972,"avg_ttft_ms":null,"avg_tpot_ms":null,"total_prompt_tokens":483,"total_completion_tokens":207,"quantiles_sampled":true,"last_request_id":"...","client_error_count":0,"server_error_count":0,"retry_count":0}
```

- 分位数（p50/p95/p99）、TTFT、TPOT 按键聚合；上游 4xx/5xx 与重试次数单列，
  失败的转移尝试也各自成行，可在仪表盘上看到上游错误率
- 聚合窗口内单键缓冲超过 `max_buffer_entries_per_key`（默认 10000）时，
  计数与 token 汇总仍精确，分位数改由固定大小样本估算，该行标
  `quantiles_sampled: true`——内存占用有界
- `last_request_id` 是窗口内最近一个请求的 ID，可与日志及上游记录按 ID 串联
- 进程启动以来的实时聚合还通过 `GET /v1/admin/stats` 暴露（见 §4.1 仪表盘）

### 4.6.2 设计理由

- **JSONL**: 简单追加，无需重写整个文件，易于后续解析分析
- **一行一聚合键一窗口**: 按 `model + provider + upstream` 聚合后落盘，文件大小
  与请求数解耦，长跑不膨胀
- **内存有界**: 单键缓冲超限后分位数改由固定大小样本估算，精确计数不受影响
- **可直接处理**: 可以用 `grep` 和 `jq` 直接查询统计

### 4.6.3 性能优化

- **异步写入**: 聚合在后台任务中按周期刷盘，不阻塞请求处理
- **原子追加**: 每次写入原子性，不会造成日志损坏
- **缓冲有界**: 超限后降级为样本估算分位数，而不是无界增长（v0.3.x 修复）

### 4.6.4 数据查询示例

按日汇总 Token 使用量（字段名以实际 `AggregatedStats` 序列化为准）:
```bash
cat stats.jsonl | jq -s '
  group_by(.period_start[0:10]) |
  map({
    date: .[0].period_start[0:10],
    total_prompt: (map(.total_prompt_tokens) | add),
    total_completion: (map(.total_completion_tokens) | add),
    total_requests: (map(.request_count) | add)
  })
'
```

## 4.7 日志系统设计

### 4.7.1 架构

基于 Rust `tracing` 生态系统:

```
┌─────────────────────────────────────────────┐
│               tracing Events                 │
└─────────────────────────────────────────────┘
           ┌                           ┐
    ┌──────┴──────────┐       ┌────────┴──────┐
    │  Console Output  │       │   File Output  │
    └──────────────────┘       └────────────────┘
```

### 4.7.2 功能特性

- **双输出**: 可配置同时输出到控制台、文件，或只输出到一个
- **结构化日志**: 文件输出为 JSON 格式（tracing-subscriber json fmt），控制台为人类可读格式
- **日志轮转**: `rotation: "daily"`（tracing-appender）或 `"size"`（自实现
  `SharedRotatingWriter`：超过 `max_size_mb` 将旧代上移 `<path>.1`、`<path>.2`、…，
  保留 `max_files` 代，活动日志始终在配置的路径上），或 `"never"`
- **自动清理**: 超过 `max_files` 代的轮转文件自动删除

### 4.7.3 日志格式

**控制台输出** (对人类友好):
```
2025-04-20T12:34:56Z  INFO lumina::proxy: Request completed model=llama3:8b prompt_tokens=123 completion_tokens=456 total_tokens=579 duration_ms=1234 status=200
2025-04-20T12:35:15Z ERROR lumina::proxy: Backend request failed error="connection timeout"
```

**文件输出** (结构化 JSON):
```json
{"timestamp":"2025-04-20T12:34:56Z","level":"INFO","target":"lumina::proxy","message":"Request completed","model":"llama3:8b","prompt_tokens":123,"completion_tokens":456,"total_tokens":579,"duration_ms":1234,"status":200}
```

## 4.8 端到端示例: OpenAI → Ollama 流式

```
CLIENT (OpenAI format)
  ↓
{
  "model": "llama3",
  "messages": [{"role": "user", "content": "Hi!"}],
  "stream": true,
  "max_tokens": 100
}
  ↓
[Router] → 匹配 model "llama3" → provider=Ollama
  ↓
[转换 OpenAI → Ollama]
  ↓
{
  "model": "llama3",
  "messages": [{"role": "user", "content": "Hi!"}],
  "stream": true,
  "num_predict": 100
}
  ↓
[Token Counter] → 计数 prompt = 8 tokens → 存储
  ↓
发送到 http://localhost:11434/api/chat
  ↓
Ollama 流式返回 chunks:
{"model": "llama3", "delta": {"content": "Hel"}, "done": false}
  ↓
[Interceptor] → 转换 → 发送给客户端 → 计数 "Hel" = 1 token → 总计=1
  ↓
{"model": "llama3", "delta": {"content": "lo!"}, "done": true, "eval_count": 2}
  ↓
[Interceptor] → 转换 → 发送给客户端 → 计数 "lo!" = 1 token → 总计=2
  ↓
[Persistence] → 追加到 token_stats.jsonl
{"timestamp":"2025-04-20T...", "model":"llama3", "provider":"ollama",
 "prompt_tokens":8, "completion_tokens":2, "total_tokens":10, ...}
  ↓
[Logging] → 输出到控制台+文件: "Request completed ..."
  ↓
CLIENT (OpenAI format chunks):
data: {"id": "...", "model": "llama3", "choices":[{"delta": {"content": "Hel"}, ...}]}

data: {"id": "...", "model": "llama3", "choices":[{"delta": {"content": "lo!"}, ...}]}

data: [DONE]
```

## 4.9 非功能需求细化

| 指标 | 目标 | 实现途径 |
|--------|--------|---------------------|
| 静态内存占用 | < 20 MB | Rust + 精简依赖，无 unsafe 代码 |
| 单请求额外延迟 | < 5 ms (不含网络) | 格式转换使用 Serde 优化，Token 计数极速 |
| 并发连接 | > 10,000 | Tokio 异步运行时，连接池复用 |
| 持久化写入延迟 | < 10 ms | 缓冲异步写入，后台刷新 |
| 流式 Token 计数开销 | < 5% chunk 间隔时间 | 增量计数，不阻塞转发 |

---

## 5. 里程碑计划

> 本节为 PRD 初版的历史里程碑，已不再随实现更新。当前的能力现状与后续规划
> 以仓库根目录的 `ROADMAP.md` 为唯一事实源（§0 列已完成能力，§7 为迭代顺序），
> CHANGELOG.md 记录每次发版内容。

### 初版里程碑回颜（2026-04 计划，现均已完成）
- [x] 配置解析（YAML）
- [x] HTTP 服务器 + 基础认证中间件（Bearer + x-api-key 双形式）
- [x] 模型路由（精确匹配，现扩展为加权多 upstream）
- [x] 格式转换（OpenAI ↔ Ollama/Anthropic/Gemini，双向含流式）
- [x] Prompt Token 计数 + 流式 Completion Token 增量计数
- [x] 日志系统（控制台 + 文件输出，按日/按大小轮转）
- [x] 统计持久化（JSONL，现已升级为按键聚合 + 分位数）
- [x] 配置热重载（ArcSwap，含校验失败保留旧配置）
- [x] 请求重试 / 故障转移（加权洗牌，指数退避）
- [x] Anthropic Messages 与 OpenAI Responses 入站、多模态 vision、补充端点
  （embeddings / completions / audio 透传）
- [x] 统计仪表盘（/stats + /v1/admin/stats + tray 一键打开）、请求 ID 全链路追踪
- [ ] Prometheus 指标端点（规划中，见 ROADMAP §4.1）

---

## 6. 验收标准

1. **功能验收**
   - 客户端使用标准 OpenAI 格式请求不同模型，能正确路由到对应后端
   - Ollama/Anthropic/Gemini 后端能正确转换格式，返回标准 OpenAI 格式响应
   - openai-compatible 类型后端能直接透传
   - 流式和非流式请求都能正常工作
   - Token 计数误差 < 5%（对比官方计数）
   - 统计数据正确写入 JSONL 文件

2. **性能验收**
   - 静态内存占用 < 20MB
   - 单请求额外延迟 p99 < 5ms
   - 能支持 1000+ 并发连接

3. **可观测性验收**
   - 每个请求都有控制台日志
   - 日志同时输出到配置文件，并按配置策略正确轮转（daily / size / never）
   - 每个请求都有全链路 request ID（`x-request-id`），统计行可按 ID 关联日志
   - `GET /stats` 仪表盘可实时查看各上游请求量、错误率与耗时分位数

---

## 附录 A: 依赖清单 (Cargo.toml)

> 以仓库根目录 `Cargo.toml` 为准，以下为初版选型与现行核心依赖对照。

| 组件 | 初版选型 | 现状 |
|---|---|---|
| Web 框架 | `axum` | `axum 0.7` ✅ |
| Runtime | `tokio` | `tokio` (full features) ✅ |
| HTTP 客户端 | `reqwest` | `reqwest 0.12`（stream/json/gzip/rustls）✅ |
| 序列化 | `serde` + `serde_yaml` + `serde_json` | ✅ |
| Tokenizer | `tiktoken-rs` | `tiktoken-rs 0.5`（模型对应 BPE + cl100k 回退）✅ |
| 日志 | `tracing` 生态 | `tracing` + `tracing-subscriber`(json) + `tracing-appender` ✅ |
| 热重载 | — | `arc-swap`（配置与 stats writer 原子切换）✅ |
| 托盘 | — | `tray-icon` + `tao`（feature `tray`，非 Windows 可降级）✅ |
| 恒定时间比较 | — | `subtle`（auth token 比较）✅ |
| HTTP 正向代理 | — | 自实现 CONNECT 隧道（`hyper`）✅ |
```toml
# 初版依赖清单（历史存档，现行清单见 Cargo.toml）
[dependencies]
axum = "0.7"
tokio = { version = "1.0", features = ["full"] }
reqwest = { version = "0.12", features = ["stream", "json"] }
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
serde_yaml = "0.9"
tiktoken-rs = "0.5"
tracing = "0.1"
tracing-subscriber = { version = "0.3", features = ["env-filter", "json"] }
tracing-appender = "0.2"
thiserror = "1.0"
```
