# Lumina-Proxy Roadmap

> 基线：`main` @ d4dba4c（2026-11-27）。本文档基于对 `src/`、`tests/`、CI、`install.sh`、`prd.md` 的实际核对编写，
> 每条都标注了现状证据与涉及文件，不写"想象中的需求"。

---

## 0. 先看清家底：已经做完的（不用再排期）

`prd.md` 第 5 节的勾选框已过期，实际能力远多于其中记录：

| 能力 | 状态 | 位置 |
|---|---|---|
| 五类 provider（openai / ollama / anthropic / gemini / openai-compatible）双向转换 + 流式逐块转换 | 已上线 | `src/convert.rs`、`src/proxy/streaming.rs`、`src/proxy/non_streaming.rs` |
| 加权多 upstream 路由（同 model_name 多条 route，`weight` 加权随机，`enabled:false` 摘流，`upstream_model` 别名） | 已上线 | `src/config.rs`（`pick_backend_for_model` / `select_weighted_backend`） |
| 三套入站协议：Chat Completions、Responses API、Anthropic Messages（含 SSE 与 tool_use 转换） | 已上线 | `src/proxy/handlers.rs`、`src/proxy/messages.rs`、`src/proxy/responses_convert.rs` |
| 鉴权：`Authorization: Bearer` + `x-api-key` 双形式 | 已上线 | `src/auth.rs` |
| 热重载（ArcSwap）+ 配置校验失败保留旧配置 + 变更需重启项告警 | 已上线 | `src/proxy/handlers.rs:reload_config_handler` |
| 聚合统计（p50/p95/p99、TTFT、TPOT，按 model+provider+upstream，JSONL） | 已上线 | `src/stats.rs` |
| 独立 HTTP 正向代理（CONNECT 隧道、端口白/黑名单、Proxy-Authorization、并发上限） | 已上线 | `src/http_proxy/` |
| CORS、出站 HTTP(S) 代理、日志控制台/文件双输出、托盘（Win/mac/Linux，headless 自动降级） | 已上线 | `src/main.rs`、`src/logging.rs`、`src/tray.rs` |
| 跨平台 CI + Arch 构建 + 一键 systemd 安装脚本 | 已上线 | `.github/workflows/`、`install.sh` |

**已完成（2026-11-27，`v0.2.0`）**：pending commit 已推送、版本已切 `v0.2.0` 并打 tag，§1 的 P0 全部修完并通过端到端验证。
修的过程中 e2e 又抓出 2 个 roadmap 原本没记录的严重缺陷，见下方「§1.4 / §1.5」。

---

## 1. P0 — 真 bug：功能"看起来支持，实际走不通"

这三条是**配置能写、日志能起、请求必然失败**的坑，优先于一切新功能。

### 1.1 `provider_type: anthropic` / `gemini` 上游鉴权 header 错误

- **现状**：所有出站请求统一写 `Authorization: Bearer <key>`
  （`src/proxy/non_streaming.rs:35`、`src/proxy/streaming.rs:119`、`src/proxy/handlers.rs:253`、`src/proxy/responses_convert.rs:498`）。
  Anthropic 官方要求 `x-api-key` + `anthropic-version`；Gemini 要求 `x-goog-api-key`（或 `?key=`）。直连官方端点必 401。
- **方案**：抽 `fn auth_headers(route) -> Vec<(HeaderName, String)>`，按 `ProviderType` 分派；
  Anthropic 补 `anthropic-version: 2023-06-01`，Gemini 用 `x-goog-api-key`。四处调用点全部替换。
- **涉及**：`src/convert.rs` 或新建 `src/proxy/auth_headers.rs`、上述 4 个文件。
- **验收**：新增单测断言各 provider 的出站 header 组合；对官方 Anthropic/Gemini 端点各跑一次真实请求。

### 1.2 Gemini 非流式请求打到了 SSE 端点

- **现状**：`build_backend_url`（`src/proxy/url.rs:42`）对 Gemini **永远**返回
  `/v1beta/models/{model}:streamGenerateContent?alt=sse`，而 `handle_non_streaming`
  （`src/proxy/non_streaming.rs:147`）拿到后直接 `response.json()` 解析 → SSE 正文必然解析失败 → 502。
- **方案**：URL 构建增加 `stream` 维度，非流式走 `:generateContent`；或按 `gemini generateContent` 单独分支。
- **涉及**：`src/proxy/url.rs`、`src/proxy/handlers.rs`、`src/proxy/messages.rs`、`src/proxy/non_streaming.rs`。
- **验收**：本地起一个 mock Gemini SSE/JSON 双端点，跑通 stream/non-stream 两条路径（见 3.1 的测试基建）。

### 1.3 `use_native_responses` 分支完全不写统计

- **现状**：`src/proxy/handlers.rs:206-325` 直通 Responses 时既不累计 token 也不 `write_metric`，
  该路径的流量在 `stats.jsonl` 里完全消失（`grep RequestMetrics` 在该区间为 0）。
- **方案**：流式路径用与 `streaming.rs` 相同的 `IncrementalTokenCounter` 包装；非流式直接取 `usage`。
- **验收**：该分支的请求能在 `stats.jsonl` 中出现对应行。

---

### 1.4 Gemini 全部结构体说 snake_case，而 API 是 camelCase ✅ 已修
- **现状**：`src/types.rs` 的 11 个 Gemini 结构体无 `rename_all`，`generationConfig` / `functionDeclarations` / `usageMetadata` / `finishReason` 全部解析不到 → 请求发出 Gemini 不认的字段，响应 token 恒为 0。
- **修复**：全部加 `#[serde(rename_all = "camelCase")]`；usage/candidates 字段改为容错解析（`#[serde(default)]`，安全过滤回复没有 usageMetadata）。
- **测试**：`tests/wire_format_tests.rs` 用真实 Gemini 载荷断言，并反向断言 snake_case 不得泄漏。

### 1.5 统计功能整体是死的 ✅ 已修
- **现状**：`StatsWriter::start_aggregation_task()` 定义了但**从未被调用**，`stats.jsonl` 永远不会生成——prd 里的"统计持久化"从来没有真正跑起来过。
- **修复**：`main.rs` 启动时调用，`reload_config_handler` 在热重载启用统计时也调用。
- **测试**：`tests/regression_tests.rs` 端到端等一次 flush 后断言文件内容。

### 1.6 配置校验缺口 ✅ 已修
- 无任何 endpoint（`url`/`base_url` 都缺）的 route、`weight: 0` 的 route，过去能加载成功、首个请求才 500；现在 `validate()` 直接拒绝。

---

## 2. P1 — 可靠性（v0.3.0 主线）

### 2.1 上游失败没有故障转移 ✅ done
- **做了**：`Config::ordered_candidates_for_model`（权重洗牌，首个与 `pick_backend_for_model` 一致）+ `src/proxy/failover.rs::with_failover`。
- **重试判定**：连接错误 / 2xx 但 body 不可用（如 HTML 假 200）/ `retry_on_status`（默认 429,502,503,504）→ 重试；400/401/404 等 4xx → 不重试（每个上游都会同样拒绝）。
- **流式**：同一套逻辑，但**只在响应开始流出前**。这靠类型保证——handler 的所有失败路径都在返回 body 之前返回 `Err`。
- **配置**：全局 `retry.{enabled,max_retries,retry_on_status,backoff_ms,backoff_max_ms}`（指数退避封顶）。
- **测试**：5 条 e2e（503 转移、连接拒绝转移、流式转移、400 不重试、全失败仍报错）+ 12 条单测。逐个注入 bug 验证过测试有效。

### 2.2 客户端超时策略缺失 ✅ done
- **做了**：`build_client` 加 `connect_timeout`（默认 10s）+ `request_timeout`（默认 300s）；流式**不用**总超时（会掐断长流），改用 `stream_idle_timeout_secs`（默认 120s）在 `unfold` 里 `tokio::time::timeout` 包住每次 `next()`。
- **配置**：`server.{connect_timeout_secs,request_timeout_secs,stream_idle_timeout_secs}`。
- **测试**：不可路由地址 1s 内失败（不继承 5s 总超时）、挂死上游 1s 内变 502。
- **未做**：SSE 心跳 `: ping`（客户端侧保活，非可靠性必需），留待后续。

### 2.3 `/v1/models` 串行拉取且无缓存 ✅ done
- **做了**：`futures_util::future::join_all` 并发探测 + `src/proxy/models_cache.rs` 60s TTL 缓存（`ProxyState.models_cache`，热重载置空）。
- **配置**：`server.models_cache_ttl_secs`（默认 60，0 = 禁用）。
- **测试**：6 个模型各延迟 150ms，总耗时 <600ms（串行需 ~900ms）——注入串行实现后该测试确实失败；3 次 `/v1/models` 只打 1 次上游；热重载后拿到新模型列表。

### 2.4 统计缓冲区无上限 ✅ done
- **做了**：单 key 上限 `statistics.max_buffer_entries_per_key`（默认 10000）。超限后该 key 切换为仅累加：
  - **仍然精确**：请求数、成功/失败数、token 总数、平均耗时、TTFT/TPOT 均值；
  - **改为估算**：p50/p95/p99，用固定大小均匀随机样本（reservoir sampling，算法 R）计算，样本量上限 10000；
  - 该行写 `quantiles_sampled: true`，避免把估算当精确值读。
- **降级告警**：越过上限的那一刻按 key 打一条 `warn`（不是每条请求都打）。
- **验收**：API 层 `buffer_stats()` 可观测；e2e 用 500 并发请求 + limit 5 验证有界且计数精确；单测覆盖"-- 上限、reservoir 无偏、key 独立限额。
- **顺带发现并修复一个真实的 per-request 内存泄漏**：`count_prompt_tokens` 每次调用 clone 整个 BPE 词表，3000 请求让 RSS 涨 ~150MB 且不回落。改为借用后同样负载只涨 ~30MB，8000 请求后持平。详见 CHANGELOG。

### 2.5 启动路径不校验配置 ✅ done
- **做了**：`main.rs` 改用 `Config::load_and_validate`。非法配置在启动时即以具名错误退出，不再等到首个请求。
- **现状**：`main.rs:34` 用 `Config::load_from_file`（不校验），只有热重载走 `load_and_validate`。非法配置（port=0、weight=0、route 为空）能启动成功再到运行期出问题。
- **方案**：启动统一走 `load_and_validate`；同时加 `lumina --check-config <path>` 干跑校验（见 4.2）。

---

## 3. P1 — 兼容性（v0.4.0 主线）

### 3.1 端到端测试基建 ✅ 已done（2026-11-27）
- **做了**：路由与状态组装从 `main.rs` 抽到 `src/server.rs`（`build_client` / `build_state` / `build_router`），集成测试因此能起**真实** router。
- **harness**（`tests/common/mod.rs`）：`MockUpstream` 按各 provider 真实 wire 格式应答并**记录每个请求**（路径/header/body），`TestServer` 起 Lumina 真实实例。记录功能是关键——只有它能断言"发给上游的鉴权头/URL 对不对"。
- **覆盖**：5 provider × {stream, non-stream}、三套入站协议等价性、鉴权四态、错误传播（404/5xx/HTML 假 200）、`/v1/models` 去重、加权路由分布、`enabled:false` 摘流、热重载生效、非法配置保留旧配置、统计落盘。共 19 条。
- **反向验证**：把 v0.2.0 修的 4 个 bug 逐个重新注入，确认测试各自失败——这套基建不是摆设。
- **顺带抓到 1 个新 bug**：非流式统计用本地 tiktoken 估算 prompt tokens（记为 1），而响应体里上游真实值是 11。已改为优先用上游 `usage`。

### 3.2 流式 usage 语义不符合 OpenAI 规范 ✅ 已 done（2026-11-30）
- **已做**：解析 `stream_options.include_usage`；上游**未**给 usage 时，在 `[DONE]` 前补 `choices: []` 收尾块；上游已给（openai-compatible 透传）则不再合成，真值优先。
- **顺带抓到并修掉一个更严重的旧 bug**：`is_first_chunk` 是**每次 poll** 的状态而非**每帧**，而一个 TCP 包里常有多帧 → 每一帧的 `usage` 都被本地估算覆写，上游真值（34/13/47）被毁成 1/0/1。改为帧处理完即翻转。
- **验证**：真机 `deepseek-insightst` 收尾帧为上游真实 `34/13/47`，无重复覆盖帧；e2e 两条（合成路径 / 不覆盖路径）均带反向验证。

### 3.3 请求参数覆盖不全 ✅ done
- **`max_completion_tokens`**：贯通全链路，入口 `output_token_limit()`（新字段优先、`max_tokens` 兜底），出口按 provider 映射（Ollama `num_predict`、Anthropic `max_tokens`、Gemini `maxOutputTokens`、openai-compatible 原样）。顺带修掉 Gemini `generationConfig` 只在 temperature/top_p/stop 存在时才生成、导致单独设长度上限被丢的问题。真机验证：`max_completion_tokens: 64`/`2000` 分别精确得到 64/2000 completion tokens 且 `finish_reason: length`。
- **其余参数**：`n`、`seed`、`top_k`、`logprobs`/`top_logprobs`、`logit_bias`、`parallel_tool_calls`、`user`、`metadata`、`store`、`prediction`、`presence_penalty`/`frequency_penalty` 全部进入 `OpenAIChatRequest`；未识别字段由 `#[serde(flatten)] extra` 兜住，不再无声蒸发。
- **按 provider 能力映射**（`src/proxy/dropped_params.rs`）：`n`→Gemini `candidateCount`；`seed`→Ollama/Gemini；`top_k`→Ollama/Gemini/Anthropic；`reasoning_effort`→Anthropic `thinking.budget_tokens`；`tool_choice`→Anthropic（`required`→`any`、对象→`Tool{name}`）；penalties→Ollama `options`。
- **丢弃可观测**：做不到的参数写入 `X-Lumina-Dropped-Params` 响应头（逗号分隔）并打 debug 日志。`tool_choice: "none"` 这类"字段能映射但值无法表达"的情况单独标注。openai/openai-compatible 是原样透传，不产生该头。
- **顺手修掉的旧 bug**：Ollama 的 `temperature`/`top_p`/`num_predict`/`stop` 原先发在**顶层**，而 Ollama 只读 `options.*`——所有采样参数实际一直无效。现改为 `options` 对象（`OllamaOptions`），> 测试 `ollama_puts_every_sampling_field_in_options` 断言 wire 上顶层不得出现这些键。
- **测试**：`tests/capability_tests.rs` 18 条（解析、各 provider 出口 wire 格式、丢弃报告正误）+ `tests/e2e_tests.rs` 3 条（响应头端到端、透传 provider 无头且参数确实到达上游、Ollama 实收 `options`）。5 次反向注入全部被抓。
- **遗留**：`logprobs`/`logit_bias` 目前对 openai-compatible 只是透传，不解析响应里的 `logprobs` 结构（保持原样返回，不影响使用）。

### 3.4 多模态（vision）当前被拍平 ✅ done（2026-12-01）
- **做了**：`MessageContent::Array` 保留结构化 parts（不再拍平为字符串）；按 provider 转换图像块——openai-compatible 原样透传 `image_url`，Anthropic 出口转 `image` + base64 `source`（data URL 解出 MIME 与 payload；http URL 无法表达则报错），Gemini 转 `inlineData`（base64）/`fileData`（http URL），Ollama 转 `images` 数组（仅 base64，http URL 报错）。
- **Anthropic 入站**：`/v1/messages` 的 `"image"` 块增加解析分支（base64 source 转 data URL 的 `image_url` part，url source 保留），不再是 `grep '"image"'` 为空；`tool_result` 内嵌图像无 OpenAI 表达形式，显式报错。
- **不支持图像的 provider 显式报错**：新增 `ProxyError::UnsupportedContent` → `AttemptFailure::Rejected` → 422（而非静默丢图）；失败时模型的其他类型上游仍可 failover（图像在 vision 上游才有意义，与“请求侧”错误不重试的规则区分开）。Anthropic 入站收到 422 时回 Anthropic 形态错误。
- **Responses API**：`input_image` parts 不再被拍平丢图，转成 `image_url` parts 进入同一条链路。
- **验收**：`tests/vision_tests.rs` 13 条——openai/anthropic/gemini/ollama 四条 route 的出口 wire 格式（MockUpstream 记录）、Anthropic 入站 image 块双向、tool_result 内图像拒绝、Responses `input_image`、流式带图、URL 图从 anthropic 向 vision-capable 上游 failover。反向断言：不支持的 provider 422 且上游零请求。

### 3.5 Anthropic 入站能力补齐 ✅ done（2026-12-01）
- **做了**：入站 `tool_choice` 双向映射（`any` ↔ `required`、命名 tool 双向、`none` 无等价时由 `dropped_params` 报告）；入站 `top_k`（Anthropic `top_k` / Gemini `topK`）与 `metadata`（透传到 Anthropic 出站，新增该字段）；`thinking`（顶层配置 + 消息内 thinking 块）映射到 `reasoning_effort`——精确 budget 无法在 OpenAI 形态的中间格式存活，量化为档位，thinking 上游由此真正开思考；`cache_control` 以原始 blocks 形式往返（system 块保留原样，同构 provider 收到完整注解）。
- **顺带修复的工具轮次断裂**：OpenAI → Anthropic 出站补齐 `tool_calls` → `tool_use`、`tool` 消息 → `tool_result`（此前多轮工具对话发给 Anthropic 上游会丢掉所有工具调用，上游当作从未调用过工具继续答）。
- **流式修复**：真实 Anthropic SSE 的 `id`/`model` 只在 `message_start` 帧——旧结构每帧必填，导致除首帧外全部解析失败被静默丢弃；改为事件形态全可选，空帧跳过不再以错误块透出。`thinking_delta` 计入 output tokens 并以 thinking 块转发给 Anthropic 客户端（OpenAI 侧为 `delta.reasoning`）。
- **验收**：Claude Code 的 tool_choice / thinking 场景跑通。`tests/wire_format_tests.rs` +8（真实 Claude Code 载荷入站 → 各 provider 出站 wire 断言、cache_control 往返、tool 对话往返、真实 SSE 帧形态）；`tests/vision_tests.rs` +6 e2e（MockUpstream 记录 wire：thinking/top_k/metadata/tool_choice/cache_control 到 anthropic 上游、top_k 到 gemini、named tool_choice 到 openai、tool 对话往返、thinking_delta 流式转发）。全量 209 测试绿。

### 3.6 补充端点 ✅ done（2026-12-02）
- **做了**：`/v1/embeddings`、`/v1/completions`（legacy SDK）、`/v1/audio/transcriptions`（multipart）三个补充端点，全部「按 route 透传 + 统计」，不做格式转换——请求体除 `model` 别名改写外原样到达上游，上游响应（含错误体与状态码）原样返回。
- **路由诚实**：仅 openai / openai-compatible 且配置了 `base_url` 的 route 可服务（URL 由 base_url 拼端点路径）；anthropic/gemini/ollama route 收到透传请求回 **422** 并指名限制，不做静默转换；failover 规则照常（模型的其他 OpenAI 形态上游仍可接管）。
- **multipart 处理**：音频上传按原 boundary 与 Content-Type 转发；因路由依据的 `model` 表单字段在 SDK 生成体中位于文件部分**之后**（openai-python 先 file 后 model），真流式不可行——采用 64MB 有界缓冲（高于主流音频 API 自身的 25MB 上限），超限回具名 422 而非无界缓冲；`model` 字段在缓冲区内做精确字节级改写，不触碰二进制文件部分。
- **统计**：透传请求与其他端点同样落 stats.jsonl（model 维度为端点路径，优先采用上游 `usage`，embeddings 估 `input`/`prompt` 的 prompt tokens；transcription 非 verbose 模式如实记 0）。
- **验收**：`tests/passthrough_tests.rs` 16 条——embeddings/completions 对 openai-compatible 的 wire 透传与 alias 改写、anthropic route 422 且上游零请求、anthropic→openai-compatible failover、上游错误透传、auth 四态、404/400/422 错误信息、multipart 逐字节转发与 model 别名改写、统计落盘（上游 usage 优先）。全量 230 测试绿。

---

## 4. P2 — 可观测与运维（v0.5.0）

### 4.1 Prometheus `/metrics` + `/healthz`
- PRD v0.2 列了指标端点，目前无。暴露：请求总数/错误数（按 model+provider+upstream）、延迟直方图、TTFT、in-flight 连接数、重试次数、上游 4xx/5xx 分布。
- `/healthz` 返回进程存活；`/readyz` 做上游可达性抽查（可选开关）。
- **注意**：`/metrics` 与 `/healthz` 必须加入 auth 白名单或单独端口，避免被 `auth_token` 挡住又被公网扫到。

### 4.2 CLI 子命令
- 现在只有 `lumina [config_path]`，无 `--version`、无 `--check-config`、无 reload 客户端。
- 目标：`lumina run|check|reload [--config path]`；`check` 做 YAML 解析 + 校验 + route 冲突/重复 model 报告，退出码可进 CI。

### 4.3 请求 ID 与访问日志 ✅ 已修（S3）
- **现状**：`x-request-id` 硬编码 `req_{pid}`（`src/proxy/messages.rs:170`），一个进程内所有请求同 ID，无法排障；其余端点无 request id。
- **方案**：入站读 `x-request-id`/`X-Request-Id`，没有则生成 ULID/UUID；注入 tracing span，出站带上；响应回写。
- **验收**：一条请求的「入站 → 路由决策 → 上游 → 统计落盘」日志能用同一个 ID `grep` 串起来。
- **修复（2026-12）**：`src/proxy/request_id.rs` 中间件统一处理——入站读 `x-request-id`（可见 ASCII ≤128B，非法则重新生成），生成格式 `{timestamp:08x}-{counter:04x}-{pid:04x}`（进程内原子计数器，不引新依赖）；tracing span `request` 覆盖全 handler 链（含 auth 拒绝的响应也带 ID）；所有端点（chat 流/非流、Responses、Anthropic Messages、embeddings/completions/audio 透传、models 探测）经 `apply_auth` 出站时带上该头；`stats.jsonl` 聚合行新增 `last_request_id`。e2e 断言：客户端 ID 原样回写并转发上游、生成 ID 在响应头/上游记录/统计行三处一致、同进程两请求不共 ID。

### 4.4 成本核算
- 现只有 token，没有钱。加 `pricing` 配置（按 model 或 provider 的 input/output 单价，支持货币与单位），在 `AggregatedStats` 里加 `cost` 字段。
- 验收：`stats.jsonl` 能直接 `jq` 出「今天花了多少钱」。

### 4.5 热重载覆盖缺口
- 已查明**不能**热重载、但目前只靠 warnings 提示的：`server.port/host`、`logging.*`、`server.proxy`、`http_forward_proxy.host/port/enabled`、**CORS 配置**（`main.rs:253` 在启动时固化，热重载静默无效，且 `reload_config_handler` 连 warning 都没给）。
- 方案：CORS 改为按请求读配置的中间件（或至少补 warning）；其余项在 `/v1/admin/config` 增加 `restart_required` 字段供外部自动化判断。

### 4.6 日志轮转的诚实性
- `rotation: "size"` + `max_size_mb` 实际走的是 daily 轮转（`src/logging.rs:90` 注释已承认），配置项等于骗人。要么真按大小轮转（换 `tracing-appender` 或自己包 writer），要么删掉该配置项并在 `validate()` 报错。

---

## 5. P2 — 交付与分发

| 项 | 现状 | 目标 |
|---|---|---|
| Release 版本 | 停在 `v0.1.0`，功能已远超 | 先切 `v0.2.0`（Anthropic API + 转发代理 + 加权路由），之后每个 P1 阶段一个 tag |
| CHANGELOG | 无 | 加 `CHANGELOG.md`，release workflow 自动取段 |
| Docker 镜像 | CI 只 build，不 push（`docker.yml` 无 registry） | 推 `ghcr.io/dovics/lumina-proxy`，多架构（amd64 + arm64） |
| ARM Linux | `install.sh:76` 只支持 x86_64，其他架构直接 die | 增加 `aarch64-unknown-linux-gnu` 产物与 install.sh 分支（树莓派/ARM 云主机场景） |
| Docker Compose | `volumes` 挂 `./config.yaml.local`，与 `.gitignore` 的 `*.local` 不冲突但示例缺失 | 补一份 `config.yaml.local.example` 或改用环境变量覆盖 |
| 一键安装 | systemd 单元已有 `NoNewPrivileges`/`ProtectSystem=full` | 补 `RestrictAddressFamilies`、`PrivateTmp`、`MemoryMax` 建议值，并支持 `--check` 自检 |

---

## 6. 后续（v1.0 方向）— 多租户与治理

现状是"单 token 全权限"：`server.auth_token` 只有一个，任何人拿到就能用所有 model。真实团队场景必然需要：

1. **多 API Key**：`api_keys: [{token, name, allowed_models, rpm, monthly_token_budget}]`，`auth_middleware` 解析出身份并注入 `Extensions`。
2. **按 key 的配额与限流**：滑动窗口 RPM/TPM + 月度 token 预算，超限返 429 + `Retry-After`。
3. **按 key 的用量视图**：`stats.jsonl` 增加 `api_key_name` 维度，`/v1/admin/usage?key=` 聚合查询。
4. **模型访问控制**：key 不在 `allowed_models` 内的请求直接 404（不暴露 model 存在性）。
5. （可选）**响应缓存**：`temperature=0` + 相同 prompt 的短 TTL 缓存，省 upstream 钱。

这一步会动 `Config`、`auth.rs`、`stats.rs` 三个核心模块，建议等 2.x 的可靠性/兼容性稳定后再开，并且**先写设计文档**（沿用 `docs/superpowers/specs/` 的格式）。

---

## 7. 建议的迭代顺序

| 阶段 | 内容 | 出口标准 |
|---|---|---|
| **S0 ✅ 已完成** | 推 pending commit；切 `v0.2.0` 并打 tag；修 §1.1–§1.6 六个缺陷 | 五个端点路径（含 anthropic 入站与 native responses 双模式）端到端验证通过；统计三行落盘；clippy/test/fmt 全绿 |
| **S1（v0.3.0）** | §3.1 e2e 基建 → §2.1 故障转移 → §2.2 超时 → §2.3 models 并发缓存 → §2.4/2.5 | 压测无挂死；failover 有 e2e 覆盖 |
| **S2（v0.4.0）** | §3.2 usage 规范 ✅ → §3.3 参数补齐 ✅ → §3.4 多模态 ✅ → §3.5 Anthropic 补齐 ✅ → §3.6 补充端点 ✅ | OpenAI/Anthropic 官方 SDK 直连无感 |
| **S3（v0.5.0）** | §4.1 metrics → §4.3 request id ✅ → §4.5/4.6 热重载与日志诚实性 → §5 分发 | Grafana 面板可查；ARM 有产物 |
| **S4（v1.0）** | §6 多租户（先设计文档） | 设计评审通过后再拆实现 |

---

## 附：本次核对发现但暂不排期的小项

- ~~`auth.rs:48` token 用 `==` 比较，非恒定时间~~ ✅ 已换 `subtle`（主鉴权与
  forward proxy 鉴权两处，2026-12）。
- ~~`default_max_files` / `max_size_mb` 等配置项在 `validate()` 里没有交叉校验~~
  ✅ 已修：`rotation: size` 缺 `max_size_mb`、`max_files: 0` 随配置诚实性修复落地，
  启用统计缺 `stats_file` 也在加载时报错（2026-12）。
- ~~`prd.md` 第 5 节勾选框与第 4.4 节配置示例都已过期~~ ✅ 已对齐（2026-12）：
  勾选框改为完成态并指向 ROADMAP §0，配置示例与 Rust 结构、JSONL 模式同步自实现。
- **测试策略的教训**：旧测试全在 Rust 里构造结构体，因此「字段名与 wire 格式不一致」「任务从未被 spawn」这类缺陷永远测不出来。v0.3.0 的 e2e 基建（§3.1）优先级应高于其它兼容性工作。
