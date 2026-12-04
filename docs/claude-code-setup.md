# 用 Claude Code 接入 Lumina-Proxy

本机 lumina 以 systemd 用户服务运行：`~/.local/bin/lumina ~/.config/lumina/config.yaml`，
监听 `0.0.0.0:30001`，鉴权 token 为 `config.yaml` 里的 `server.auth_token`。

## 端点

| 用途 | 路径 |
|---|---|
| Anthropic Messages API | `POST /v1/messages` |
| Anthropic 计数 | `POST /v1/messages/count_tokens` |
| OpenAI 兼容 | `POST /v1/chat/completions` |

鉴权同时接受 `x-api-key: <token>` 和 `Authorization: Bearer <token>`。

## Claude Code 配置（~/.claude/settings.json）

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:30001",
    "ANTHROPIC_AUTH_TOKEN": "<server.auth_token>",
    "ANTHROPIC_MODEL": "glm-insightst",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "glm-insightst",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "glm-insightst",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "deepseek-insightst",
    "ANTHROPIC_SMALL_FAST_MODEL": "deepseek-insightst",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "131072",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "16384",
    "API_TIMEOUT_MS": "600000",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "NO_PROXY": "127.0.0.1,localhost",
    "DISABLE_TELEMETRY": "true",
    "DISABLE_COST_WARNINGS": "true"
  },
  "theme": "auto"
}
```

说明：

- `ANTHROPIC_BASE_URL` 只写到端口，Claude Code 自己拼 `/v1/messages`。
- 三个 `ANTHROPIC_DEFAULT_*_MODEL` 都指向 `glm-insightst`，这样 `/model opus|sonnet|haiku`
  切换不会打偏；haiku（后台小任务）用 `deepseek-insightst` 更省。
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS` 必须显式设置：非官方模型名 Claude Code 无法自动推断窗口，
  否则按 1M 处理并报 `unrecognized_model`。该提示可忽略，不影响功能。
- `NO_PROXY` 里的 `127.0.0.1` 必须有，否则本机请求会被外部 HTTP 代理劫持。

## 验证

```bash
curl -s http://127.0.0.1:30001/v1/messages \
  -H "x-api-key: <token>" -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  -d '{"model":"glm-insightst","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}'

claude -p "Reply with exactly: OK"
```

## 注意

- 当前 `routes` 里 `kimi-insightst` 的上游 `Kimi-K2.7-Code` 已下线，已改为该节点现存的
  `deepseek-flash`；如需 Kimi 模型请先在 `https://kimi-prod.insightst.com/v1/models` 确认名称。
- 上游 `api_key` 写在 `~/.config/lumina/config.yaml`（仓库里的 `config.yaml` 只放占位符），不要提交真实密钥。
- 上游模型带思维链（如 GLM-5.3-Flash）：`max_tokens` 太小会被思考吃光、正文为空，
  Claude Code 侧保持 `CLAUDE_CODE_MAX_OUTPUT_TOKENS` ≥ 16384 即可。
- DeepSeek V4.1 网关对 `reasoning_effort` 只接受 `low/high/xhigh/max`，收到 OpenAI
  标准档位 `medium` 会直接 400。`/v1/messages` 把 Claude Code 的 thinking 请求映射为
  `medium`，因此 DeepSeek 系 route 需要配置 `reasoning_effort_override: { medium: "high" }`：

  ```yaml
  routes:
    - model_name: "deepseek-insightst"
      provider_type: "openai-compatible"
      url: "https://ds-prod.insightst.com/v1/chat/completions"
      reasoning_effort_override:
        medium: "high"
      enabled: true
  ```

  配置后热加载即可生效（`POST /v1/admin/reload-config`）。
- **截图类工具 + text-only 模型**：Claude Code 里截图、Read 图片、MCP 工具返回的
  图会以 `tool_result` 内嵌 image 块在下一轮回传。默认 `prefer_promote` 会把图
  提升为紧随 tool 消息的 user 消息发给上游——vision 模型能真正看到图；text-only
  模型则必须声明 `vision: false`，首次请求即占位成功，零试错：

  ```yaml
  routes:
    - model_name: "glm-insightst"
      provider_type: "openai-compatible"
      url: "https://example.com/v1/chat/completions"
      vision: false                        # text-only 模型务必声明；vision 模型可省略
      # tool_image_fallback: "prefer_promote"  # 默认值，可显式写出
      enabled: true
  ```

  - 缺省（`prefer_promote`）：图提升为紧随 tool 消息的 user 消息；上游是否真能收图
    由 `vision` 声明或出站 wire 形态判定。响应头带
    `X-Lumina-Dropped-Params: tool_result.image->user`。
  - `vision: false`：图替换为 `[image omitted: ...]` 占位文本放进 tool 消息，模型知道
    有图被省略及原因；响应头带 `...->placeholder`。
  - `tool_image_fallback: "placeholder"`：与 `vision: false` 同效的显式写法（占位转发）。
  - `tool_image_fallback: "reject"`：422，整条对话断掉（旧行为的显式写法）。
  - 未声明 `vision` 的 text-only openai-compatible 上游会收到提升的图，可能 400 或
    静默忽略——这类 route 请显式声明 `vision: false`。
  改完热加载即可（`POST /v1/admin/reload-config`）。
- 换二进制后需 `systemctl --user restart lumina`；仅改 routes 可 `POST /v1/admin/reload-config` 热加载。
