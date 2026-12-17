# llm-cost-watch

[English](README.md)

**llm-cost-watch** 是一个零依赖的 Python 命令行工具（附带轻量 SDK），用于统计大模型的 **Token 用量与费用**、估算提示词成本，并通过适合 CI/Cron 的退出码**执行预算告警**。

- 纯 Python **3.9+**，仅使用标准库，无任何运行时依赖。
- 解析 **JSONL** 与 **CSV** 用量日志，兼容 OpenAI、Anthropic、Gemini、DeepSeek 的原始响应格式。
- 可通过轻量级本地 **HTTP 代理**或 **Python SDK** 记录用量。
- 内置主流 OpenAI、Anthropic、Gemini、DeepSeek 模型价格表，支持用自定义 JSON 覆盖。

## 功能

| 子命令 | 说明 |
| --- | --- |
| `report` | 按模型、项目、日期或服务商汇总 Token 与费用（表格或 `--json`）。 |
| `budget` | 按总额 / 每日 / 每月上限检查花费。超支退出码为 `1`，否则为 `0`（含警告）。 |
| `estimate` | 估算文本、文件或标准输入的 Token 数与费用，可指定一个或多个模型。 |
| `models` | 列出价格表，可按服务商或名称过滤。 |
| `proxy` | 运行本地 HTTP 代理，转发请求并把 Token 用量写入 JSONL。 |

## 安装

```bash
git clone https://github.com/Mahoro-Kano/llm-cost-watch.git
cd llm-cost-watch
pip install .
llm-cost-watch --version
```

不安装直接运行：

```bash
PYTHONPATH=src python3 -m llm_cost_watch --help
```

## 快速开始

```bash
# 查看价格表
llm-cost-watch models

# 费用报表（传入目录会加载其中所有 .jsonl/.csv 文件）
llm-cost-watch report examples/
llm-cost-watch report examples/usage.jsonl examples/usage.csv --by project
llm-cost-watch report examples/ --by date --json

# 预算检查：未超支退出 0，超支退出 1
llm-cost-watch budget examples/ --limit 10
llm-cost-watch budget examples/ --limit 0.001; echo $?   # -> 1

# 估算提示词的 Token 与费用
llm-cost-watch estimate examples/sample_prompt.txt --model gpt-4o --model claude-sonnet-4 --output-tokens 300
```

## 日志格式

JSONL 的每一行（或 CSV 的每一行）代表一次请求，字段名会被灵活识别：

| 字段 | 可识别的键名 |
| --- | --- |
| 时间 | `timestamp`、`created_at`、`date`、`time` 等（ISO-8601、`Z`/时区偏移、秒或毫秒时间戳） |
| 模型 | `model`、`model_name`、`modelVersion` |
| 服务商 | `provider`（缺省时根据模型名推断） |
| 输入 Token | `input_tokens`、`prompt_tokens`、`promptTokenCount`，以及嵌套的 `usage` / `usageMetadata` |
| 输出 Token | `output_tokens`、`completion_tokens`、`candidatesTokenCount` |
| 缓存输入 | `cached_input_tokens`、`prompt_tokens_details.cached_tokens`、`cache_read_input_tokens`、`prompt_cache_hit_tokens`、`cachedContentTokenCount` |
| 项目 | `project`、`app`、`workspace`（默认 `default`） |
| 费用 | `cost_usd`、`cost` —— 存在时直接使用，否则按价格表计算 |

说明：

- Anthropic 格式中 `input_tokens` 不含缓存 Token，因此会把 `cache_read_input_tokens` 与 `cache_creation_input_tokens` 计入输入总数。llm-cost-watch 自己写入的记录带有 `"_normalized": true`，不会重复调整。
- 缓存输入 Token 视为输入 Token 的一部分，在已知缓存价格时按缓存价计费。
- 格式错误的行会被跳过，并在 stderr 输出警告。
- 带时区的时间戳会先转换为 UTC，再按天/月分组。

## 命令说明

`report` 与 `budget` 的通用选项：`--since YYYY-MM-DD`、`--until YYYY-MM-DD`、`--model TEXT`、`--project NAME`、`--provider NAME`、`--pricing PATH`、`--json`。日志参数可以是文件、目录，或用 `-` 表示标准输入。

### `report`

```bash
llm-cost-watch report LOG... [--by model|project|date|provider] [过滤选项] [--json]
```

### `budget`

```bash
llm-cost-watch budget LOG... [--limit USD] [--daily-limit USD] [--monthly-limit USD] [--warn-ratio 0.8] [过滤选项] [--json]
```

至少需要指定一个上限。每项检查的状态为：`OK`、`WARNING`（花费 ≥ `warn-ratio` × 上限）或 `EXCEEDED`（花费 > 上限）。

退出码：`0` 表示 OK 或 WARNING，`1` 表示 EXCEEDED，`2` 表示参数或输入错误。

### `estimate`

```bash
llm-cost-watch estimate [FILE...|-] [--text TEXT] [--model MODEL ...] [--all] [--output-tokens N] [--pricing PATH] [--json]
```

Token 数为启发式估算（英文/代码约每 4 个字符 1 个 Token，中日韩文字约每字 1 个 Token），不能替代服务商的分词器。默认模型为 `gpt-4o`。

### `models`

```bash
llm-cost-watch models [--provider openai|anthropic|gemini|deepseek] [--search TEXT] [--pricing PATH] [--json]
```

### `proxy`

```bash
llm-cost-watch proxy [--host 127.0.0.1] [--port 8787] [--log usage.jsonl] [--upstream https://api.openai.com] [--project NAME] [--pricing PATH] [--quiet]
```

把 SDK 的 base URL 指向代理即可，例如 OpenAI 使用 `base_url="http://127.0.0.1:8787/v1"`。路由规则：

- 默认转发到 `--upstream`。
- 路径前缀 `/openai`、`/anthropic`、`/gemini`（或 `/google`）、`/deepseek` 会选择对应服务商的公开 API，并在转发前去掉该前缀。
- 请求头 `X-LLM-Upstream: <base-url>` 可为单次请求覆盖上游地址（适合网关或本地服务）。
- 请求头 `X-LLM-Project: <name>` 指定写入日志的项目名。

带用量信息的 JSON 与 SSE 流式响应会被记录；错误响应只转发、不记录。代理会把 API 凭证转发给上游但不会保存它们；请仅绑定在本机地址上。

## 自定义价格

使用 `--pricing custom_pricing.json` 或设置环境变量 `LLM_COST_WATCH_PRICING`。价格单位为每 1,000,000 Token 的美元数。覆盖内容会合并进内置价格表，因此可以只覆盖单个字段。

```json
{
  "currency": "USD",
  "models": {
    "gpt-4o": {"provider": "openai", "input_per_1m": 2.0, "cached_input_per_1m": 1.0, "output_per_1m": 8.0},
    "my-local-llm": {"provider": "local", "input_per_1m": 0.05, "output_per_1m": 0.1},
    "deepseek-chat": {"output_per_1m": 0.9}
  }
}
```

也支持直接以模型名为键的扁平对象。别名：`input`/`prompt`、`output`/`completion`、`cached_input`/`cache_read`。带日期的快照名（如 `gpt-4o-2024-08-06`）会匹配最长的已知模型前缀（`gpt-4o`）。

内置价格为近似的公开标价，请以服务商实际价格为准。

## Python SDK

```python
from llm_cost_watch import UsageLogger, record_usage

logger = UsageLogger("usage.jsonl", project="chatbot")

response = client.chat.completions.create(...)   # OpenAI 或任一受支持的服务商
logger.log_response(response)                    # 自动识别服务商、模型与用量
logger.log_response(response, provider="anthropic")

logger.log(model="deepseek-chat", input_tokens=1200, output_tokens=300, cached_input_tokens=800)

record_usage(model="gpt-4o", input_tokens=100, output_tokens=20, project="demo")
```

`extract_usage_from_response(payload)` 可从 OpenAI、Anthropic、Gemini、DeepSeek 的响应（字典、JSON 字符串或 SDK 对象）中提取标准化用量。默认日志路径可通过 `LLM_COST_WATCH_LOG` 设置。

## 在 CI / Cron 中做预算告警

GitHub Actions：

```yaml
- name: Check LLM budget
  run: |
    llm-cost-watch budget usage.jsonl --monthly-limit 50 --warn-ratio 0.8
```

Cron（失败时通知）：

```cron
0 9 * * * cd /srv/llm && llm-cost-watch budget usage.jsonl --daily-limit 5 || echo "LLM budget exceeded" | mail -s "LLM budget alert" ops@example.com
```

机器可读输出：

```bash
llm-cost-watch budget usage.jsonl --limit 20 --json
```

## 开发

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m build   # 可选，需要 build 包
```

参见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [CHANGELOG.md](CHANGELOG.md)。

## 许可证

[MIT](LICENSE) © 2026 llm-cost-watch contributors
