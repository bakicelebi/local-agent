# local-agent

A lightweight agentic AI assistant powered by local LLMs via [llama.cpp](https://github.com/ggml-org/llama.cpp). Runs entirely on your machine — no API keys, no cloud, no cost.

Includes an interactive CLI and a Telegram bot, both with tool use, thinking output, and approval prompts.

## Features

- **7 built-in tools**: `bash`, `read`, `write`, `edit`, `glob`, `grep`, `web_fetch`
- **Interactive approval**: write/bash/edit require user approval; read-only tools auto-approved
- **Thinking output**: see the model's internal reasoning (Gemma `<|think|>` mode)
- **Token stats**: per-step timing, tokens/sec, prompt cache hits, session totals
- **Telegram bot**: verbose real-time updates, inline keyboard approval, per-user sessions
- **Concurrent safe**: serialized LLM calls, per-user locks, no crashes on simultaneous messages

## Architecture

```
┌──────────────┐     ┌──────────────┐
│   agent.py   │     │telegram_bot.py│
│  (CLI TUI)   │     │  (Telegram)  │
└──────┬───────┘     └──────┬───────┘
       │                    │
       └────────┬───────────┘
                │
         ┌──────┴──────┐
         │   core.py   │
         │ tools, exec │
         │  LLM loop   │
         └──────┬──────┘
                │
      ┌─────────┴─────────┐
      │   llama-server    │
      │  (local model)    │
      └───────────────────┘
```

- **core.py** — shared tools, execution engine, and agent loop
- **agent.py** — interactive CLI with rich terminal UI, approval prompts, thinking panels, token stats
- **telegram_bot.py** — Telegram bot with inline keyboard approvals, verbose step-by-step updates, per-user conversation history

## Requirements

- Python 3.10+
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp`)
- A GGUF model with tool calling support (e.g. Gemma 4, Qwen 3, Mistral)

## Setup

### 1. Clone and install

```bash
git clone https://github.com/bakicelebi/local-agent.git
cd local-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start llama-server

Download a model and start the server. Example with Gemma 4 E4B:

```bash
llama-server \
  -hf HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive:Q4_K_M \
  --jinja \
  -c 16384 \
  -ngl 99 \
  --parallel 1 \
  --flash-attn on
```

Flags explained:
- `--jinja` — **required** for chat template and tool calling support
- `-c 16384` — context window (adjust based on your RAM)
- `-ngl 99` — offload all layers to GPU
- `--parallel 1` — single slot (best for single-user)
- `--flash-attn on` — faster attention

### 3. Run the CLI agent

```bash
python3 agent.py
```

Options:
```
--thinking    Enable model thinking/reasoning output
--yolo        Auto-approve all tool calls (no confirmation prompts)
--port 8080   llama-server port (default: 8080)
```

### 4. Run the Telegram bot

Create a bot via [@BotFather](https://t.me/BotFather) on Telegram, then:

```bash
python3 telegram_bot.py \
  --token "YOUR_BOT_TOKEN" \
  --allow "USER_ID_1,USER_ID_2" \
  --thinking
```

Options:
```
--token       Telegram bot token (required)
--allow       Comma-separated Telegram user IDs (empty = allow everyone)
--thinking    Enable model thinking mode
--port 8080   llama-server port (default: 8080)
```

Telegram commands:
- `/start` — intro and reset session
- `/reset` — clear conversation history
- `/yolo` — auto-approve all tools for the session
- `/status` — show session info

## Tools

| Tool | Description | Approval |
|------|-------------|----------|
| `bash` | Execute shell commands | Required |
| `read` | Read file contents with line numbers | Auto |
| `write` | Create or overwrite files | Required |
| `edit` | Find-and-replace in files | Required |
| `glob` | Find files by pattern (`**/*.swift`) | Auto |
| `grep` | Search file contents (uses `rg` if available) | Auto |
| `web_fetch` | Fetch URL content as text | Auto |

## CLI Screenshots

```
╭──────────────────────────────────────────────────╮
│ Local Agent                                      │
│ llama.cpp + Gemma 4 E4B | Tools: bash, read,     │
│ write, edit, glob, grep, web_fetch | thinking    │
╰──────────────────────────────────────────────────╯

> find all swift files related to browser

step 1 | 5.3s | 10.4 tk/s | prompt=1052 completion=55 | session: 1107
  glob **/*.swift in .
    -> 5411 chars
step 2 | 10.9s | 21.5 tk/s | prompt=1138 completion=235 | session: 2480
  read app/talavo/Features/Browser/Views/BrowserScreen.swift
    -> 298 chars
```

## How it works

1. Your message is sent to the local LLM via llama-server's OpenAI-compatible API
2. If the model decides to use a tool, it returns a structured tool call
3. The tool call is shown to you for approval (CLI: y/n/a prompt, Telegram: inline buttons)
4. The tool is executed and the result is fed back to the model
5. Steps 2-4 repeat until the model produces a final text response

The agent loop runs up to 15 steps per message. The Jinja chat template in the GGUF model handles tool formatting automatically via `--jinja`.

## Recommended models

Models with native tool calling support work best:

- **Gemma 4 E4B** (7.5B) — good balance of speed and capability
- **Qwen 3** (7B-14B) — strong tool use
- **Mistral 3** (7B) — fast, reliable for simple tasks

Use Q4_K_M or Q5_K_M quantizations for best speed/quality tradeoff on consumer hardware.

## License

MIT
