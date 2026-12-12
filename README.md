# SuperServe

**Local, zero-cost AI-assisted coding.** SuperServe runs a local coding model
entirely on your computer and wires it into the **pi** coding agent, so you get
AI-assisted coding without paying per-token API fees.

SuperServe includes a small **tool-call proxy** that sits between pi and the
model engine so pi can run commands and roam the filesystem.

```
┌──────────────┐  OpenAI-API   ┌──────────────┐  proxy/rewrite  ┌────────────┐
│   pi agent   │ ───────────▶ │  SuperServe  │ ───────────────▶ │  Ollama    │
│  (local)     │     :11435   │    proxy     │      :11434     │ local model│
└──────────────┘              └──────────────┘                 └────────────┘
```

## How the tool proxy helps

Ollama sometimes returns a model's tool call as raw JSON inside `content`
instead of the structured OpenAI `message.tool_calls` array that pi requires.
When that happens pi prints the JSON as text and never runs the command. The
SuperServe proxy buffers each response, detects the inline JSON tool call, and
rewrites it into proper `finish_reason: "tool_calls"` streaming format so pi
executes the tool and reads the result.

## Requirements

- **Ollama** (installed automatically, or manually)
- A GPU or CPU with enough resources for the model (see below)
- **pi** coding agent

## Quick start

```bash
# superserve is on your PATH, so you can run it from any directory
superserve up          # start the backend + proxy
superserve chat        # start a standalone chat
superserve ask "..."   # one-shot question
superserve doctor      # health check
```

Then, inside pi:

1. Run `/reload` (or restart pi)
2. Run `/model` and select your SuperServe model
3. Or press `Ctrl+P` to cycle models to your SuperServe model

## CLI reference

```text
# Start everything (server + proxy) with one command
superserve up             Start server + proxy
superserve down           Stop server + proxy
superserve go             Start everything, then begin a chat

# Use SuperServe directly (no pi needed)
superserve chat           Interactive chat REPL
superserve ask "question"  One-shot query

# Manage the engine
superserve start          Start the Ollama model server
superserve stop           Stop the Ollama model server
superserve serve          Start the tool-call proxy for pi (:11435)
superserve stop-proxy     Stop the tool-call proxy

# Install / configure
superserve install        Install the Ollama backend
superserve pull --model   Download the model
superserve pi-install     Write pi's models.json integration
superserve setup          Full one-shot setup
superserve status         Show runtime status
superserve doctor         Check the whole setup
```

### Standalone use (no pi)

`superserve chat` is a **full coding agent**, not just a chat. It talks to the
local model with a tool set — `bash`, `read`, `write`, `edit`, `ls` — so it can
run commands, browse and edit the filesystem, and answer in text, exactly like
pi but without pi involved. `edit` replaces one exact snippet in a file, so the
model can change a few lines without rewriting (and possibly mangling) the
whole file. It keeps conversation memory and slash commands:

```
/help    /clear    /model    /auto    /exit (or Ctrl+D)
```

Answers **stream** as the model writes them, so text appears word by word
instead of all at once at the end. Press **Ctrl+C** while SuperServe is
answering to stop the reply and get your prompt back. When there is nothing
to show yet — the model is loading, or it is writing out a tool call such as a
whole file — a `⋯ thinking 5s` / `⋯ preparing a tool call 12s` status line
counts up so you know it is still working. Raw tool-call JSON is never shown.

**SuperServe asks before it changes anything.** Before running a `bash`
command, writing a file or editing one, it shows you what it wants to do and
waits for an answer:

```
  SuperServe wants to edit demo.txt
    - beta
    + BETA
  Allow? [y]es / [n]o / [a]lways this session:
```

Pressing Enter means no. `a` allows everything for the rest of the session, and
`/auto` turns asking off and on. Pass `-y`/`--yes` to `chat`, `ask` or `go` to
skip the questions entirely. If there is no terminal to ask on (for example
`superserve ask ... < /dev/null` in a script) and `--yes` is not given,
commands and file changes are declined rather than run unattended. `read` and
`ls` never ask.

For something non-interactive, `superserve ask "..."` runs one agentic turn and
prints the answer:

```bash
superserve up
superserve ask "run ls in my home dir and tell me what's there"
superserve ask "create a file hello.py and write a hello-world program to it"
```

## Where Ollama lives

If installation via the official script fails (usually because `sudo`/
a root terminal is unavailable), SuperServe installs Ollama **user-locally**
under this project, with the binary at:

```text
~/.SuperServe/.ollama/bin/ollama
```

The CLI auto-detects this location, so `superserve start`/`status`/`doctor`
work whether Ollama is on your `PATH` or only in the project directory.

The `superserve` command itself is linked into `~/.local/bin` (which is on
`PATH`), so it can be run from any directory. `superserve pi-install` recreates
that link automatically.

Small local models can be over-eager to call tools, turning a simple text question
into an unexpected command or file write. To keep the behavior sane, SuperServe
ships a project instruction at `.pi/APPEND_SYSTEM.md` that steers the model to
answer normal questions in text and only use tools when the task truly needs to
inspect or change files, code, or the system.

For SuperServe to work that way in any working directory, the same guidance is
also written to your user-level pi config at `~/.pi/agent/APPEND_SYSTEM.md`.
(pi reads that file when it starts; run `/reload` or restart pi after adding it.)

## Choosing a model

SuperServe defaults to **`qwen2.5-coder:14b`** because it supports the **tool calls** that pi needs for agentic coding
(`read`, `bash`, `edit`, `write`, etc.) and is large enough to follow instructions reliably.

> ⚠️ **Why not deepseek-coder-v2:lite?**
> `deepseek-coder-v2:lite` on Ollama ships with only `completion`/`insert` capabilities and **no tool support**.
> pi's agentic coding depends on tools, so requests fail with `error: does not support tools`. A custom
> tool template removes that error but the base weights are not tool-trained and emit malformed tool calls.
> `qwen2.5-coder` is tool-capable out of the box and is an excellent fit for a coding agent.

| Model tag                | Size    | Tools | GPU fit (8GB VRAM)             |
|--------------------------|---------|-------|--------------------------------|
| `qwen2.5-coder:14b`      | ~9.0GB  | ✅    | partial, offloads to CPU (default) |
| `qwen2.5-coder:7b`       | ~4.7GB  | ✅    | fully on GPU, faster           |
| `deepseek-coder-v2:lite` | ~8.9GB  | ❌    | no pi agentic tool support     |
| `deepseek-coder-v2:16b`  | ~9GB    | ⚠️    | tight / offloads heavily       |

A smaller 7b model is available if you prefer speed over accuracy:
```bash
./bin/superserve setup --model qwen2.5-coder:7b
./bin/superserve pi-install --model qwen2.5-coder:7b
```

## How pi integration works

pi accepts **OpenAI-compatible endpoints** through its `models.json` file
(`~/.pi/agent/models.json`). SuperServe's `pi-install` command writes this
config:

```json
{
  "providers": {
    "ollama": {
      "baseUrl": "http://localhost:11435/v1",
      "api": "openai-completions",
      "apiKey": "ollama",
      "models": [
        { "id": "qwen2.5-coder:7b", "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 } }
      ]
    }
  }
}
```

Note the `baseUrl` points at the **SuperServe proxy on port 11435**, not Ollama
directly. The proxy rewrites inline tool calls so pi can run commands and read
files. All costs are declared **0**, making it genuinely zero-cost. The dummy
API key `ollama` is required by pi but ignored by Ollama.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m pytest tests/
```
