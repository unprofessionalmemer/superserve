# SuperServe

**Local, zero-cost AI-assisted coding.** SuperServe runs a DeepSeek Coder model
entirely on your computer and wires it into the **pi** coding agent, so you get
AI-assisted coding without paying per-token API fees.

```
┌──────────────┐   OpenAI-compatible    ┌──────────┐   pull/serve   ┌────────────┐
│   pi agent   │ ─────────────────────▶ │ SuperServe│ ─────────────▶ │  Ollama    │
│  (local)     │    http://localhost:11434/v1      │                 │DeepSeek Coder│
└──────────────┘                        └──────────┘                 └────────────┘
```

## Requirements

- **Ollama** (installed automatically, or manually)
- A GPU or CPU with enough resources for the model (see below)
- **pi** coding agent

## Quick start

```bash
cd ~/.SuperServe

# 1. One-shot: starts backend, pulls the model, and configures pi:
./bin/superserve setup

# or separately:
./bin/superserve start       # start the Ollama server
./bin/superserve pull        # download the model
./bin/superserve pi-install  # write pi's models.json
./bin/superserve doctor      # health check
```

Then, inside pi:

1. Run `/reload` (or restart pi)
2. Run `/model` and select your SuperServe model
3. Or press `Ctrl+P` to cycle models to your SuperServe model

## CLI reference

```text
superserve doctor        Check the whole setup
superserve start         Start the Ollama model server
superserve stop          Stop the Ollama model server
superserve install       Install the Ollama backend
superserve pull --model  Download the model
superserve pi-install    Write pi's models.json integration
superserve setup         Full one-shot setup
superserve status        Show runtime status
superserve chat          Interactive chat (raw test)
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

## Choosing a model

DeepSeek Coder has several variants. Pick based on your VRAM:

| Model tag                | Size  | Fits 8GB VRAM |
|--------------------------|-------|---------------|
| `deepseek-coder:6.7b-instruct` | ~4GB  | ✅ comfortably |
| `deepseek-coder-v2:lite` | ~5.4GB| ✅ comfortably |
| `deepseek-coder-v2:16b`  | ~9GB  | ⚠️ tight / offloads to CPU |

Pass a model with `--model`:
```bash
./bin/superserve setup --model deepseek-coder:6.7b-instruct
```

## How pi integration works

pi accepts **OpenAI-compatible endpoints** through its `models.json` file
(`~/.pi/agent/models.json`). SuperServe's `pi-install` command writes this
config:

```json
{
  "providers": {
    "ollama": {
      "baseUrl": "http://localhost:11434/v1",
      "api": "openai-completions",
      "apiKey": "ollama",
      "models": [
        { "id": "deepseek-coder-v2:16b", "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 } }
      ]
    }
  }
}
```

All costs are declared **0**, making it genuinely zero-cost. The dummy API key
`ollama` is required by pi but ignored by Ollama.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m pytest tests/
```
