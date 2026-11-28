#!/usr/bin/env bash
# SuperServe installer: installs Ollama (if needed), the DeepSeek Coder model,
# and completes the pi integration.
#
#   ./install.sh                 # default model deepseek-coder-v2:16b
#   MODEL=deepseek-coder-v2:lite ./install.sh
set -euo pipefail

MODEL="${MODEL:-deepseek-coder-v2:16b}"
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== SuperServe installer ==="
echo "Model: ${MODEL}"

if ! command -v ollama >/dev/null 2>&1; then
  echo "Installing Ollama..."
  curl -fsSL https://ollama.com/install.sh | sh
else
  echo "Ollama already installed ($(ollama --version))."
fi

echo "Starting Ollama server..."
ollama serve >/dev/null 2>&1 &
sleep 2

echo "Pulling model ${MODEL}..."
ollama pull "${MODEL}"

echo "Installing the superserve command into the PATH..."
mkdir -p /tmp/superserve-bin
ln -sf "${SELF_DIR}/bin/superserve" "/tmp/superserve-bin/superserve"

echo
echo "=== Done. Quick sanity check ==="
"${SELF_DIR}/bin/superserve" doctor

echo
echo "Next steps:"
echo "  1. Add ${SELF_DIR}/bin to your PATH (or run ${SELF_DIR}/bin/superserve)."
echo "  2. Run: superserve pi-install"
echo "  3. In pi: /reload, then /model to pick the SuperServe model."
