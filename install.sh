#!/usr/bin/env bash
# SuperServe installer: sets up SuperServe's Python environment, makes sure
# Ollama and a coding model are present, and configures pi.
#
# Usage:
#   ./install.sh                  # ornith:9b to chat, mimo-v2.6 for helpers and images
#   MODEL=qwen2.5-coder:14b ./install.sh
#   HELPER_MODEL= ./install.sh    # skip the helpers' model
#
# Ollama is installed user-locally under ~/.SuperServe/.ollama on Linux so it
# works without a root/sudo terminal, and with Homebrew on macOS.
set -euo pipefail

MODEL="${MODEL:-ornith:9b}"
HELPER_MODEL="${HELPER_MODEL-mimo-v2.6}"
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_BIN="${SELF_DIR}/.ollama/bin/ollama"

echo "=== SuperServe installer ==="
echo "Model: ${MODEL}${HELPER_MODEL:+ (helpers and images: ${HELPER_MODEL})}"
echo "Project dir: ${SELF_DIR}"

ensure_ollama() {
  if [[ -x "${LOCAL_BIN}" ]] || command -v ollama >/dev/null 2>&1; then
    echo "Ollama already installed."
    return
  fi
  # SuperServe knows how on each system: the Linux build for this CPU into
  # .ollama (no sudo), or Homebrew on macOS.
  "${SELF_DIR}/bin/superserve" install   # exits with an error if it can't
}

ensure_python_env() {
  echo "Setting up SuperServe's Python environment (.venv)..."
  if [[ ! -x "${SELF_DIR}/.venv/bin/python" ]]; then
    python3 -m venv "${SELF_DIR}/.venv"
  fi
  "${SELF_DIR}/.venv/bin/pip" install --quiet --upgrade pip
  "${SELF_DIR}/.venv/bin/pip" install --quiet -e "${SELF_DIR}"
  echo "Python environment ready."
}

ensure_python_env
ensure_ollama

echo "Starting Ollama server..."
"${SELF_DIR}/bin/superserve" start

echo "Pulling model ${MODEL}..."
"${SELF_DIR}/bin/superserve" models pull "${MODEL}"
if [[ -n "${HELPER_MODEL}" && "${HELPER_MODEL}" != "${MODEL}" ]]; then
  echo "Pulling model ${HELPER_MODEL} (helpers and images)..."
  "${SELF_DIR}/bin/superserve" models pull "${HELPER_MODEL}" \
    || echo "Couldn't download ${HELPER_MODEL}; the chat works without it. Later: superserve models pull ${HELPER_MODEL}"
fi

echo
echo "=== Writing pi integration ==="
"${SELF_DIR}/bin/superserve" models use "${MODEL}"
"${SELF_DIR}/bin/superserve" pi install --model "${MODEL}"

echo "=== Making superserve available everywhere ==="
mkdir -p "${HOME}/.local/bin"
ln -sf "${SELF_DIR}/bin/superserve" "${HOME}/.local/bin/superserve"
echo "Linked superserve into ${HOME}/.local/bin"

echo "=== Starting tool proxy ==="
"${SELF_DIR}/bin/superserve" proxy start || true

echo
echo "=== Done. Sanity check ==="
"${SELF_DIR}/bin/superserve" doctor

echo
echo "Next steps:"
echo "  1. In pi: run /reload, then /model to select the SuperServe model."
echo "  2. Or just run: superserve   (chat with the agent in any folder)"