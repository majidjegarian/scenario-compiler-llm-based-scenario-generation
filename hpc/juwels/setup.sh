#!/usr/bin/env bash
# One-time setup on a JUWELS login node; compute nodes have no internet access.
#   jutil env activate -p <project>
#   bash hpc/juwels/setup.sh "llama3.1:latest llama3.1:70b"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip
pip install -e "$REPO_DIR"

# Ollama binary without root: unpack the release archive into project storage.
if ! command -v ollama >/dev/null; then
  mkdir -p "$OLLAMA_DIR"
  curl -fsSL https://ollama.com/download/ollama-linux-amd64.tgz | tar -xz -C "$OLLAMA_DIR"
fi

# Pull the models with a temporary server on the login node.
ollama serve > "$OLLAMA_DIR/serve.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID' EXIT
sleep 5
for model in ${1:-llama3.1:latest llama3.1:70b}; do
  ollama pull "$model"
done
ollama list
