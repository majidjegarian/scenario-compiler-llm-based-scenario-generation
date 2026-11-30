#!/usr/bin/env bash
# Shared environment for the compiler on JUWELS Booster; sourced by setup.sh and the batch jobs.
# Ollama and its models live in project storage, because $HOME has a small quota.

export PROJECT_DIR="${PROJECT_DIR:-${PROJECT:?run 'jutil env activate -p <project>' first}/$USER}"
export OLLAMA_DIR="${OLLAMA_DIR:-$PROJECT_DIR/ollama}"
export OLLAMA_MODELS="$OLLAMA_DIR/models"
export PATH="$OLLAMA_DIR/bin:$PATH"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO_DIR
export VENV_DIR="${VENV_DIR:-$REPO_DIR/.venv}"
if [[ -f "$VENV_DIR/bin/activate" ]]; then
  source "$VENV_DIR/bin/activate"
fi
