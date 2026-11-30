#!/usr/bin/env bash
# Creates the fine-tuning environment with micromamba, e.g. in project storage on a JUWELS login node:
#   bash fine_tuning/setup_env.sh "$PROJECT/$USER/envs/finetune"
set -euo pipefail

PREFIX="${1:?usage: $0 <environment prefix>}"
set +u  # the micromamba hook reads unset variables
eval "$(micromamba shell hook --shell bash)"
if [[ ! -d "$PREFIX" ]]; then
  micromamba create -y -p "$PREFIX" -c conda-forge python=3.12
fi
micromamba activate "$PREFIX"
set -u
pip install --upgrade pip
pip install -r "$(dirname "${BASH_SOURCE[0]}")/requirements.txt"
