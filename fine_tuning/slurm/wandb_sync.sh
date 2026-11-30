#!/usr/bin/env bash
# Upload offline W&B runs from a login node; training jobs log offline because compute nodes have no internet.
#   WANDB_API_KEY=... bash fine_tuning/slurm/wandb_sync.sh checkpoints/
set -euo pipefail

wandb login
find "${1:-.}" -type d -name 'offline-run-*' -exec wandb sync {} +
