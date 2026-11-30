#!/bin/bash
#SBATCH --job-name=torchtune-lora
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --partition=booster
#SBATCH --time=02:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# LoRA fine-tuning with torchtune on one Booster node (4x A100 40 GB). Submit from the repository root:
#   TARGET=xosc FORMAT=json sbatch fine_tuning/slurm/torchtune_lora.sbatch
#   TARGET=xodr sbatch fine_tuning/slurm/torchtune_lora.sbatch epochs=50 gradient_accumulation_steps=1
# Extra arguments are passed to torchtune as config overrides.
# Env: BASE_MODEL (Llama-3.1-8B in HF format), DATA_DIR (build_dataset.py output), FT_ENV (micromamba prefix)
set -euo pipefail

TARGET="${TARGET:-xosc}"
FORMAT="${FORMAT:-json}"
BASE_MODEL="${BASE_MODEL:?set BASE_MODEL}"
DATA_DIR="${DATA_DIR:?set DATA_DIR}"
OUT_DIR="${OUT_DIR:-checkpoints/${TARGET}_${FORMAT}}"

set +u  # the micromamba hook reads unset variables
eval "$(micromamba shell hook --shell bash)"
micromamba activate "${FT_ENV:?set FT_ENV}"
set -u

# srun does not inherit --cpus-per-task from sbatch on recent Slurm versions.
export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
# Compute nodes are offline.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

srun tune run --nproc_per_node 4 lora_finetune_distributed \
  --config fine_tuning/torchtune/llama3_1_8b_lora_distributed.yaml \
  checkpointer.checkpoint_dir="$BASE_MODEL" \
  tokenizer.path="$BASE_MODEL/original/tokenizer.model" \
  dataset.source="$FORMAT" \
  dataset.data_files="$DATA_DIR/${TARGET}_dataset.$FORMAT" \
  output_dir="$OUT_DIR" \
  metric_logger.name="${TARGET}_4gpu_${FORMAT}" \
  "$@"
