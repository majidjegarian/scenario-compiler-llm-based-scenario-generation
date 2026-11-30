#!/bin/bash
#SBATCH --job-name=pytorch-finetune
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --partition=booster
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# Multi-node fine-tuning in plain PyTorch on 2 nodes x 4 A100: one torchrun agent per node, one worker per GPU.
# Submit from the repository root; extra arguments go to fine_tuning/pytorch/train.py:
#   STRATEGY=ddp-lora  sbatch fine_tuning/slurm/pytorch_multinode.sbatch --data <dir>/xodr_dataset.json --lr 0.002 --lr-gamma 0.3
#   STRATEGY=fsdp-full sbatch fine_tuning/slurm/pytorch_multinode.sbatch --data <dir>/xosc_dataset.json --epochs 10 --bf16
# Env: BASE_MODEL (Llama-3.1-8B in HF format), FT_ENV (micromamba prefix)
set -euo pipefail

STRATEGY="${STRATEGY:-ddp-lora}"
BASE_MODEL="${BASE_MODEL:?set BASE_MODEL}"

set +u  # the micromamba hook reads unset variables
eval "$(micromamba shell hook --shell bash)"
micromamba activate "${FT_ENV:?set FT_ENV}"
set -u

export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TOKENIZERS_PARALLELISM=true

# Rendezvous on the first node through its InfiniBand interface (JSC: hostname + "i").
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)i"
MASTER_ADDR="$(nslookup "$MASTER_ADDR" | grep -oP '(?<=Address: ).*')"
export MASTER_ADDR MASTER_PORT=7010
# Keep NCCL and Gloo on InfiniBand; otherwise they may pick an interface the other node cannot reach.
export NCCL_SOCKET_IFNAME=ib0 GLOO_SOCKET_IFNAME=ib0

# torchrun_jsc (pip install torchrun_jsc) fixes torchrun's rendezvous host detection on JSC systems.
srun --cpu_bind=none bash -c "torchrun_jsc \
  --nnodes=$SLURM_NNODES \
  --nproc_per_node=gpu \
  --rdzv_backend=c10d \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  --rdzv_conf=is_host=\$(if ((SLURM_NODEID)); then echo 0; else echo 1; fi) \
  -m fine_tuning.pytorch.train --model $BASE_MODEL --strategy $STRATEGY $*"
