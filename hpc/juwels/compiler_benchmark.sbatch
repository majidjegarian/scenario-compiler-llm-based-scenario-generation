#!/bin/bash
#SBATCH --job-name=scenario-compiler
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --partition=booster
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# Runs one benchmark stage on a Booster node (4x A100 40 GB). Use develbooster for short tests.
#   sbatch hpc/juwels/compiler_benchmark.sbatch generation [scenario_dir] [out_dir]
#   sbatch hpc/juwels/compiler_benchmark.sbatch completion <generation_dir> [scenario_dir]
# Submit from the repository root.
set -euo pipefail
source hpc/juwels/env.sh

STAGE="${1:?stage: generation or completion}"
shift

# One Ollama server for the node; spread large models (e.g. 70B) over all four GPUs.
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OLLAMA_SCHED_SPREAD=1
ollama serve > "ollama-$SLURM_JOB_ID.log" 2>&1 &
OLLAMA_PID=$!

# GPU utilization and memory every 5 s, for sizing later jobs.
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total \
  --format=csv -l 5 > "gpu-usage-$SLURM_JOB_ID.csv" &
SMI_PID=$!
trap 'kill $SMI_PID $OLLAMA_PID 2>/dev/null || true' EXIT
sleep 10

case "$STAGE" in
  generation) srun scripts/benchmark_generation.sh "$@" ;;
  completion) srun scripts/benchmark_completion.sh "$@" ;;
  *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
