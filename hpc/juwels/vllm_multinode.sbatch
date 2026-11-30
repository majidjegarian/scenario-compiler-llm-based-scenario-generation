#!/usr/bin/env bash
#SBATCH --job-name=vllm-405b
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --partition=booster
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# Serves Llama-3.1-405B (fp16) with vLLM on 8 nodes x 4 A100 40 GB:
# tensor parallel inside a node (NVLink), pipeline parallel across nodes (InfiniBand).
# Rank 0 exposes the OpenAI-compatible API on port 8000, checks it with one request and shuts all ranks down.
#   MODEL_PATH=/p/.../Llama-3.1-405B sbatch hpc/juwels/vllm_multinode.sbatch
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to a local model snapshot}"
TEMPLATE_PATH="${TEMPLATE_PATH:-$MODEL_PATH/llama3_template.jinja}"
VLLM_VENV="${VLLM_VENV:-$(pwd)/.venv-vllm}"
NNODES="$SLURM_JOB_NUM_NODES"
# JSC: the hostname with suffix "i" resolves to the InfiniBand interface.
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)i"
MASTER_PORT=7010
LOG_DIR="$(pwd)/vllm-logs-$SLURM_JOB_ID"
STOP_FILE="$LOG_DIR/STOP"
mkdir -p "$LOG_DIR"
export MODEL_PATH TEMPLATE_PATH VLLM_VENV NNODES MASTER_ADDR MASTER_PORT LOG_DIR STOP_FILE
echo "nodes=$NNODES master=$MASTER_ADDR:$MASTER_PORT logs=$LOG_DIR"

srun --kill-on-bad-exit=1 --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 bash -c '
  set -euo pipefail
  module --force purge
  module load Stages/2024 GCCcore/.12.3.0 Python/3.11.3 CUDA/12
  source "$VLLM_VENV/bin/activate"

  # Compute nodes are offline.
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  export CUDA_VISIBLE_DEVICES=0,1,2,3
  # NCCL/Gloo over IPv4 on the InfiniBand interface.
  export GLOO_USE_IPV6=0 NCCL_SOCKET_FAMILY=AF_INET
  if ip link show ib0 > /dev/null 2>&1; then
    export NCCL_SOCKET_IFNAME=ib0 GLOO_SOCKET_IFNAME=ib0
  fi

  RANK="$SLURM_NODEID"
  LOG="$LOG_DIR/vllm.rank$RANK.log"
  PORT=8000
  EXTRA=()
  if [[ "$RANK" -ne 0 ]]; then
    PORT=0
    EXTRA+=(--headless)
  fi
  echo "[$(hostname)] rank=$RANK" | tee -a "$LOG"
  nvidia-smi -L >> "$LOG"

  vllm serve "$MODEL_PATH" \
    --dtype float16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.90 \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size "$NNODES" \
    --nnodes "$NNODES" --node-rank "$RANK" \
    --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
    --attention-backend FLASH_ATTN \
    --chat-template "$TEMPLATE_PATH" \
    --enable-chunked-prefill \
    --host 0.0.0.0 --port "$PORT" "${EXTRA[@]}" >> "$LOG" 2>&1 &
  VLLM_PID=$!

  # Every rank stops when rank 0 creates the stop file.
  ( while [[ ! -f "$STOP_FILE" ]]; do sleep 2; done; kill "$VLLM_PID" 2> /dev/null || true ) &
  WATCHER_PID=$!

  if [[ "$RANK" -eq 0 ]]; then
    for i in $(seq 1 1000); do
      if curl -sf http://127.0.0.1:8000/health > /dev/null; then
        echo "[rank0] server up after $i checks" | tee -a "$LOG"
        break
      fi
      if ! kill -0 "$VLLM_PID" 2> /dev/null; then
        echo "[rank0] vLLM exited early" | tee -a "$LOG"
        tail -n 200 "$LOG"
        touch "$STOP_FILE"
        exit 1
      fi
      sleep 10
    done

    curl --max-time 180 -sS http://127.0.0.1:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d "{\"model\": \"$MODEL_PATH\", \"max_tokens\": 80, \"temperature\": 0.2,
           \"messages\": [{\"role\": \"user\", \"content\": \"Describe a cut-in scenario on a motorway in two sentences.\"}]}" \
      | tee -a "$LOG" || true
    nvidia-smi >> "$LOG"
    touch "$STOP_FILE"
  fi

  wait "$VLLM_PID" || true
  kill "$WATCHER_PID" 2> /dev/null || true
'
echo "Logs in $LOG_DIR"
