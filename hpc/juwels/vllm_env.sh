#!/usr/bin/env bash
# Builds the vLLM environment from the JSC software stack. Run once on a login node:
#   bash hpc/juwels/vllm_env.sh
# Download the weights there as well, e.g.
#   huggingface-cli download meta-llama/Llama-3.1-405B --local-dir "$PROJECT_DIR/models/Llama-3.1-405B"
set -euo pipefail

load_modules() {
  module --force purge
  module load Stages/2024 GCCcore/.12.3.0
  module load Python/3.11.3
  module load CUDA/12
}

load_modules
VLLM_VENV="${VLLM_VENV:-$(pwd)/.venv-vllm}"
python -m venv "$VLLM_VENV"
source "$VLLM_VENV/bin/activate"
python -m pip install -U pip setuptools wheel
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -m pip install -U vllm

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
python -c "import vllm; print('vllm', vllm.__version__)"
