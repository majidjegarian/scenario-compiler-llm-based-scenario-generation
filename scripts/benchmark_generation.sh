#!/usr/bin/env bash
# Text-to-Code benchmark: every scenario x model x repetition.
# Output: <out>/<model>/<txt|json>/<scenario>/NN.incomplete.xosc and NN.log
#
# Usage: scripts/benchmark_generation.sh [scenario_dir] [out_dir]
# Env:   XSD, MODELS="llama3.1:latest llama3.1:70b", REPEATS=10, PORT=65432, PYTHON=python
set -euo pipefail

SCENARIOS="${1:-examples}"
OUT="${2:-results/generation-$(date +%Y%m%d-%H%M%S)}"
XSD="${XSD:-schemas/OpenSCENARIO_1_3_1.xsd}"
read -r -a MODELS <<< "${MODELS:-llama3.1:latest llama3.1:70b}"
REPEATS="${REPEATS:-10}"
PORT="${PORT:-65432}"
PYTHON="${PYTHON:-python}"

shopt -s nullglob
for model in "${MODELS[@]}"; do
  for scenario in "$SCENARIOS"/*.txt "$SCENARIOS"/*.json; do
    name="$(basename "${scenario%.*}")"
    kind="${scenario##*.}"
    dir="$OUT/${model//:/_}/$kind/$name"
    mkdir -p "$dir"
    # Repetitions capture the run-to-run variance of the LLM.
    for ((i = 1; i <= REPEATS; i++)); do
      run="$(printf '%02d' "$i")"
      echo "[$model] $kind/$name run $run/$REPEATS"
      "$PYTHON" -m scenario_compiler run --xsd "$XSD" --scenario "$scenario" --model "$model" \
        --port "$PORT" --out "$dir/$run.xosc" --skip-completion
    done
  done
done
echo "Results in $OUT"
