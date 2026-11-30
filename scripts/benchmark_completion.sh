#!/usr/bin/env bash
# Code Completion for every *.incomplete.xosc written by benchmark_generation.sh.
# The completed file is written next to it as NN.xosc.
#
# Usage: scripts/benchmark_completion.sh <generation_dir> [scenario_dir]
# Env:   STRATEGY=fill, COMPLETION_MODEL (default: the model that generated the file), PYTHON=python
set -euo pipefail

GENERATION="${1:?usage: $0 <generation_dir> [scenario_dir]}"
SCENARIOS="${2:-examples}"
STRATEGY="${STRATEGY:-fill}"
PYTHON="${PYTHON:-python}"

find "$GENERATION" -name '*.incomplete.xosc' -print0 | sort -z | while IFS= read -r -d '' incomplete; do
  # <generation>/<model>/<kind>/<scenario>/NN.incomplete.xosc
  relative="${incomplete#"$GENERATION"/}"
  IFS=/ read -r model_dir kind name _ <<< "$relative"
  # llama3.1_70b -> llama3.1:70b
  model="${COMPLETION_MODEL:-$(sed 's/_\([^_]*\)$/:\1/' <<< "$model_dir")}"
  scenario="$SCENARIOS/$name.$kind"
  out="${incomplete%.incomplete.xosc}.xosc"
  echo "[$model] $kind/$name -> $out"
  "$PYTHON" -m scenario_compiler complete --scenario "$scenario" --xml "$incomplete" --out "$out" \
    --model "$model" --strategy "$STRATEGY"
done
