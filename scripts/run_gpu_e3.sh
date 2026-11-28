#!/usr/bin/env bash
# E3: all accepted rows (frozen eval splits, so E0/E2 results stay comparable), v2 prompt.
#   1. Qwen3-4B E3              2. Qwen3-8B base (E0) + E3-8B         3. Qwen3-4B E1c (200 rows, data-scaling point)
set -euo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate
LD="python -m legal_distill.cli"
export LEXDISTILL_STUDENT_PROMPT=v2
ev() { for s in test gold ood; do $LD evaluate --model "$1" --split "$s" --mode no_think; done; }
$LD train --experiment E3 && ev artifacts/qwen3-4b-es-immtax-sft-E3
export LEXDISTILL_STUDENT_CONFIG=configs/student_qwen3_8b.yaml
ev base
$LD train --config configs/student_qwen3_8b.yaml --experiment E3 && ev artifacts/qwen3-8b-es-immtax-sft-E3
unset LEXDISTILL_STUDENT_CONFIG
$LD train --experiment E1c --max-examples 200 && ev artifacts/qwen3-4b-es-immtax-sft-E1c
$LD report
