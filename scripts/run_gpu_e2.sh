#!/usr/bin/env bash
# E2: more data, max_seq_length 4096, LoRA on attention+MLP, v2 student prompt.
# Baselines are re-run because prepare-data re-split test/gold/ood on the larger dataset.
set -euo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate
LD="python -m legal_distill.cli"
for s in test gold ood; do $LD evaluate --model base --split "$s" --mode schema_prompt; done
export LEXDISTILL_STUDENT_PROMPT=v2
for s in test gold ood; do $LD evaluate --model base --split "$s" --mode no_think; done
$LD train --experiment E2
for s in test gold ood; do $LD evaluate --model artifacts/qwen3-4b-es-immtax-sft-E2 --split "$s" --mode no_think; done
unset LEXDISTILL_STUDENT_PROMPT
$LD report
