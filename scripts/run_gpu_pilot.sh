#!/usr/bin/env bash
# E0 baseline -> E1 QLoRA -> E1 eval, all inside one GPU lease (vLLM stopped once, restored on exit).
set -euo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate
LD="python -m legal_distill.cli"
for s in test ood; do $LD evaluate --model base --split "$s" --mode no_think; done
$LD train --experiment E1
for s in test ood; do $LD evaluate --model artifacts/qwen3-4b-es-immtax-sft-E1 --split "$s" --mode no_think; done
$LD report
