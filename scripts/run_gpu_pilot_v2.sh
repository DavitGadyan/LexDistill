#!/usr/bin/env bash
# Follow-up: fairer baselines + E1b trained/evaluated with student prompt v2 (compact key/enum hint).
set -euo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate
LD="python -m legal_distill.cli"
for s in test ood; do $LD evaluate --model base --split "$s" --mode schema_prompt; done        # E0 + full JSON schema
export LEXDISTILL_STUDENT_PROMPT=v2
for s in test ood; do $LD evaluate --model base --split "$s" --mode no_think; done             # E0 with v2 prompt
$LD train --experiment E1b
for s in test ood; do $LD evaluate --model artifacts/qwen3-4b-es-immtax-sft-E1b --split "$s" --mode no_think; done
unset LEXDISTILL_STUDENT_PROMPT
$LD report
