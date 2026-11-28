#!/usr/bin/env bash
# Qwen3-8B E3 retry in a fresh process (the first attempt OOM'd at seq 4096; the in-process ladder leaked memory).
set -euo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LEXDISTILL_STUDENT_PROMPT=v2
LD="python -m legal_distill.cli"
rm -rf artifacts/qwen3-8b-es-immtax-sft-E3
# Each length in a fresh process: an OOM'd attempt's memory is not reliably freed in-process.
ok=0
for len in 3584 3072; do
  sed -i "s/^  max_seq_length: [0-9]*/  max_seq_length: $len/" configs/student_qwen3_8b.yaml
  if $LD train --config configs/student_qwen3_8b.yaml --experiment E3; then ok=1; break; fi
done
[ "$ok" = 1 ]
for s in test gold ood; do $LD evaluate --model artifacts/qwen3-8b-es-immtax-sft-E3 --split "$s" --mode no_think; done
$LD report
