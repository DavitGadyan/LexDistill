#!/usr/bin/env bash
# Model sweep on the frozen E3 training rows (826, same as Qwen3-4B/8B E3), run under scripts/gpu_lease.sh.
# Per model: E0 base eval (test/gold/ood) -> E3 QLoRA train (fresh process per max_seq_length, so an OOM'd
# attempt cannot leak memory into the next) -> adapter eval. A failed model is logged and skipped.
set -uo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LEXDISTILL_STUDENT_PROMPT=v2
export LEXDISTILL_TRAIN_FILE=data/snapshots/train_E3_826.jsonl
LD="python -m legal_distill.cli"
EXP=E3
# config | seq lengths to try | run base eval (1/0)
MODELS=${MODELS:-"qwen3_1_7b:4096,3072:1 qwen3_4b_kd:4096,3072:0 granite_8b:3072,2560:1 mistral_nemo:3072,2560,2048:1 qwen3_14b:2560,2048:1 phi4:2560,2048:1"}
for spec in $MODELS; do
  IFS=: read -r name lens base <<< "$spec"; cfg=configs/student_$name.yaml
  out=$(python -c "import yaml;print(yaml.safe_load(open('$cfg'))['output']['dir'])")-$EXP
  echo "=== $name ($(date +%H:%M))"
  if [ "$base" = 1 ]; then
    for s in test gold ood; do LEXDISTILL_STUDENT_CONFIG=$cfg $LD evaluate --model base --split "$s" --mode no_think || echo "BASE_EVAL_FAILED $name $s"; done
  fi
  ok=0; rm -rf "$out"
  for len in ${lens//,/ }; do
    sed -i "s/^  max_seq_length: [0-9]*/  max_seq_length: $len/" "$cfg"
    if $LD train --config "$cfg" --experiment $EXP; then ok=1; break; fi
    echo "TRAIN_FAILED $name at $len"
  done
  if [ "$ok" = 1 ]; then
    for s in test gold ood; do $LD evaluate --model "$out" --split "$s" --mode no_think || echo "EVAL_FAILED $name $s"; done
  fi
  $LD report > /dev/null 2>&1 || true
done
echo "SWEEP_DONE $(date +%H:%M)"
