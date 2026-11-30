#!/usr/bin/env bash
# Post-SFT pipeline on Qwen3-4B (docs/rlhf_plan.md): RFT (E4) -> DPO (E5) -> GRPO (E6), each evaluated on
# validation (selection) + test/gold/ood. Waits until no sweep / train / evaluate job is running, then runs
# everything inside ONE gpu_lease (vLLM stays off for the whole pipeline, restarted at the end).
#   nohup setsid bash scripts/run_rl_pipeline.sh > experiments/logs/rl_pipeline.log 2>&1 &
# Steps are resumable: finished adapters / eval files are skipped on a re-run.
set -uo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" != "--inner" ]; then
  busy() { pgrep -f 'run_gpu_sweep.sh|legal_distill.cli (train|evaluate)|lexdistill (train|evaluate)' >/dev/null; }
  echo "[rl] waiting for running GPU jobs to finish ($(date '+%F %H:%M'))"
  while busy; do sleep 300; done
  sleep 60; busy && exec "$0"   # a new job started right after; wait again
  echo "[rl] GPU free, starting ($(date '+%F %H:%M'))"
  exec bash scripts/gpu_lease.sh bash "$0" --inner
fi

source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LEXDISTILL_STUDENT_PROMPT=v2
LD="python -m legal_distill.cli"
E3=artifacts/qwen3-4b-es-immtax-sft-E3
E4=artifacts/qwen3-4b-es-immtax-rft-E4
E5=artifacts/qwen3-4b-es-immtax-dpo-E5
E6=artifacts/qwen3-4b-es-immtax-grpo-E6
SAMPLES=data/rl/samples_E3.jsonl
step() { echo; echo "=== $* ($(date +%H:%M))"; }
evals() { for s in validation test gold ood; do $LD evaluate --model "$1" --split "$s" --mode no_think || echo "EVAL_FAILED $1 $s"; done; }
val_score() { python - "$1" <<'EOF'
import glob, json, sys
from pathlib import Path
f = glob.glob(f"reports/runs/{Path(sys.argv[1]).name}@*__validation.json")
print(json.load(open(f[0]))["score"] if f else -1)
EOF
}

step "GPU smoke: 1 GRPO step from E3 (fails fast on OOM before hours of sampling)"
LEXDISTILL_MAX_STEPS=1 $LD rl-grpo --init-adapter $E3 --experiment SMOKE --output-dir artifacts/smoke-grpo \
  || { echo "RL_SMOKE_FAILED"; exit 1; }
rm -rf artifacts/smoke-grpo

step "Stage A/B samples from E3"
$LD rl-sample --adapter $E3 --out $SAMPLES || { echo "SAMPLE_FAILED"; exit 1; }
$LD rl-build --samples $SAMPLES || { echo "BUILD_FAILED"; exit 1; }

step "E4: RFT (re-SFT on E3 rows + best self-samples)"
if [ ! -f $E4/adapter_model.safetensors ]; then
  LEXDISTILL_TRAIN_FILE=data/rl/rft_E4.jsonl $LD train --config configs/student_qwen3_4b.yaml --experiment E4 --output-dir $E4 \
    || echo "TRAIN_FAILED E4"
fi
[ -f $E4/adapter_model.safetensors ] && evals $E4

step "E5: DPO on top of E4"
INIT5=$E4; [ -f $E4/adapter_model.safetensors ] || INIT5=$E3
if [ ! -f $E5/adapter_model.safetensors ]; then
  $LD rl-dpo --init-adapter $INIT5 --experiment E5 --output-dir $E5 || echo "TRAIN_FAILED E5"
fi
[ -f $E5/adapter_model.safetensors ] && evals $E5

step "E6: GRPO from the best of E3/E4/E5 on validation"
$LD evaluate --model $E3 --split validation --mode no_think >/dev/null || true
best=$E3; bs=$(val_score $E3)
for a in $E4 $E5; do s=$(val_score $a); python -c "import sys; sys.exit(0 if $s > $bs else 1)" && { best=$a; bs=$s; }; done
echo "GRPO init: $best (validation score $bs)"
if [ ! -f $E6/adapter_model.safetensors ]; then
  $LD rl-grpo --init-adapter $best --experiment E6 --output-dir $E6 || echo "TRAIN_FAILED E6"
fi
[ -f $E6/adapter_model.safetensors ] && evals $E6

step "Report"
$LD report > /dev/null 2>&1 || true
python scripts/make_results_pdf.py || true
echo "RL_PIPELINE_DONE $(date '+%F %H:%M')"
