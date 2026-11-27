#!/usr/bin/env bash
# LexDistill pilot runbook for the Ubuntu RTX 4090 machine.
# Every step is resumable; the script stops at the first failure (set -e) and
# pauses before anything that spends money. Re-run it to continue.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
LD="python -m legal_distill.cli"
CAP="${MAX_TEACHER_SPEND_USD:-50}"
confirm() { read -r -p "$1 [y/N] " a; [[ "$a" == "y" || "$a" == "Y" ]]; }
step() { echo; echo "==================== $* ===================="; }

step "1. environment"
$LD doctor
python -m pytest -q
pip freeze > requirements-lock-gpu.txt

step "2. corpus (BOE open data, free)"
[ -f data/corpus/chunks.jsonl ] || $LD corpus
[ -s data/processed/tasks.jsonl ] || $LD build-tasks --deterministic 270

step "3. cost estimate (no API calls)"
$LD estimate --examples 1000
$LD generate --examples 1000 --dry-run

step "4. teacher smoke test: 100 examples (~\$5)"
confirm "Spend up to \$8 on the 100-example smoke test?" || exit 0
$LD generate --examples 100 --max-spend-usd 8
$LD validate
echo ">>> Review data/processed/human_review_sample.jsonl and data/rejected/rejected.jsonl now."
confirm "Smoke-test quality looks OK — continue to the 1,000-example pilot?" || exit 0

step "5. pilot generation: 1,000 examples (cap \$${CAP} total incl. frontier eval)"
$LD generate --examples 1000 --max-spend-usd "$(python -c "print(round($CAP*0.68,2))")"
$LD validate
$LD prepare-data

step "6. baseline E0 (local, free)"
for mode in no_think think rag_agent; do $LD evaluate --model base --split test --mode "$mode" --passk; done
$LD evaluate --model base --split gold
$LD evaluate --model base --split ood
$LD bench-general --model base
$LD bench-legalbench --model base

step "7. QLoRA SFT: E1 (≤1k rows) — training smoke first"
$LD train --experiment E1 --max-examples 1000
ADAPTER=$(ls -d artifacts/qwen3-4b-es-immtax-sft-E1 | head -1)

step "8. evaluate distilled E1"
for mode in no_think think rag_agent; do $LD evaluate --model "$ADAPTER" --split test --mode "$mode" --passk; done
$LD evaluate --model "$ADAPTER" --split gold
$LD evaluate --model "$ADAPTER" --split ood
$LD bench-general --model "$ADAPTER"
$LD bench-legalbench --model "$ADAPTER"

step "9. frontier Claude on the same items (shared \$${CAP} cap)"
confirm "Run Claude Haiku/Sonnet/Opus evals (remaining budget only)?" && {
  $LD evaluate --model claude:claude-haiku-5-5@low --split test --passk
  $LD evaluate --model claude:claude-haiku-5-5@medium --split test
  $LD evaluate --model claude:claude-haiku-5-5@medium --split ood
  $LD evaluate --model claude:claude-sonnet-5-5@low --split test
  $LD evaluate --model claude:claude-sonnet-5-5@medium --split test
  $LD evaluate --model claude:claude-sonnet-5-5@medium --split gold
  $LD evaluate --model claude:claude-opus-5-5@medium --split gold
}

step "10. report + bundle"
$LD report
bash scripts/bundle_results.sh
echo "Done. Open the dashboard with: $LD dashboard"
echo "E2 (5k) only after reviewing the pilot: generate --examples 5000 needs a raised cap (~\$150)."
