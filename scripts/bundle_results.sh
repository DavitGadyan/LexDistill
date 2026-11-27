#!/usr/bin/env bash
# Package results to bring back for analysis. Contains NO API keys, NO model
# weights, NO raw teacher data — only reports, run metadata, and logs.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="results_bundle_$(date +%Y%m%d_%H%M).tar.gz"
tar -czf "$OUT" \
  --exclude='*.safetensors' --exclude='*.bin' --exclude='*.pt' \
  reports experiments data/processed/split_manifest.json requirements-lock-gpu.txt \
  $(ls artifacts/*/lexdistill_meta.json 2>/dev/null) 2>/dev/null || true
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
