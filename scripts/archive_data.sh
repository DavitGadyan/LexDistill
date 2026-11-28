#!/usr/bin/env bash
# Snapshot every teacher/dataset file for later retraining (data/ is git-ignored).
# Includes the teacher SQLite store, raw/accepted/rejected rows, splits, tasks, corpus and the
# session-teacher inbox/outbox. Usage: scripts/archive_data.sh [dest_dir]  (default ~/LexDistill-data-archive)
set -euo pipefail
cd "$(dirname "$0")/.."
dest="${1:-$HOME/LexDistill-data-archive}"; mkdir -p "$dest"
stamp="$(date +%Y%m%d-%H%M%S)"; out="$dest/lexdistill-data-$stamp.tar.gz"
rows=$(wc -l < data/processed/accepted.jsonl 2>/dev/null || echo 0)
tar -czf "$out" data configs reports 2>/dev/null || tar -czf "$out" data configs
sha256sum "$out" > "$out.sha256"
echo "{\"archive\":\"$out\",\"accepted_rows\":$rows,\"git\":\"$(git rev-parse --short HEAD)\"}" | tee "$dest/lexdistill-data-$stamp.json"
