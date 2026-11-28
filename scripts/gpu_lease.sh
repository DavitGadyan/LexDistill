#!/usr/bin/env bash
# Borrow the GPU from the Upwork assistant's vLLM (vllm-qwen.service, ~9.5 GB) for one command, then give it back.
# `disable --now` (not just stop) keeps up-assistant-watchdog from restarting vLLM mid-run; this is how start.sh
# itself stops vLLM. The EXIT trap re-enables and restarts it even if the command fails or is interrupted.
#   usage: scripts/gpu_lease.sh python -m legal_distill.cli train --experiment E1
set -uo pipefail
U="systemctl --user"; UNIT=vllm-qwen.service
was_enabled=0; $U is-enabled --quiet $UNIT && was_enabled=1
was_active=0;  $U is-active  --quiet $UNIT && was_active=1
restore() {
  if [ $was_enabled = 1 ]; then $U enable $UNIT >/dev/null 2>&1; fi
  if [ $was_active = 1 ]; then
    echo "[gpu_lease] restarting $UNIT"; $U start $UNIT
    for _ in $(seq 60); do curl -sf -m 3 http://127.0.0.1:8017/v1/models >/dev/null && { echo "[gpu_lease] vLLM answering again"; return; }; sleep 5; done
    echo "[gpu_lease] WARNING: vLLM not answering yet; check: journalctl --user -u $UNIT"
  fi
}
trap restore EXIT
if [ $was_active = 1 ]; then
  echo "[gpu_lease] stopping $UNIT (Upwork assistant falls back to Claude ranking meanwhile)"
  $U disable --now $UNIT >/dev/null 2>&1
  for _ in $(seq 30); do pgrep -f 'VLLM::EngineCore' >/dev/null || break; sleep 2; done
fi
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
"$@"
