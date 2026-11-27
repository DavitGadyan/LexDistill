"""GPU/VRAM helpers. Import-safe on machines without CUDA."""

from __future__ import annotations

import shutil
import subprocess


def cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def bf16_supported() -> bool:
    try:
        import torch

        return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    except ImportError:
        return False


def vram_snapshot() -> dict:
    if not cuda_available():
        return {}
    import torch

    gb = 1024 ** 3
    free, total = torch.cuda.mem_get_info()
    return {
        "max_allocated_gb": round(torch.cuda.max_memory_allocated() / gb, 3),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved() / gb, 3),
        "allocated_gb": round(torch.cuda.memory_allocated() / gb, 3),
        "free_gb": round(free / gb, 3),
        "total_gb": round(total / gb, 3),
    }


def reset_peak() -> None:
    if cuda_available():
        import torch

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def nvidia_smi_power_w() -> float | None:
    """Instantaneous board power draw (W) via nvidia-smi, if available."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True, timeout=5
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


class PowerSampler:
    """Background sampler of GPU power to estimate kWh for the cost report."""

    def __init__(self, interval_s: float = 5.0):
        import threading

        self.interval = interval_s
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        import time

        while not self._stop.is_set():
            w = nvidia_smi_power_w()
            if w is not None:
                self.samples.append((time.time(), w))
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=10)

    def summary(self) -> dict:
        if len(self.samples) < 2:
            return {"avg_power_w": None, "energy_kwh": None, "n_samples": len(self.samples)}
        dur_h = (self.samples[-1][0] - self.samples[0][0]) / 3600
        avg = sum(w for _, w in self.samples) / len(self.samples)
        return {"avg_power_w": round(avg, 1), "energy_kwh": round(avg / 1000 * dur_h, 4),
                "duration_h": round(dur_h, 3), "n_samples": len(self.samples)}
