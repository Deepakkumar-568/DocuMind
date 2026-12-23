"""Stage-level latency statistics and environment metadata helpers."""

from __future__ import annotations

import math
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


def compute_latency_summary(samples_ms: list[float]) -> dict[str, float | int | None]:
    """Compute count, mean, p50, p95, min, and max for a list of millisecond timings."""
    valid = sorted(float(x) for x in samples_ms if x is not None and math.isfinite(x) and x >= 0.0)
    if not valid:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }

    def _percentile(values: list[float], pct: float) -> float:
        if len(values) == 1:
            return values[0]
        idx = (len(values) - 1) * pct
        lo = math.floor(idx)
        hi = math.ceil(idx)
        if lo == hi:
            return values[lo]
        return values[lo] + (values[hi] - values[lo]) * (idx - lo)

    return {
        "count": len(valid),
        "mean_ms": round(statistics.fmean(valid), 2),
        "p50_ms": round(_percentile(valid, 0.50), 2),
        "p95_ms": round(_percentile(valid, 0.95), 2),
        "min_ms": round(valid[0], 2),
        "max_ms": round(valid[-1], 2),
    }


def read_hf_cached_revision(model_name: str) -> str | None:
    """Read the exact Hugging Face snapshot SHA from local cache if available."""
    safe_dir = f"models--{model_name.replace('/', '--')}"
    ref_file = Path.home() / ".cache" / "huggingface" / "hub" / safe_dir / "refs" / "main"
    if ref_file.exists():
        return ref_file.read_text(encoding="utf-8").strip() or None
    return None


def collect_hardware_environment() -> dict[str, Any]:
    """Collect non-sensitive hardware/runtime metadata for benchmark reproducibility."""
    cpu_brand = platform.processor()
    mem_gb: float | None = None
    if sys.platform == "darwin":
        try:
            cpu_brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=3,
            ).strip()
            mem_bytes = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"],
                    text=True,
                    timeout=3,
                ).strip()
            )
            mem_gb = round(mem_bytes / (1024**3), 1)
        except Exception:
            pass
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_brand,
        "memory_gb": mem_gb,
        "python_version": platform.python_version(),
    }
