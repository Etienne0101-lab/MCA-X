"""Hardware capability detection + CPU fallback. Profiling before kernels:
no custom GPU kernels are shipped; bottlenecks must be measured first."""
from __future__ import annotations
import os, platform, shutil

def detect() -> dict:
    gpu = None
    if shutil.which("nvidia-smi"): gpu = "nvidia (nvidia-smi present; details via operator tooling)"
    mem_gb = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_gb = round(int(line.split()[1])/1024/1024, 1); break
    except Exception:
        pass
    return {"os": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "python": platform.python_version(),
            "cpu_count": os.cpu_count(), "memory_gb": mem_gb, "gpu": gpu,
            "backend": "cpu (stdlib/SQLite; GPU acceleration is an optional profile, not required)",
            "android_edge_target": "Samsung Galaxy S24 FE / Exynos 2400e / ARM64 / 8 GB RAM (runtime-detect on device)"}
