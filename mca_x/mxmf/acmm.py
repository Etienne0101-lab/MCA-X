"""ACMM — Adaptive Cognitive Memory Manager (MXMF-4).

Deterministic, explainable priority scoring and tier placement. Every
score ships its component breakdown; weights are configurable with
per-domain overrides. Age alone never demotes: importance, retention and
fidelity dominate recency, so an important historical record stays hot.
"""
from __future__ import annotations
import math, os, platform, shutil, time
from datetime import datetime, timezone

DEFAULT_WEIGHTS = {
    "importance": 3.0, "uniqueness": 1.0, "access_frequency": 2.0,
    "recency": 1.0, "domain_relevance": 1.0, "fidelity": 1.5,
    "retention": 2.0, "provenance": 0.5, "security": 0.5,
    "size_cost": -0.5, "reconstruction_cost": -0.5,
}
_FIDELITY_SCORE = {"exact": 1.0, "high": 0.8, "balanced": 0.5, "archival": 0.2}
_RETENTION_SCORE = {"legal_hold": 1.0, "permanent": 0.95, "standard": 0.5,
                    "ephemeral": 0.1}


def _age_days(iso_ts, now=None):
    if not iso_ts:
        return 365.0
    try:
        dt = datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = now or datetime.now(timezone.utc)
        return max(0.0, (now - dt).total_seconds() / 86400.0)
    except Exception:
        return 365.0


def priority(obj: dict, weights=None, domain_overrides=None,
             domain_relevance=0.5, uniqueness=0.5, now=None) -> dict:
    """Explainable priority in [0,1] with component breakdown."""
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    if domain_overrides and obj.get("domain_id") in domain_overrides:
        w.update(domain_overrides[obj["domain_id"]])
    env = obj.get("envelope") or {}
    prov = env.get("provenance") or {}
    age = _age_days(obj.get("last_accessed") or obj.get("created_at"), now)
    access_freq = min(1.0, math.log1p(obj.get("access_count", 0)) / 5.0)
    size = (obj.get("storage") or {}).get("length", 0)
    components = {
        "importance": float(obj.get("importance", 0.5)),
        "uniqueness": float(uniqueness),
        "access_frequency": access_freq,
        "recency": math.exp(-age / 180.0),
        "domain_relevance": float(domain_relevance),
        "fidelity": _FIDELITY_SCORE.get(obj.get("fidelity_requirement"), 0.5),
        "retention": _RETENTION_SCORE.get(obj.get("retention_policy"), 0.5),
        "provenance": 1.0 if prov.get("source_id") else 0.2,
        "security": 1.0 if obj.get("security_class") in ("restricted",
                                                        "confidential") else 0.4,
        "size_cost": min(1.0, math.log1p(size) / 16.0),
        "reconstruction_cost": 0.8 if (obj.get("compression") or {}).get(
            "codec") in ("lzma", "bz2") else 0.2,
    }
    total_w = sum(abs(v) for v in w.values()) or 1.0
    raw = sum(w[k] * components[k] for k in components)
    score = max(0.0, min(1.0, 0.5 + raw / (2 * total_w)))
    return {"score": round(score, 4), "components": components,
            "weights": w, "age_days": round(age, 2)}


def assign_tier(obj: dict, score: float, profile="BALANCED") -> str:
    """Logical tier from priority + hard rules (retention/fidelity)."""
    from .codecs import PROFILES
    bias = PROFILES.get(profile, {}).get("tier_bias", 0)
    if obj.get("retention_policy") == "legal_hold":
        return "T1"
    if obj.get("importance", 0) >= 0.9 and obj.get("canonical_object"):
        return "T1"  # important-old stays hot, regardless of age
    if score >= 0.72:
        tier = 1
    elif score >= 0.55:
        tier = 2
    elif score >= 0.38:
        tier = 3
    else:
        tier = 4
    if obj.get("retention_policy") == "ephemeral":
        tier = min(4, tier + 1)
    tier = max(1, min(4, tier + bias)) if bias > 0 else max(1, tier + bias)
    return f"T{tier}"


TIER_POLICY = {
    "T0": {"role": "active in-process cache overlay (bounded LRU)",
           "codec": "identity (decoded)", "latency": "memory"},
    "T1": {"role": "hot persistent", "codec": "identity/zlib-fast",
           "latency": "segment read"},
    "T2": {"role": "warm compressed", "codec": "profile structured/zstd/zlib",
           "latency": "segment read + decode"},
    "T3": {"role": "cold", "codec": "lzma", "latency": "segment read + slow decode"},
    "T4": {"role": "deep archive", "codec": "lzma + integrity manifest",
           "latency": "archival restore"},
}


def hardware_capabilities() -> dict:
    """Capability detection for codec/profile selection (MXMF-13/D)."""
    mem_gb = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_gb = round(int(line.split()[1]) / 1024 / 1024, 2)
                    break
    except Exception:
        pass
    gpu = "nvidia" if shutil.which("nvidia-smi") else None
    disk = None
    try:
        disk = round(shutil.disk_usage(".").free / 1e9, 1)
    except Exception:
        pass
    return {
        "os": platform.system(), "machine": platform.machine(),
        "python": platform.python_version(), "cpu_count": os.cpu_count(),
        "memory_gb": mem_gb, "gpu": gpu, "disk_free_gb": disk,
        "zstd_binary": bool(shutil.which("zstd")),
        "low_memory": bool(mem_gb and mem_gb < 4),
        "edge_profile": {
            "target": "Samsung Galaxy S24 FE / Exynos 2400e / ARM64 / 8 GB",
            "profile": "LOW-POWER-EDGE",
            "deferred_compression": True,
            "thermal_aware_scheduling": True,
            "battery_aware_scheduling": True,
            "note": "flags honoured by scheduler config; heavy compression "
                    "and neural archival are offloaded/deferred on edge",
        },
    }
