"""CI-robust timing helpers for codec parity assertions.

Shared CI runners are noisy: a single preemption spike inflates a
median-of-5 on whichever side happens to be running.  These helpers
keep local assertions at their measured margins while making CI
assertions about gross regressions only:

* ``best_ms`` / ``best_ms_out``: warmup + min-of-N.  The minimum is
  the standard estimator for CPU-bound work under preemption noise
  and is applied identically to the codec and the lzma baseline.
* ``slack(base)``: upper-bound factor (``ours <= slack * lzma``);
  doubled under CI.
* ``floor(base)``: superiority floor (``ours * floor < lzma``);
  relaxed to parity (1.0) under CI.

Correctness / byte-identity / ratio assertions never use these.
"""
import os
import time

CI = os.environ.get("CI", "").strip().lower() in ("1", "true", "yes")


def slack(base):
    return base * 2.0 if CI else base


def floor(base):
    return max(1.0, base / 1.5) if CI else base


def best_ms(fn, reps=9):
    fn()  # warmup: caches, lazy native load, allocator arenas
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dt = (time.perf_counter() - t0) * 1000
        if best is None or dt < best:
            best = dt
    return best


def best_ms_out(fn, reps=9):
    out = fn()
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        dt = (time.perf_counter() - t0) * 1000
        if best is None or dt < best:
            best = dt
    return out, best
