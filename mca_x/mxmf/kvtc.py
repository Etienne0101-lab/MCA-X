"""KVTC-style KV-cache compression — algorithm components built out.

Implements the KVTC pipeline (arXiv:2511.01815) locally, stdlib only:
  1. per-head/channel PCA basis calibration (covariance + deflated
     power-iteration eigendecomposition),
  2. projection of K/V token matrices onto the calibrated basis,
  3. greedy marginal-gain bit allocation across components under a
     total bit budget (rate-distortion water-filling approximation),
  4. per-component scalar quantization of coefficients,
  5. entropy coding of quantized codes (zlib over packed code bytes;
     the entropy stage is interchangeable),
  6. reconstruction + measured attention-output error
     (softmax(QK^T/sqrt(d))V before vs after).

Precise label: these are the KVTC algorithm components implemented and
measured locally on real matrices. Compressing a *live model's internal*
KV cache additionally requires a local model runtime that exposes KV
state (llama.cpp/vLLM on operator hardware) — that integration point is
the session cache boundary in specialized.SessionKVCache (mode="kvtc");
the runtime itself is a host/account exception, documented in
docs/VERIFICATION.md. Nothing here simulates a model.
"""
from __future__ import annotations
import math, struct, zlib

from ..util import ValidationError

PROFILES = {  # target average bits per coefficient
    "high": 6.0, "balanced": 4.0, "density": 3.0, "archival": 2.0,
}


def _matvec(m, v):
    return [sum(row[j] * v[j] for j in range(len(v))) for row in m]


def _norm(v):
    return math.sqrt(sum(x * x for x in v))


def pca_basis(rows, rank=None, energy=0.999, iterations=200):
    """PCA of token rows via covariance + deflated power iteration.

    Returns (mean, components, eigenvalues) with components orthonormal,
    sorted by descending eigenvalue. Deterministic initialization.
    """
    if not rows:
        raise ValidationError("pca_basis needs at least one row")
    n, dim = len(rows), len(rows[0])
    if any(len(r) != dim for r in rows):
        raise ValidationError("ragged matrix")
    mean = [sum(r[j] for r in rows) / n for j in range(dim)]
    cov = [[0.0] * dim for _ in range(dim)]
    for r in rows:
        d = [r[j] - mean[j] for j in range(dim)]
        for i in range(dim):
            di = d[i]
            crow = cov[i]
            for j in range(dim):
                crow[j] += di * d[j]
    scale = 1.0 / max(1, n - 1)
    cov = [[c * scale for c in row] for row in cov]
    total_var = sum(cov[i][i] for i in range(dim))
    # Fast path: numpy eigh when available. Safe for format determinism —
    # the basis is stored in the compressed blob; decoders never
    # recalibrate. Pure-Python power iteration below is the zero-dep path.
    try:
        import numpy as _np
        vals, vecs = _np.linalg.eigh(_np.array(cov))
        order = sorted(range(dim), key=lambda i: -vals[i])
        want_np = rank if rank is not None else min(dim, n)
        comps, eigs, captured = [], [], 0.0
        for idx in order[:max(1, min(want_np, dim, n))]:
            v = [float(x) for x in vecs[:, idx]]
            pivot = max(range(dim), key=lambda i: abs(v[i]))
            if v[pivot] < 0:
                v = [-x for x in v]
            comps.append(v)
            eigs.append(max(float(vals[idx]), 0.0))
            captured += eigs[-1]
            if rank is None and total_var > 0 and \
                    captured / total_var >= energy:
                break
        return mean, comps, eigs
    except ImportError:
        pass
    max_rank = min(dim, n)
    want = rank if rank is not None else max_rank
    want = max(1, min(want, max_rank))
    residual = [row[:] for row in cov]
    components, eigenvalues = [], []
    captured = 0.0
    for comp_idx in range(want):
        # deterministic init: largest diagonal of residual
        start = max(range(dim), key=lambda i: residual[i][i])
        v = [0.0] * dim
        v[start] = 1.0
        for _ in range(iterations):
            w = _matvec(residual, v)
            nw = _norm(w)
            if nw < 1e-14:
                break
            w = [x / nw for x in w]
            # Sign-insensitive convergence: power iteration may flip
            # sign each step (negative residual eigenvalue), which a
            # plain ||w-v|| check never accepts.
            if abs(sum(a * b for a, b in zip(w, v))) > 1.0 - 1e-12:
                v = w
                break
            v = w
        lam = sum(v[i] * x for i, x in enumerate(_matvec(residual, v)))
        if lam < 1e-14 and components:
            break
        # sign convention: largest-|entry| positive (deterministic)
        pivot = max(range(dim), key=lambda i: abs(v[i]))
        if v[pivot] < 0:
            v = [-x for x in v]
        components.append(v)
        eigenvalues.append(max(lam, 0.0))
        captured += max(lam, 0.0)
        for i in range(dim):
            for j in range(dim):
                residual[i][j] -= lam * v[i] * v[j]
        if rank is None and total_var > 0 and captured / total_var >= energy:
            break
    # Deflated power iteration is descending only when every component
    # fully converges; enforce the documented sorted contract exactly
    # (zero-dependency path: no numpy eigh to sort for us).
    order = sorted(range(len(eigenvalues)),
                   key=lambda i: -eigenvalues[i])
    components = [components[i] for i in order]
    eigenvalues = [eigenvalues[i] for i in order]
    return mean, components, eigenvalues


def allocate_bits(eigenvalues, avg_bits: float, max_bits: int = 8):
    """Greedy marginal-gain bit allocation (rate-distortion).

    Distortion model per component: var * 2^(-2b). Each extra bit is
    assigned where it buys the largest distortion reduction, until the
    average budget is spent. Components may receive 0 bits (dropped).
    """
    r = len(eigenvalues)
    if r == 0:
        return []
    budget = int(round(avg_bits * r))
    bits = [0] * r

    def distortion(i, b):
        return eigenvalues[i] * (2.0 ** (-2 * b)) if b > 0 else eigenvalues[i]

    for _ in range(budget):
        best_i, best_gain = None, 0.0
        for i in range(r):
            if bits[i] >= max_bits:
                continue
            gain = distortion(i, bits[i]) - distortion(i, bits[i] + 1)
            if gain > best_gain:
                best_gain, best_i = gain, i
        if best_i is None:
            break
        bits[best_i] += 1
    return bits


def _pack_codes(codes, bits_list):
    """Pack per-token codes (list of lists) at per-component bit widths."""
    out = bytearray()
    acc = 0
    acc_bits = 0
    for row in codes:
        for code, b in zip(row, bits_list):
            if b == 0:
                continue
            acc = (acc << b) | code
            acc_bits += b
            while acc_bits >= 8:
                acc_bits -= 8
                out.append((acc >> acc_bits) & 0xFF)
    if acc_bits:
        out.append((acc << (8 - acc_bits)) & 0xFF)
    return bytes(out)


def _unpack_codes(packed, tokens, bits_list):
    codes = []
    acc = 0
    acc_bits = 0
    idx = 0
    for _ in range(tokens):
        row = []
        for b in bits_list:
            if b == 0:
                row.append(0)
                continue
            while acc_bits < b:
                acc = (acc << 8) | (packed[idx] if idx < len(packed) else 0)
                idx += 1
                acc_bits += 8
            acc_bits -= b
            row.append((acc >> acc_bits) & ((1 << b) - 1))
        codes.append(row)
    return codes


class KVTCCompressor:
    """Calibrate on sample K/V, compress/decompress token matrices.

    One compressor per (layer, head, K-or-V) in real use; here it is a
    plain object so the session cache can hold one per entry. Basis and
    means are stored float32 — counted in the compressed size.
    """

    def __init__(self, profile="balanced", avg_bits=None, rank=None,
                 energy=0.999):
        if profile not in PROFILES and avg_bits is None:
            raise ValidationError(f"unknown KV profile {profile!r}")
        self.profile = profile
        self.avg_bits = avg_bits if avg_bits is not None else PROFILES[profile]
        self.rank = rank
        self.energy = energy
        self.mean = None
        self.components = None
        self.eigenvalues = None
        self.bits = None
        self.ranges = None  # per-component (lo, hi) of coefficients
        self.dim = None

    def calibrate(self, rows):
        self.dim = len(rows[0])
        self.mean, self.components, self.eigenvalues = pca_basis(
            rows, rank=self.rank, energy=self.energy)
        self.bits = allocate_bits(self.eigenvalues, self.avg_bits)
        coeffs = self._project(rows)
        self.ranges = []
        for j in range(len(self.components)):
            col = [c[j] for c in coeffs]
            self.ranges.append((min(col), max(col)))
        return self.calibration_report()

    def calibration_report(self):
        total = sum(self.eigenvalues) if self.eigenvalues else 0.0
        return {"dim": self.dim, "rank": len(self.components or []),
                "bits_per_component": list(self.bits or []),
                "avg_bits": round(sum(self.bits or []) /
                                  max(1, len(self.bits or [])), 3),
                "eigenvalues": [round(e, 6) for e in (self.eigenvalues or [])],
                "variance_captured": round(total, 6),
                "profile": self.profile}

    def _project(self, rows):
        return [[sum((r[i] - self.mean[i]) * comp[i] for i in range(self.dim))
                 for comp in self.components] for r in rows]

    def compress(self, rows) -> dict:
        if self.components is None:
            self.calibrate(rows)
        if rows and len(rows[0]) != self.dim:
            raise ValidationError("row dim does not match calibration")
        coeffs = self._project(rows)
        codes = []
        for row in coeffs:
            code_row = []
            for j, (lo, hi) in enumerate(self.ranges):
                b = self.bits[j]
                if b == 0:
                    code_row.append(0)
                    continue
                levels = (1 << b) - 1
                frac = 0.0 if hi <= lo else (row[j] - lo) / (hi - lo)
                code_row.append(max(0, min(levels, round(frac * levels))))
            codes.append(code_row)
        packed = _pack_codes(codes, self.bits)
        entropy = zlib.compress(packed, 9)
        basis_bytes = self._basis_bytes()
        raw = len(rows) * self.dim * 4
        stored = len(entropy) + len(basis_bytes)
        return {"tokens": len(rows), "dim": self.dim,
                "entropy_coded": entropy, "basis": basis_bytes,
                "raw_bytes": raw, "stored_bytes": stored,
                "ratio": round(raw / max(1, stored), 3),
                "profile": self.profile, "avg_bits": self.avg_bits,
                "bits_per_component": list(self.bits)}

    def _basis_bytes(self) -> bytes:
        flat = list(self.mean)
        for comp in self.components:
            flat.extend(comp)
        for lo, hi in self.ranges:
            flat.extend([lo, hi])
        return struct.pack(f"<{len(flat)}f", *flat)

    def _load_basis(self, basis: bytes):
        vals = list(struct.unpack(f"<{len(basis) // 4}f", basis))
        dim = self.dim
        self.mean = vals[:dim]
        pos = dim
        rank = len(self.bits)
        self.components = []
        for _ in range(rank):
            self.components.append(vals[pos:pos + dim])
            pos += dim
        self.ranges = [(vals[pos + 2 * j], vals[pos + 2 * j + 1])
                       for j in range(rank)]

    def decompress(self, blob: dict):
        self.dim = blob["dim"]
        self.bits = list(blob["bits_per_component"])
        self._load_basis(blob["basis"])
        packed = zlib.decompress(blob["entropy_coded"])
        codes = _unpack_codes(packed, blob["tokens"], self.bits)
        rows = []
        for code_row in codes:
            coeffs = []
            for j, (lo, hi) in enumerate(self.ranges):
                b = self.bits[j]
                if b == 0:
                    coeffs.append((lo + hi) / 2.0)
                else:
                    levels = (1 << b) - 1
                    coeffs.append(lo + (code_row[j] / levels) * (hi - lo))
            rows.append([self.mean[i] + sum(coeffs[j] * self.components[j][i]
                                            for j in range(len(coeffs)))
                         for i in range(self.dim)])
        return rows


def attention_output(queries, keys, values):
    """softmax(QK^T/sqrt(d)) V — exact reference computation."""
    dim = len(keys[0])
    scale = 1.0 / math.sqrt(dim)
    out = []
    for q in queries:
        scores = [sum(q[i] * k[i] for i in range(dim)) * scale for k in keys]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        total = sum(exps)
        weights = [e / total for e in exps]
        out.append([sum(weights[t] * values[t][j] for t in range(len(values)))
                    for j in range(len(values[0]))])
    return out


def attention_error(queries, keys, values, keys_hat, values_hat) -> dict:
    exact = attention_output(queries, keys, values)
    approx = attention_output(queries, keys_hat, values_hat)
    num = den = 0.0
    max_abs = 0.0
    cosines = []
    for a, b in zip(exact, approx):
        for x, y in zip(a, b):
            num += (x - y) ** 2
            den += x ** 2
            max_abs = max(max_abs, abs(x - y))
        na, nb = _norm(a), _norm(b)
        if na and nb:
            cosines.append(sum(x * y for x, y in zip(a, b)) / (na * nb))
    return {"relative_frobenius_error": round(math.sqrt(num / den), 6)
            if den else 0.0,
            "max_abs_error": round(max_abs, 6),
            "mean_output_cosine": round(sum(cosines) / len(cosines), 6)
            if cosines else None,
            "queries": len(queries), "tokens": len(keys)}


def evaluate_kv(keys, values, queries, profile="balanced", avg_bits=None,
                rank=None) -> dict:
    """Full KVTC-style round trip with measured ratio + attention error."""
    kc = KVTCCompressor(profile, avg_bits=avg_bits, rank=rank)
    vc = KVTCCompressor(profile, avg_bits=avg_bits, rank=rank)
    k_blob = kc.compress(keys)
    v_blob = vc.compress(values)
    keys_hat = KVTCCompressor(profile).decompress(k_blob)
    values_hat = KVTCCompressor(profile).decompress(v_blob)
    raw = k_blob["raw_bytes"] + v_blob["raw_bytes"]
    stored = k_blob["stored_bytes"] + v_blob["stored_bytes"]
    result = {"profile": profile, "tokens": len(keys), "dim": len(keys[0]),
              "raw_bytes": raw, "stored_bytes": stored,
              "ratio": round(raw / max(1, stored), 3),
              "k_calibration": kc.calibration_report(),
              "v_calibration": vc.calibration_report()}
    result.update(attention_error(queries, keys, values, keys_hat, values_hat))
    # reconstruction RMSE for K and V
    for name, orig, hat in (("k", keys, keys_hat), ("v", values, values_hat)):
        err = math.sqrt(sum((a - b) ** 2 for ra, rb in zip(orig, hat)
                            for a, b in zip(ra, rb)) /
                        (len(orig) * len(orig[0])))
        result[f"{name}_rmse"] = round(err, 6)
    return result
