"""EXPERIMENTAL tensor memory (flag-isolated from the production path).

Dense/sparse ND arrays, slicing, int8 quantization, low-rank matrix
approximation via power-iteration SVD (stdlib only). Every compression is
measured against the uncompressed baseline: reconstruction error and
compression ratio are reported, never assumed lossless.
"""
from __future__ import annotations
import itertools, math
from .util import ValidationError, sha256_hex, canonical_json

def shape_of(data) -> tuple:
    shape = []
    cur = data
    while isinstance(cur, list):
        shape.append(len(cur))
        cur = cur[0] if cur else None
    return tuple(shape)

def flatten(data) -> list[float]:
    if isinstance(data, list):
        out = []
        for x in data: out += flatten(x)
        return out
    return [float(data)]

def reshape(flat, shape):
    if len(shape) == 1: return list(flat[:shape[0]])
    step = 1
    for s in shape[1:]: step *= s
    return [reshape(flat[i*step:(i+1)*step], shape[1:]) for i in range(shape[0])]

def validate_rectangular(data, shape=None) -> tuple:
    shape = shape or shape_of(data)
    if len(flatten(data)) != math.prod(shape) if shape else False:
        raise ValidationError("tensor data is not rectangular for its shape")
    def check(node, dims):
        if not dims:
            if isinstance(node, list): raise ValidationError("tensor nesting deeper than shape")
            float(node); return
        if not isinstance(node, list) or len(node) != dims[0]:
            raise ValidationError("tensor data is not rectangular")
        for child in node: check(child, dims[1:])
    check(data, shape)
    return shape

def slice_tensor(data, slices: list):
    """slices: per-axis [start, stop] or int index or null (full axis)."""
    if not slices: return data
    s = slices[0]
    if s is None:
        return [slice_tensor(x, slices[1:]) for x in data]
    if isinstance(s, int):
        return slice_tensor(data[s], slices[1:])
    start, stop = (list(s) + [None, None])[:2]
    return [slice_tensor(x, slices[1:]) for x in data[start:stop]]

def to_sparse(data, shape=None) -> dict:
    shape = shape or shape_of(data)
    entries = {}
    for idx in itertools.product(*[range(s) for s in shape]):
        cur = data
        for i in idx: cur = cur[i]
        if float(cur) != 0.0: entries[",".join(map(str, idx))] = float(cur)
    return {"shape": list(shape), "entries": entries, "nnz": len(entries)}

def from_sparse(sparse: dict):
    shape = tuple(sparse["shape"])
    flat = [0.0]*math.prod(shape)
    strides = []
    acc = 1
    for s in reversed(shape): strides.append(acc); acc *= s
    strides.reverse()
    for key, val in sparse["entries"].items():
        idx = [int(x) for x in key.split(",")]
        flat[sum(i*st for i, st in zip(idx, strides))] = float(val)
    return reshape(flat, shape)

def quantize_int8(data) -> dict:
    flat = flatten(data)
    lo, hi = (min(flat), max(flat)) if flat else (0.0, 0.0)
    scale = (hi - lo)/255.0 if hi > lo else 1.0
    codes = [max(0, min(255, round((v-lo)/scale))) for v in flat]
    recon = [lo + c*scale for c in codes]
    err = math.sqrt(sum((a-b)**2 for a, b in zip(flat, recon))/len(flat)) if flat else 0.0
    return {"shape": list(shape_of(data)), "min": lo, "scale": scale, "codes": codes,
            "rmse": err, "max_abs_error": max((abs(a-b) for a, b in zip(flat, recon)), default=0.0),
            "bytes_quantized": len(codes), "bytes_float64": len(flat)*8,
            "compression_ratio": (len(flat)*8/len(codes)) if codes else 0.0}

def dequantize_int8(q: dict):
    flat = [q["min"] + c*q["scale"] for c in q["codes"]]
    return reshape(flat, tuple(q["shape"]))

def _matvec(m, v): return [sum(row[j]*v[j] for j in range(len(v))) for row in m]
def _tmatvec(m, v): return [sum(m[i][j]*v[i] for i in range(len(m))) for j in range(len(m[0]))]
def _norm(v): return math.sqrt(sum(x*x for x in v))

def low_rank_approx(matrix, rank: int, iterations: int = 100) -> dict:
    """Truncated SVD by deflated power iteration. Reports measured error."""
    validate_rectangular(matrix)
    rows, cols = len(matrix), len(matrix[0])
    rank = max(0, min(rank, rows, cols))
    residual = [list(map(float, r)) for r in matrix]
    components = []
    for _ in range(rank):
        v = [1.0/math.sqrt(cols)]*cols
        for _ in range(iterations):
            u = _matvec(residual, v); nu = _norm(u)
            if nu < 1e-12: break
            u = [x/nu for x in u]
            v_new = _tmatvec(residual, u); nv = _norm(v_new)
            if nv < 1e-12: break
            v_new = [x/nv for x in v_new]
            if _norm([a-b for a, b in zip(v_new, v)]) < 1e-10: v = v_new; break
            v = v_new
        u = _matvec(residual, v); sigma = _norm(u)
        if sigma < 1e-12: break
        u = [x/sigma for x in u]
        components.append({"sigma": sigma, "u": u, "v": v})
        for i in range(rows):
            for j in range(cols):
                residual[i][j] -= sigma*u[i]*v[j]
    recon = [[sum(c["sigma"]*c["u"][i]*c["v"][j] for c in components) for j in range(cols)] for i in range(rows)]
    flat_o, flat_r = flatten(matrix), flatten(recon)
    rmse = math.sqrt(sum((a-b)**2 for a, b in zip(flat_o, flat_r))/len(flat_o)) if flat_o else 0.0
    stored = sum(len(c["u"]) + len(c["v"]) + 1 for c in components)
    return {"rank": len(components), "components": components, "reconstruction": recon,
            "rmse": rmse, "frobenius_error": _norm([a-b for a, b in zip(flat_o, flat_r)]),
            "stored_floats": stored, "original_floats": rows*cols,
            "compression_ratio": (rows*cols/stored) if stored else 0.0,
            "note": "Measured against uncompressed baseline; low-rank may discard reasoning-relevant detail."}

def integrity_hash(data) -> str:
    return sha256_hex(canonical_json(data))
