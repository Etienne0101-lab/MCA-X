"""MCA-X Memory Fabric (MXMF) — adaptive multidimensional cognitive
memory, compression, storage, retrieval & optimization infrastructure.

Native extension of MCA-X: canonical records/vectors are never replaced
by lossy derivatives; every object carries its epistemic/temporal/
provenance envelope through compression, tiering and consolidation.
Technologies are labelled precisely, never faked (OpenZL optional-real
extra, TurboQuant-style derivatives, KVTC algorithm components local —
live model-internal KV needs a local runtime, ZipLLM-principle artifact
store, neural arithmetic coding experimental-archival explicit-only).
Fabric runs on SQLite/filesystem and Postgres/BYTEA with parity tests.
"""
from .fabric import MemoryFabric
from .objects import build_object, validate_object
from . import acmm, codecs, kvtc, neural_arith, neural_arith2, neural_arith3, neural_arith4, neural_arith6, neural_arith7, neural_arith8, neural_arith9, specialized

__all__ = ["MemoryFabric", "build_object", "validate_object",
           "acmm", "codecs", "specialized", "kvtc", "neural_arith",
           "neural_arith2", "neural_arith3", "neural_arith4",
           "neural_arith6", "neural_arith7", "neural_arith8",
           "neural_arith9"]
