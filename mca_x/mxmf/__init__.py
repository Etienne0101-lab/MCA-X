"""MCA-X Memory Fabric (MXMF) — adaptive multidimensional cognitive
memory, compression, storage, retrieval & optimization infrastructure.

Native extension of MCA-X: canonical records/vectors are never replaced
by lossy derivatives; every object carries its epistemic/temporal/
provenance envelope through compression, tiering and consolidation.
Experimental/unavailable technologies are labelled, never faked
(OpenZL optional-real, TurboQuant-style, KVTC unavailable, ZipLLM-
principle, neural archival experimental-disabled).
"""
from .fabric import MemoryFabric
from .objects import build_object, validate_object
from . import acmm, codecs, specialized

__all__ = ["MemoryFabric", "build_object", "validate_object",
           "acmm", "codecs", "specialized"]
