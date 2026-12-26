"""MCA-X x PAW integration (v0.16.0).

PAW (Pocket AI Workstation, Etienne0101-lab/PAW) is a native Kotlin
Android app: llama.cpp GGUF inference/training on-device, TrainLab
norms/F32 fine-tuning, hashing-vector Knowledge RAG, and a localhost
OpenAI-compatible API. MCA-X attaches in two modes:

- embedded: this package, in-process Store (server/desktop/CI side);
- REST: McaXClient against a deployed MCA-X server (what PAW calls
  from the phone; PAW-side Kotlin snippet in docs/PAW_INTEGRATION.md).

Honest scope: MCA-X does not train weights. It supplies the cognitive
layer around PAW training/generation -- epistemic/provenance-gated
curriculum memory, evidence bundles, unsupported-conclusion guard,
and the A/B benchmark harness that measures the difference.
"""
from .adapter import PawAdapter, CurriculumRecord, PAW_KOTLIN_SNIPPET
from .client import McaXClient, PawModelClient

__all__ = ["PawAdapter", "CurriculumRecord", "PAW_KOTLIN_SNIPPET",
           "McaXClient", "PawModelClient"]
