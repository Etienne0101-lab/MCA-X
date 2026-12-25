"""MCA-X — Multidimensional Cognitive Architecture.

Zero-dependency (Python 3.11+ stdlib + SQLite) cognitive infrastructure:
typed multidimensional memory, domain registry, hypergraph, geometric
embeddings, experimental tensor/HDC/learned-routing modules, domain-gated
retrieval, neuro-symbolic constraints, model-independent inference gateway.

Honest scope: external memory does NOT eliminate transformer attention
complexity, and tensor slicing does NOT change the complexity of an
underlying transformer. Benefits are measured by the benchmark suite.
"""
__version__ = "0.4.0"
__all__ = ["__version__"]
