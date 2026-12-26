"""Comparative benchmark harnesses (cognitive A/B: vanilla vs MCA-X)."""
from .cognitive_ab import run_ab, synthetic_dataset, NGramLM

__all__ = ["run_ab", "synthetic_dataset", "NGramLM"]
