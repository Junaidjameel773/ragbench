"""ragbench: a small RAG evaluation harness."""

from ragbench.metrics import hit_at_k, hit_rate_at_k, recall_at_k

__all__ = ["hit_at_k", "hit_rate_at_k", "recall_at_k"]
__version__ = "0.1.0"
