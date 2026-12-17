"""ragbench: a small RAG evaluation harness."""

from ragbench.metrics import hit_at_k, hit_rate_at_k, recall_at_k
from ragbench.questions import Question, load_questions

__all__ = ["Question", "hit_at_k", "hit_rate_at_k", "load_questions", "recall_at_k"]
__version__ = "0.1.0"
