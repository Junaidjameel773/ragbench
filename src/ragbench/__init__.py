"""ragbench: a small RAG evaluation harness."""

from ragbench.client import CiteragClient, CiteragError
from ragbench.metrics import hit_at_k, hit_rate_at_k, recall_at_k
from ragbench.questions import Question, load_questions
from ragbench.settings import Settings, load_settings

__all__ = [
    "CiteragClient",
    "CiteragError",
    "Question",
    "Settings",
    "hit_at_k",
    "hit_rate_at_k",
    "load_questions",
    "load_settings",
    "recall_at_k",
]
__version__ = "0.1.0"
