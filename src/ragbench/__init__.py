"""ragbench: a small RAG evaluation harness."""

from ragbench.citations import check_citations
from ragbench.client import CiteragClient, CiteragError
from ragbench.metrics import hit_at_k, hit_rate_at_k, recall_at_k
from ragbench.questions import Question, load_questions
from ragbench.retrieval import run_retrieval
from ragbench.settings import Settings, load_settings

__all__ = [
    "CiteragClient",
    "CiteragError",
    "Question",
    "Settings",
    "check_citations",
    "hit_at_k",
    "hit_rate_at_k",
    "load_questions",
    "load_settings",
    "recall_at_k",
    "run_retrieval",
]
__version__ = "0.1.0"
