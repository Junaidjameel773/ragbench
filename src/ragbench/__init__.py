"""ragbench: a small RAG evaluation harness."""

from ragbench.answers import run_answers
from ragbench.citations import check_citations
from ragbench.client import CiteragClient, CiteragError
from ragbench.judge import Judge
from ragbench.metrics import hit_at_k, hit_rate_at_k, recall_at_k
from ragbench.questions import Question, load_questions
from ragbench.refusals import check_refusal, refusal_rates
from ragbench.report import read_results, to_html, to_markdown
from ragbench.retrieval import run_retrieval
from ragbench.settings import Settings, load_settings

__all__ = [
    "CiteragClient",
    "CiteragError",
    "Judge",
    "Question",
    "Settings",
    "check_citations",
    "check_refusal",
    "hit_at_k",
    "hit_rate_at_k",
    "load_questions",
    "load_settings",
    "read_results",
    "recall_at_k",
    "refusal_rates",
    "run_answers",
    "run_retrieval",
    "to_html",
    "to_markdown",
]
__version__ = "0.3.0"
