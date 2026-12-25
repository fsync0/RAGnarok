"""Validate search queries and build per-question results."""

from collections.abc import Sequence

from src.exceptions import RetrievalError
from src.schemas import MinimalSearchResults, MinimalSource, UnansweredQuestion


def validate_query(query: object) -> None:
    """Require a string containing at least one non-whitespace character."""
    if not isinstance(query, str) or not query.strip():
        raise RetrievalError("Query must be nonblank text.")


def build_search_result(
    question: UnansweredQuestion, sources: Sequence[MinimalSource]
) -> MinimalSearchResults:
    """Pair a question with its sources in retrieval order."""
    return MinimalSearchResults(
        question_id=question.question_id,
        question=question.question,
        retrieved_sources=list(sources),
    )
