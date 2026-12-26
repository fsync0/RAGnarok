"""Evaluate saved retrieval results against reference source spans."""

from pathlib import Path

from ..config import IOU_THRESHOLD, RECALL_CUTOFFS
from ..dataset_io import load_dataset, load_search_results
from ..schemas import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def evaluate_retrieval(
    search_results_path: Path, dataset_path: Path
) -> dict[int, float]:
    """Return mean question recall at each configured cutoff."""
    results = load_search_results(search_results_path)
    dataset = load_dataset(dataset_path)
    return {k: recall_at_k(results, dataset, k) for k in RECALL_CUTOFFS}


def recall_at_k(
    results: StudentSearchResults, dataset: RagDataset, k: int
) -> float:
    """Average recall over the questions that have reference sources."""
    if k < 0:
        raise ValueError("The recall cutoff must be nonnegative.")

    cutoff = min(k, results.k)
    retrieved_by_question = {
        result.question_id: result.retrieved_sources[:cutoff]
        for result in results.search_results
    }

    scores: list[float] = []
    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion) or not question.sources:
            continue

        retrieved = retrieved_by_question.get(question.question_id, [])
        found = sum(
            any(source_matches(expected, source) for source in retrieved)
            for expected in question.sources
        )
        scores.append(found / len(question.sources))

    if not scores:
        raise ValueError("Provide an answered dataset with reference sources.")

    return sum(scores) / len(scores)


def source_matches(reference: MinimalSource, retrieved: MinimalSource) -> bool:
    """Check that both sources point to the same file and overlap enough."""
    return (
        reference.file_path == retrieved.file_path
        and iou(reference, retrieved) >= IOU_THRESHOLD
    )


def iou(first: MinimalSource, second: MinimalSource) -> float:
    """Calculate the intersection over union of two character spans."""
    start = max(first.first_character_index, second.first_character_index)
    end = min(first.last_character_index, second.last_character_index)
    intersection = end - start

    union_start = min(
        first.first_character_index, second.first_character_index
    )
    if intersection <= 0 or union_start < 0:
        return 0.0

    union_end = max(first.last_character_index, second.last_character_index)
    return intersection / (union_end - union_start)
