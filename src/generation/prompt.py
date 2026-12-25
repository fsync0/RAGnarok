"""Build answer prompts from retrieved vLLM excerpts."""

from collections.abc import Sequence

from src.schemas import Chunk

INSUFFICIENT_EVIDENCE = "The excerpts do not provide enough information."


def format_sources(sources: Sequence[Chunk]) -> str:
    """Label each excerpt with its file path, preserving retrieval order."""
    return "\n\n".join(
        f"[{rank}] {source.file_path}\n{source.content}"
        for rank, source in enumerate(sources, start=1)
    )


def build_prompt(question: str, sources: Sequence[Chunk]) -> str:
    """Combine a question and its retrieved evidence into an answer prompt."""
    excerpts = format_sources(sources) or "(No excerpts retrieved.)"
    return (
        "Answer the vLLM question briefly using only the excerpts below. "
        "Keep code identifiers exact. If the excerpts do not answer the "
        f'question, say "{INSUFFICIENT_EVIDENCE}"\n\n'
        f"Excerpts:\n{excerpts}\n\nQuestion: {question}\nAnswer:"
    )
