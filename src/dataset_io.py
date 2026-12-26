"""Load question datasets and save retrieval results as JSON."""

from collections.abc import Sequence
from pathlib import Path

from .config import Config
from .exceptions import GenerationError
from .schemas import (
    Chunk,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


def load_dataset(path: Path) -> RagDataset:
    """Read and validate a question dataset from a JSON file."""
    Config.check_file_exists(path)
    return RagDataset.model_validate_json(path.read_bytes())


def load_search_results(path: Path) -> StudentSearchResults:
    """Read and validate saved retrieval results."""
    Config.check_file_exists(path)
    return StudentSearchResults.model_validate_json(path.read_bytes())


def load_source_chunks(sources: Sequence[MinimalSource]) -> list[Chunk]:
    """Recover the text for one question's sources in retrieval order."""
    chunks: list[Chunk] = []
    for source in sources:
        path = Path(source.file_path)
        Config.check_file_exists(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        start = source.first_character_index
        end = source.last_character_index
        if not 0 <= start < end <= len(text):
            raise GenerationError(
                f"Invalid source span [{start}, {end}) in '{path}'."
            )

        chunks.append(
            Chunk(
                file_path=source.file_path,
                first_character_index=start,
                last_character_index=end,
                content=text[start:end],
            )
        )
    return chunks


def save_search_results(
    results: StudentSearchResults | StudentSearchResultsAndAnswer, path: Path
) -> None:
    """Write search results as JSON, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(results.model_dump_json(indent=2), encoding="utf-8")
