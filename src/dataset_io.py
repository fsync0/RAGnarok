"""Load question datasets and save retrieval results as JSON."""

from pathlib import Path

from .config import Config
from .schemas import RagDataset, StudentSearchResults


def load_dataset(path: Path) -> RagDataset:
    """Read and validate a question dataset from a JSON file."""
    Config.check_file_exists(path)
    return RagDataset.model_validate_json(path.read_bytes())


def save_search_results(results: StudentSearchResults, path: Path) -> None:
    """Write search results as JSON, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(results.model_dump_json(indent=2), encoding="utf-8")
