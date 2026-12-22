"""Project-relative defaults and shared limits for the RAG pipeline."""

from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field


ROOT_DIR = Path(__file__).resolve().parent.parent

MAX_SOURCE_CHARACTERS: Final = 2000
SOURCE_EXTENSIONS: Final = frozenset({".py", ".md", ".txt"})
CHUNK_OVERLAP: Final = 0
RECALL_CUTOFFS: Final = (1, 3, 5, 10)
IOU_THRESHOLD: Final = 0.05


class Config(BaseModel):
    """Configure pipeline paths and defaults relative to the repo root."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    corpus_dir: Path = ROOT_DIR.joinpath("data/raw/vllm-0.10.1")
    index_path: Path = ROOT_DIR.joinpath("data/processed/bm25.pkl")
    datasets_dir: Path = ROOT_DIR.joinpath("data/datasets")
    search_results_dir: Path = ROOT_DIR.joinpath("data/output/search_results")
    answers_dir: Path = ROOT_DIR.joinpath(
        "data/output/search_results_and_answer"
    )

    max_chunk_size: int = Field(
        default=MAX_SOURCE_CHARACTERS, ge=1, le=MAX_SOURCE_CHARACTERS
    )
    model_name: str = "Qwen/Qwen3-0.6B"
