"""Default paths and shared limits for the RAG pipeline."""

from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field


MAX_SOURCE_CHARACTERS: Final = 2000
SOURCE_EXTENSIONS: Final = frozenset({".py", ".md", ".txt"})
CHUNK_OVERLAP: Final = 0
BM25_K1: Final = 1.5
BM25_B: Final = 0.75
INDEX_FILENAME: Final = "index.pkl"
DEFAULT_K: Final = 5
RECALL_CUTOFFS: Final = (1, 3, 5, 10)
IOU_THRESHOLD: Final = 0.05


class Config(BaseModel):
    """Shared application configuration."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_default=True,
    )

    k: int = Field(default=DEFAULT_K, ge=0)
    max_chunk_size: int = Field(
        default=MAX_SOURCE_CHARACTERS,
        gt=0,
        le=MAX_SOURCE_CHARACTERS,
    )

    corpus_dir: Path = Path("data/raw")
    index_path: Path = Path("data/processed")
    output_dir: Path = Path("data/output")

    model_name: str = Field(default="Qwen/Qwen3-0.6B", min_length=1)

    @staticmethod
    def check_dir_exists(path: Path) -> None:
        """Raise if the path is not an existing directory."""
        if not path.is_dir():
            raise FileNotFoundError(
                f"Directory not found: '{path}'. "
                "Check that the path is correct and the directory exists."
            )

    @staticmethod
    def check_file_exists(path: Path) -> None:
        """Raise if the path is not an existing file."""
        if not path.is_file():
            raise FileNotFoundError(
                f"File not found: '{path}'. "
                "Check that the path is correct and the file exists."
            )
