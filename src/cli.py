"""Command-line interface for the RAG pipeline."""

import fire

from .config import Config, MAX_SOURCE_CHARACTERS
from .exceptions import RAGError
from .indexing.indexer import CorpusIndexer
import logging


logger = logging.getLogger(__name__)


class CLI:
    """Run retrieval, generation, and evaluation commands."""

    def index(self, max_chunk_size: int = MAX_SOURCE_CHARACTERS) -> None:
        """Build the persistent corpus index."""
        config : Config = Config(max_chunk_size=max_chunk_size)
        CorpusIndexer(config=config).build()

    def search(self, query: str, k: int) -> None:
        """Retrieve the top k sources for a question."""
        raise SystemExit("Search is not implemented yet.")

    def search_dataset(
        self, dataset_path: str, k: int, save_directory: str
    ) -> None:
        """Retrieve sources for each question and save the results."""
        raise SystemExit("Dataset search is not implemented yet.")

    def answer(self, query: str, k: int) -> None:
        """Generate an answer using the top k sources."""
        raise SystemExit("Answer generation is not implemented yet.")

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        """Generate answers from saved retrieval results."""
        raise SystemExit("Dataset answer generation is not implemented yet.")

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> None:
        """Evaluate retrieval results against a reference dataset."""
        raise SystemExit("Evaluation is not implemented yet.")


def main() -> None:
    """Dispatch CLI commands and handle application errors."""
    try:
        fire.Fire(CLI())
    except (RAGError, OSError, KeyboardInterrupt, ValueError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None