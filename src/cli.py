"""Command-line interface for the RAG pipeline."""

import logging
from pathlib import Path

import fire
from rich import print
from tqdm import tqdm

from .config import Config, MAX_SOURCE_CHARACTERS
from .dataset_io import load_dataset, save_search_results
from .exceptions import RAGError
from .indexing.indexer import CorpusIndexer
from .retrieval.bm25 import BM25Retriever
from .retrieval.search_utils import build_search_result, validate_query
from .schemas import StudentSearchResults, UnansweredQuestion

logger = logging.getLogger(__name__)


class CLI:
    """Run retrieval, generation, and evaluation commands."""

    def index(self, max_chunk_size: int = MAX_SOURCE_CHARACTERS) -> None:
        """Build the persistent corpus index."""
        config : Config = Config(max_chunk_size=max_chunk_size)
        CorpusIndexer(config=config).build()

    def search(self, query: str, k: int) -> None:
        """Retrieve the top k sources for a question."""
        validate_query(query)

        question: UnansweredQuestion = UnansweredQuestion(question=query)
        config : Config = Config(k=k)

        retriever: BM25Retriever = BM25Retriever()
        retriever.load(index_path=config.index_path)

        sources = retriever.search(question.question, config.k)
        match = build_search_result(question, sources)
        result = StudentSearchResults(search_results=[match], k=config.k)
        print(result.model_dump_json(indent=2))

    def search_dataset(
        self, dataset_path: str, k: int, save_directory: str
    ) -> None:
        """Retrieve sources for each question and save the results."""
        config = Config(k=k)
        input_path = Path(dataset_path)
        dataset = load_dataset(input_path)
        retriever = BM25Retriever()
        retriever.load(index_path=config.index_path)

        search_results = []
        for question in tqdm(dataset.rag_questions, desc="Searching questions"):
            sources = retriever.search(question.question, config.k)
            search_results.append(build_search_result(question, sources))

        results = StudentSearchResults(search_results=search_results, k=config.k)
        save_search_results(results, Path(save_directory) / input_path.name)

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
