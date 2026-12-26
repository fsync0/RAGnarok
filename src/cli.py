"""Command-line interface for the RAG pipeline."""

from src.schemas import Chunk
import logging
import sys
from pathlib import Path

import fire
from pydantic import ValidationError
from rich import print
from tqdm import tqdm

from .config import Config, MAX_SOURCE_CHARACTERS
from .dataset_io import (
    load_dataset,
    load_search_results,
    load_source_chunks,
    save_search_results,
)
from .evaluation.evaluation import evaluate_retrieval
from .exceptions import RAGError
from .indexing.indexer import CorpusIndexer
from .retrieval.bm25 import BM25Retriever
from .retrieval.search_utils import build_search_result, validate_query
from .schemas import (
    MinimalAnswer,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)

logger = logging.getLogger(__name__)


class CLI:
    """Run retrieval, generation, and evaluation commands."""

    def index(self, max_chunk_size: int = MAX_SOURCE_CHARACTERS) -> None:
        """Build the persistent corpus index."""
        config: Config = Config(max_chunk_size=max_chunk_size)
        CorpusIndexer(config=config).build()
        print("Index created successfully.")

    def search(self, query: str, k: int) -> None:
        """Retrieve the top k sources for a question."""
        validate_query(query)

        question: UnansweredQuestion = UnansweredQuestion(question=query)
        config: Config = Config(k=k)

        retriever: BM25Retriever = BM25Retriever()
        retriever.load(index_path=config.index_path)

        sources: list[Chunk] = retriever.search(question.question, config.k)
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
        for question in tqdm(
            dataset.rag_questions, desc="Searching questions"
        ):
            sources = retriever.search(question.question, config.k)
            search_results.append(build_search_result(question, sources))

        results = StudentSearchResults(
            search_results=search_results, k=config.k
        )
        save_search_results(results, Path(save_directory) / input_path.name)

    def answer(self, query: str, k: int) -> None:
        """Print a plain-text answer using the top k sources."""
        from .generation.generator import AnswerGenerator

        validate_query(query)
        config = Config(k=k)

        retriever: BM25Retriever = BM25Retriever()
        retriever.load(index_path=config.index_path)

        sources: list[Chunk] = retriever.search(query, config.k)

        generator = AnswerGenerator(config.model_name)
        answer = generator.generate(query, sources)
        sys.stdout.write(answer + "\n")

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        """Generate answers from saved retrieval results."""
        input_path = Path(student_search_results_path)
        results = load_search_results(input_path)

        answers: list[MinimalAnswer] = []
        generator = None
        for match in tqdm(results.search_results, desc="Answering questions"):
            validate_query(match.question)
            chunks = load_source_chunks(match.retrieved_sources)
            if generator is None:
                from .generation.generator import AnswerGenerator

                generator = AnswerGenerator(Config().model_name)

            answer = generator.generate(match.question, chunks)
            answers.append(MinimalAnswer(**match.model_dump(), answer=answer))

        output = StudentSearchResultsAndAnswer(
            search_results=answers, k=results.k
        )
        save_search_results(output, Path(save_directory) / input_path.name)

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> None:
        """Evaluate retrieval results against a reference dataset."""
        scores = evaluate_retrieval(
            Path(student_search_results_path), Path(dataset_path)
        )
        for k, recall in scores.items():
            print(f"Recall@{k} {recall:.2%}")


def main() -> None:
    """Dispatch CLI commands and handle application errors."""
    try:
        fire.Fire(CLI())
    except ValidationError as error:
        for issue in error.errors():
            print(f"{issue['loc']} {issue['msg']}", file=sys.stderr)
        raise SystemExit(1) from None
    except (RAGError, OSError, KeyboardInterrupt, ValueError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None
