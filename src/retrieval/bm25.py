"""Define the BM25 retriever for indexed corpus chunks."""

import pickle
from pathlib import Path
from typing import cast

from rank_bm25 import BM25Okapi

from src.config import BM25_B, BM25_K1, DEFAULT_K, INDEX_FILENAME, Config
from src.exceptions import RetrievalError
from src.schemas import Chunk

from .tokenizer import tokenize
from .search_utils import validate_query


class BM25Retriever:
    """Build, persist, and query a BM25 index."""

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B) -> None:
        """Initialize ranking parameters and an empty retriever."""
        self._k1 = k1
        self._b = b
        self._chunks: list[Chunk] = []
        self._index: BM25Okapi | None = None

    def build(self, chunks: list[Chunk]) -> None:
        """Index each chunk's file path and content in retrieval order."""
        corpus = [
            tokenize(f"{chunk.file_path} {chunk.content}")
            for chunk in chunks
        ]
        if not any(corpus):
            raise RetrievalError("Cannot build a BM25 index without tokens.")

        self._index = BM25Okapi(corpus, k1=self._k1, b=self._b)
        self._chunks = chunks.copy()

    def search(self, query: str, k: int = DEFAULT_K) -> list[Chunk]:
        """Return up to k matching chunks in descending score order."""
        validate_query(query)
        if k == 0:
            return []
        if not self._index:
            return []

        ranked = self._index.get_top_n(tokenize(query), self._chunks, n=k)
        return cast(list[Chunk], ranked)

    def save(self, index_path: Path) -> None:
        """Persist the BM25 index and its ordered chunks."""
        if self._index is None:
            raise RetrievalError("Build the BM25 index before saving it.")

        data = {"index": self._index, "chunks": self._chunks}
        index_file = index_path / INDEX_FILENAME
        try:
            index_path.mkdir(parents=True, exist_ok=True)
            with index_file.open("wb") as file:
                pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
        except (OSError, pickle.PicklingError) as error:
            raise RetrievalError(
                f"Failed to save BM25 index to '{index_file}': {error}"
            ) from error

    def load(self, index_path: Path) -> None:
        """Restore the BM25 index and its ordered chunks."""
        index_file = index_path / INDEX_FILENAME
        try:
            Config.check_file_exists(index_file)
            with index_file.open("rb") as file:
                store = pickle.load(file)
            index = store["index"]
            chunks = store["chunks"]
            if (
                not isinstance(index, BM25Okapi)
                or not isinstance(chunks, list)
                or index.corpus_size != len(chunks)
                or not all(isinstance(chunk, Chunk) for chunk in chunks)
            ):
                raise ValueError("Invalid BM25 index or mismatched chunks.")
        except (
            OSError,
            pickle.UnpicklingError,
            EOFError,
            AttributeError,
            ImportError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise RetrievalError(
                f"Failed to load BM25 index from '{index_file}': {error}"
            ) from error

        self._index = index
        self._chunks = chunks
