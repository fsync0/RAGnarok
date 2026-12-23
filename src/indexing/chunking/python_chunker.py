"""Chunk Python sources."""

from langchain_text_splitters import Language

from .chunker import BaseChunker


class PythonChunker(BaseChunker):
    """Prefer Python class and function boundaries."""

    @property
    def language(self) -> Language:
        """Use Python separators."""
        return Language.PYTHON
