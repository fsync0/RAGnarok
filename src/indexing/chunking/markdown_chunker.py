"""Chunk Markdown sources."""

from langchain_text_splitters import Language

from .chunker import BaseChunker


class MarkdownChunker(BaseChunker):
    """Split Markdown and plain text at document boundaries."""

    @property
    def language(self) -> Language:
        """Use Markdown separators with plain text fallbacks."""
        return Language.MARKDOWN
