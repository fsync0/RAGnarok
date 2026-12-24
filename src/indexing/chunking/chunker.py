"""Split corpus files while preserving original character offsets."""

from abc import ABC, abstractmethod
from pathlib import Path

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, MAX_SOURCE_CHARACTERS
from src.exceptions import ChunkingError
from src.schemas import Chunk, SourceFile

from tqdm import tqdm


class BaseChunker(ABC):
    """Split one file using language-specific boundaries."""

    def __init__(
        self,
        max_chunk_size: int = MAX_SOURCE_CHARACTERS,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        """Configure the splitter once for all files of this type."""

        self._splitter = RecursiveCharacterTextSplitter.from_language(
            language=self.language,
            chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
            strip_whitespace=False,
            add_start_index=True,
        )

    @property
    @abstractmethod
    def language(self) -> Language:
        """Select the separator rules for this strategy."""

    def chunk(self, source: SourceFile) -> list[Chunk]:
        """Return nonblank spans with offsets into the original text."""
        chunks = []
        for document in self._splitter.create_documents([source.content]):
            text = document.page_content
            if not text.strip():
                continue

            start = document.metadata["start_index"]
            chunks.append(
                Chunk(
                    file_path=source.path,
                    first_character_index=start,
                    last_character_index=start + len(text),
                    content=text,
                )
            )
        return chunks


class CorpusChunker:
    """Select a chunking strategy for each corpus file."""

    def __init__(
        self,
        max_chunk_size: int = MAX_SOURCE_CHARACTERS,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        """Share one strategy across Markdown and plain text files."""
        # Import here because both strategies inherit from BaseChunker.
        from .markdown_chunker import MarkdownChunker
        from .python_chunker import PythonChunker

        text_chunker = MarkdownChunker(max_chunk_size, chunk_overlap)
        self._chunkers: dict[str, BaseChunker] = {
            ".py": PythonChunker(max_chunk_size, chunk_overlap),
            ".md": text_chunker,
            ".txt": text_chunker,
        }

    def chunk(self, sources: list[SourceFile]) -> list[Chunk]:
        """Split files in input order using their extensions."""
        chunks: list[Chunk] = []
        for source in tqdm(sources, ):
            suffix = Path(source.path).suffix.lower()
            chunker = self._chunkers.get(suffix)
            if chunker is None:
                raise ChunkingError(f"Unsupported source file: {source.path}")
            chunks.extend(chunker.chunk(source))

        if not chunks:
            raise ChunkingError(
                f"Failed to chunk supported files !"
            )

        return chunks
