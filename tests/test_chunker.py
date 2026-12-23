"""Check corpus chunking strategies and source locations."""

import pytest

from src.exceptions import ChunkingError
from src.indexing.chunking.chunker import CorpusChunker
from src.schemas import SourceFile


def test_strategy_selection() -> None:
    """Python splitting prioritizes function definitions over lines."""
    text = "abc\ndef foo():\n    pass\n"
    files = [
        SourceFile(path=path, content=text)
        for path in ("src/demo.PY", "guide.md", "notes.txt")
    ]
    chunks = CorpusChunker(20).chunk(files)
    assert [
        (chunk.file_path, chunk.content)
        for chunk in chunks if chunk.first_character_index == 0
    ] == [
        ("src/demo.PY", "abc"),
        ("guide.md", "abc\ndef foo():"),
        ("notes.txt", "abc\ndef foo():"),
    ]


def test_repeated_text_with_overlap() -> None:
    """Count Unicode characters and distinguish repeated spans."""
    source = SourceFile(path="notes.txt", content="é" * 10)
    chunks = CorpusChunker(4, 1).chunk([source])
    assert [
        (c.first_character_index, c.last_character_index, c.content)
        for c in chunks
    ] == [(0, 4, "éééé"), (3, 7, "éééé"), (6, 10, "éééé")]


def test_blank_source() -> None:
    """Ignore whitespace-only files."""
    source = SourceFile(path="empty.py", content="  \n")
    assert CorpusChunker().chunk([source]) == []


def test_unsupported_file() -> None:
    """Identify the unsupported file in the error."""
    with pytest.raises(ChunkingError, match="example.csv"):
        CorpusChunker().chunk([SourceFile(path="example.csv", content="x")])


@pytest.mark.parametrize("size, overlap", [(0, 0), (2001, 0), (5, -1), (5, 5)])
def test_invalid_limits(size: int, overlap: int) -> None:
    """Reject invalid chunk sizes and overlaps."""
    with pytest.raises(ChunkingError):
        CorpusChunker(size, overlap)
