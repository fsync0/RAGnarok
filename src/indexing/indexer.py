from .loader import CorpusLoader
from .chunking.chunker import CorpusChunker
from src.retrieval.bm25 import BM25Retriever

from src.config import Config, CHUNK_OVERLAP
from src.schemas import Chunk, SourceFile


class CorpusIndexer:
    """Coordinate the corpus indexing pipeline."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def build(self) -> None:
        """Build and persist the corpus index."""
        sources: list[SourceFile] = CorpusLoader().load(self.config.corpus_dir)
        chunks: list[Chunk] = CorpusChunker(max_chunk_size=self.config.max_chunk_size,
                                            chunk_overlap=CHUNK_OVERLAP
        ).chunk(sources)
        retriever = BM25Retriever()
        retriever.build(chunks)
        retriever.save(self.config.index_path)

        

    


