from .loader import CorpusLoader
from src.config import Config


class CorpusIndexer:
    """Coordinate the corpus indexing pipeline."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def build(self) -> None:
        """Build and persist the corpus index."""
        sources = CorpusLoader().load(self.config.corpus_dir)
