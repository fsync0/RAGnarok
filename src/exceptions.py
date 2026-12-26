class RAGError(Exception):
    """Base exception for all RAG-specific errors."""


class CorpusError(RAGError):
    """Raised when the corpus cannot be loaded."""


class ChunkingError(RAGError):
    """Raised when the corpus cannot be loaded."""


class IndexingError(RAGError):
    """Raised when index construction fails."""


class RetrievalError(RAGError):
    """Raised when document retrieval fails."""


class GenerationError(RAGError):
    """Raised when answer generation fails."""
