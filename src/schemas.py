"""Define the dataset and pipeline models from the project subject."""

from uuid import uuid4

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Locate a source span by its exact corpus path and character offsets."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent a question with a generated ID when one is missing."""

    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Pair a question with its reference answer and source spans."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Read either supplied dataset format, including mixed question lists."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Store the ranked sources retrieved for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Extend a question's retrieval result with its generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Wrap the retrieval results for a dataset and the requested cutoff."""

    search_results: list[MinimalSearchResults]
    k: int = Field(ge=0)


class StudentSearchResultsAndAnswer(BaseModel):
    """Wrap generated answers and their retrieval cutoff."""

    search_results: list[MinimalAnswer]
    k: int = Field(ge=0)


class SourceFile(BaseModel):
    """Represent a loaded corpus file."""
    path: str
    content: str


class Chunk(MinimalSource):
    """Store source text with a start index and an exclusive end index."""

    content: str
