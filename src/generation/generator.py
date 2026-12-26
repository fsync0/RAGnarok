"""Generate grounded answers within the chat model's context window."""

from collections.abc import Sequence

from transformers import pipeline

from src.exceptions import GenerationError
from src.schemas import Chunk

from .prompt import INSUFFICIENT_EVIDENCE, build_prompt

DEFAULT_PIPELINE_MAX_NEW_TOKENS = 256


class AnswerGenerator:
    """Reuse a text-generation pipeline across questions."""

    def __init__(self, model_name: str) -> None:
        """Load the model and reserve space for its reply."""
        self.pipe = pipeline("text-generation", model=model_name)
        context_window = self.pipe.model.config.max_position_embeddings
        max_new_tokens = self.pipe.model.generation_config.max_new_tokens
        if max_new_tokens is None:
            max_new_tokens = DEFAULT_PIPELINE_MAX_NEW_TOKENS
        if not 0 < max_new_tokens < context_window:
            raise ValueError("The answer must fit within the context window.")
        self.input_budget = context_window - max_new_tokens

    def generate(self, question: str, chunks: Sequence[Chunk]) -> str:
        """Answer using the highest-ranked prefix that fits the budget."""
        messages = self._fit_messages(question, chunks)
        if messages is None:
            return INSUFFICIENT_EVIDENCE

        output = self.pipe(
            messages,
            tokenizer_encode_kwargs={"enable_thinking": False},
        )
        return str(output[0]["generated_text"][-1]["content"]).strip()

    def _fit_messages(
        self, question: str, chunks: Sequence[Chunk]
    ) -> list[dict[str, str]] | None:
        """Drop lowest-ranked chunks until the chat prompt fits."""
        tokenizer = self.pipe.tokenizer
        if tokenizer is None:
            raise GenerationError("The generation model has no tokenizer.")

        for count in range(len(chunks), -1, -1):
            prompt = build_prompt(question, chunks[:count])
            messages = [{"role": "user", "content": prompt}]
            tokens = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if len(tokens) <= self.input_budget:
                return messages if count else None
        raise GenerationError("The question exceeds the input budget.")
