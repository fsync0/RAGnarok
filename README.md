*This project has been created as part of the 42 curriculum by abdessel.*

# RAG Against the Machine

## Description

RAG Against the Machine is a retrieval-augmented generation (RAG) command-line tool for questions about vLLM 0.10.1. It indexes Python code and documentation, retrieves ranked source excerpts with BM25, and uses Qwen3-0.6B to generate answers from those excerpts. It also measures retrieval quality against the supplied reference datasets.

## Instructions

Install Python 3.12 or later and `uv`. From the repository root, install the dependencies and list the available commands.

```bash
uv sync
uv run python -m src --help
```

Extract the supplied vLLM snapshot and datasets into these locations. Keep the `data/raw/vllm-0.10.1/` prefix so that retrieved source paths match the reference datasets.

```text
data/
├── raw/
│   └── vllm-0.10.1/
└── datasets/
    ├── AnsweredQuestions/
    │   ├── dataset_code_public.json
    │   └── dataset_docs_public.json
    └── UnansweredQuestions/
        ├── dataset_code_public.json
        └── dataset_docs_public.json
```

### Build the index

```bash
uv run python -m src index --max_chunk_size 2000
```

The index is saved to `data/processed/index.pkl`. The chunk size is measured in characters and defaults to 2,000. Rebuild the index and regenerate saved search results after changing the corpus or chunk size.

### Search or answer one question

```bash
uv run python -m src search "How do I start the OpenAI-compatible server?" --k 5
uv run python -m src answer "How do I start the OpenAI-compatible server?" --k 5
```

`search` prints JSON with up to `k` ranked source locations. `answer` prints the generated answer as plain text.

### Search a dataset

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

The output uses the input filename in the specified directory. It contains `k` and a `search_results` list. Each result includes the question ID, question text, and ranked source locations. A source location records `file_path`, `first_character_index`, and `last_character_index`. Offsets are zero-based and the end offset is exclusive, so `text[start:end]` recovers the excerpt.

### Evaluate retrieval

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

The evaluator matches questions by ID and prints Recall@1, Recall@3, Recall@5, and Recall@10. A reference source counts as found when a retrieved source has the same file path and the intersection of their character spans is at least 5% of their union. Each question's recall is the fraction of its reference sources found within the cutoff. The reported score averages those fractions across questions with reference sources. A missing retrieval result contributes zero.

### Generate answers for a dataset

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

`answer_dataset` reads the source text at the saved offsets and reuses one model for the batch. Keep the original corpus in place so those offsets still identify the same excerpts. The output uses the input filename and adds an `answer` field to each result. Use a separate output directory to preserve the original retrieval file.

## How It Works

1. **Indexing.** The loader reads `.py`, `.md`, and `.txt` files from `data/raw`. Python files are split using Python-specific separators. Markdown and plain text use Markdown separators with text fallbacks. Chunks preserve the original text and offsets and use zero overlap.
2. **Retrieval.** The tokenizer normalizes case, breaks down code identifiers, removes English stop words, and applies Porter stemming. BM25 ranks chunks by their text, using the same tokenizer for the corpus and queries.
3. **Generation.** The prompt combines the question with ranked excerpts labeled by file path. The generator reserves space for the reply and removes the lowest-ranked excerpts until the prompt fits. Batch inputs and results use Pydantic models.

## Public Dataset Results

The public datasets contain 100 documentation questions and 99 code questions. Each run rebuilt the index from the supplied corpus and retrieved 10 sources per question.

| Chunk limit | Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,000 | Documentation | 63.00% | 78.00% | 83.00% | 88.00% |
| 2,000 | Code | 46.46% | 67.68% | 71.72% | 76.77% |
| 1,000 | Documentation | 63.00% | 78.00% | 82.00% | 88.00% |
| 1,000 | Code | 45.45% | 61.62% | 65.66% | 75.76% |

Wall-clock times were measured on an Intel Core i5-1145G7 with Python 3.14.10. Search time covers both dataset commands, including index loading and JSON output.

| Chunk limit | Index build | Search for 199 questions | Longest retrieved excerpt |
| ---: | ---: | ---: | ---: |
| 2,000 | 36.14 s | 19.16 s | 2,000 characters |
| 1,000 | 36.63 s | 29.92 s | 1,000 characters |

## Development

```bash
uv run pytest
make lint
```

`make run` displays CLI help by default. Pass command arguments with `make run ARGS="search 'How does paged attention work?' --k 5"`. `make debug` opens the Python debugger, and `make clean` removes Python caches.

## Resources

- [vLLM 0.10.1 source](https://github.com/vllm-project/vllm/tree/v0.10.1)
- [BM25 implementation](https://github.com/dorianbrown/rank_bm25)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [uv documentation](https://docs.astral.sh/uv/)

## AI Usage

The `answer` and `answer_dataset` commands use `Qwen/Qwen3-0.6B` through Hugging Face Transformers. The model runs locally once its weights are available. Its first use may download the weights and tokenizer.

The prompt asks the model to answer with the supplied excerpts, preserve code identifiers, and report when the evidence is insufficient. Indexing, retrieval, and Recall@k evaluation use the local corpus and saved source locations.
