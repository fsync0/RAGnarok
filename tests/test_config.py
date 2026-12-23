from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import Config, MAX_SOURCE_CHARACTERS


def test_defaults() -> None:
    config = Config()

    assert config.k == 5
    assert config.max_chunk_size == MAX_SOURCE_CHARACTERS
    assert config.corpus_dir == Path("data/raw")
    assert config.index_path == Path("data/processed/index.pkl")
    assert config.output_dir == Path("data/output")
    assert config.model_name == "Qwen/Qwen3-0.6B"


@pytest.mark.parametrize(
    "values",
    [
        {"k": 0},
        {"k": -1},
        {"max_chunk_size": 0},
        {"max_chunk_size": MAX_SOURCE_CHARACTERS + 1},
        {"model_name": ""},
        {"unexpected": True},
    ],
)
def test_invalid_configuration(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Config.model_validate(values)


def test_configuration_is_frozen() -> None:
    config = Config()
    with pytest.raises(ValidationError):
        config.k = 10


def test_directory_check(tmp_path: Path) -> None:
    Config.check_dir_exists(tmp_path)
    file_path = tmp_path / "file.txt"
    file_path.touch()
    for path in (tmp_path / "missing", file_path):
        with pytest.raises(FileNotFoundError, match="Directory not found"):
            Config.check_dir_exists(path)


def test_file_check(tmp_path: Path) -> None:
    file_path = tmp_path / "file.txt"
    file_path.touch()
    Config.check_file_exists(file_path)
    for path in (tmp_path / "missing", tmp_path):
        with pytest.raises(FileNotFoundError, match="File not found"):
            Config.check_file_exists(path)
