"""Discover and load supported files from the corpus."""

import logging

from pathlib import Path

from src.config import Config, SOURCE_EXTENSIONS
from src.exceptions import CorpusError
from src.schemas import SourceFile

from tqdm import tqdm

logger = logging.getLogger(__name__)


class CorpusLoader:
    """Discover and read supported corpus files."""

    @staticmethod
    def _read(file: Path) -> str | None:
        """Read a UTF-8 file or return None if reading fails."""
        try:
            return file.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            logger.warning(
                "Failed to read '%s': %s",
                file.as_posix(),
                error,
            )
            return None

    @staticmethod
    def find_files(
        corpus_dir: Path,
        allowed_extensions: frozenset[str] = SOURCE_EXTENSIONS,
    ) -> list[Path]:
        """Find supported regular files, excluding symbolic links."""
        Config.check_dir_exists(corpus_dir)

        return sorted(
            path
            for path in corpus_dir.rglob("*")
            if not path.is_symlink()
            and path.is_file()
            and path.suffix.lower() in allowed_extensions
        )

    def load(self, corpus_dir: Path) -> list[SourceFile]:
        """Load readable files and preserve the configured corpus path."""
        files = self.find_files(corpus_dir)

        if not files:
            raise CorpusError(
                f"No supported files found in '{corpus_dir.as_posix()}'."
            )

        loaded: list[SourceFile] = []

        for file in tqdm(files, desc="Loading documents"):
            content = self._read(file)

            if content is None:
                continue

            loaded.append(
                SourceFile(
                    path=file.as_posix(),
                    content=content,
                )
            )

        if not loaded:
            raise CorpusError(
                f"Failed to read any supported files "
                f"in '{corpus_dir.as_posix()}'."
            )

        return loaded
