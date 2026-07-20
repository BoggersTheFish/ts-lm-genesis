"""Tokenizer loading and provenance checks."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer

from .config import sha256_file


class GenesisTokenizer:
    def __init__(self, path: str | Path, expected_sha256: str | None = None) -> None:
        self.path = Path(path)
        observed = sha256_file(self.path)
        if expected_sha256 is not None and observed != expected_sha256:
            raise ValueError(
                f"Tokenizer hash mismatch: expected {expected_sha256}, observed {observed}"
            )
        self.sha256 = observed
        self.backend = Tokenizer.from_file(str(self.path))

    @property
    def vocab_size(self) -> int:
        return self.backend.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str) -> list[int]:
        return self.backend.encode(text).ids

    def decode(self, token_ids: Iterable[int]) -> str:
        return self.backend.decode(list(token_ids), skip_special_tokens=False)

