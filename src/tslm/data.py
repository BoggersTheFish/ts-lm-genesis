"""Data records and leakage-aware manifest validation for Genesis."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .config import canonical_json_bytes, sha256_file


ALLOWED_SPLITS = frozenset({"train", "eval", "test"})
ALLOWED_STATUSES = frozenset({"generated", "natural"})


@dataclass(frozen=True)
class DataRecord:
    record_id: str
    text: str
    source: str
    licence: str
    semantic_family: str
    split: str
    generated_or_natural: str
    verifier: str | None
    orbit_group: str | None
    leakage_group: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def validate(self) -> None:
        for field in (
            "record_id",
            "text",
            "source",
            "licence",
            "semantic_family",
            "leakage_group",
        ):
            if not getattr(self, field):
                raise ValueError(f"Data record field {field} must be non-empty")
        if self.split not in ALLOWED_SPLITS:
            raise ValueError(f"Unsupported split: {self.split}")
        if self.generated_or_natural not in ALLOWED_STATUSES:
            raise ValueError(
                f"Unsupported generated/natural status: {self.generated_or_natural}"
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": "tslm.data_record.v1",
            "record_id": self.record_id,
            "text": self.text,
            "source": self.source,
            "licence": self.licence,
            "hash": self.hash,
            "semantic_family": self.semantic_family,
            "split": self.split,
            "generated_or_natural": self.generated_or_natural,
            "verifier": self.verifier,
            "orbit_group": self.orbit_group,
            "leakage_group": self.leakage_group,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DataRecord":
        if value.get("schema_version") != "tslm.data_record.v1":
            raise ValueError("Unexpected data record schema")
        record = cls(
            record_id=str(value["record_id"]),
            text=str(value["text"]),
            source=str(value["source"]),
            licence=str(value["licence"]),
            semantic_family=str(value["semantic_family"]),
            split=str(value["split"]),
            generated_or_natural=str(value["generated_or_natural"]),
            verifier=value.get("verifier"),
            orbit_group=value.get("orbit_group"),
            leakage_group=str(value["leakage_group"]),
        )
        record.validate()
        if value.get("hash") != record.hash:
            raise ValueError(f"Text hash mismatch for {record.record_id}")
        return record


def write_jsonl(path: str | Path, records: Iterable[DataRecord]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(canonical_json_bytes(record.to_dict()) for record in records)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(destination)


def read_jsonl(path: str | Path) -> Iterator[DataRecord]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
            yield DataRecord.from_dict(value)


def validate_leakage_splits(records: Iterable[DataRecord]) -> dict[str, str]:
    """Require every semantic leakage group to occur in one split only."""

    assignments: dict[str, str] = {}
    for record in records:
        previous = assignments.setdefault(record.leakage_group, record.split)
        if previous != record.split:
            raise ValueError(
                f"Leakage group {record.leakage_group!r} crosses "
                f"{previous!r}/{record.split!r}"
            )
    return assignments


def data_file_record(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    records = list(read_jsonl(source))
    validate_leakage_splits(records)
    return {
        "path": str(source),
        "bytes": source.stat().st_size,
        "sha256": sha256_file(source),
        "records": len(records),
        "splits": {
            split: sum(record.split == split for record in records)
            for split in sorted({record.split for record in records})
        },
        "semantic_families": {
            family: sum(record.semantic_family == family for record in records)
            for family in sorted({record.semantic_family for record in records})
        },
    }
