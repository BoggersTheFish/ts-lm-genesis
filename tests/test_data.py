import json

import pytest

from tslm.data import DataRecord, read_jsonl, validate_leakage_splits, write_jsonl


def record(record_id: str, split: str = "train") -> DataRecord:
    return DataRecord(
        record_id=record_id,
        text=f"text {record_id}",
        source="test",
        licence="CC0-1.0",
        semantic_family="test",
        split=split,
        generated_or_natural="generated",
        verifier=None,
        orbit_group=None,
        leakage_group="group",
    )


def test_jsonl_round_trip(tmp_path) -> None:
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [record("a")])
    assert list(read_jsonl(path)) == [record("a")]
    serialized = json.loads(path.read_text().splitlines()[0])
    assert len(serialized["hash"]) == 64


def test_leakage_group_cannot_cross_splits() -> None:
    with pytest.raises(ValueError, match="crosses"):
        validate_leakage_splits([record("a", "train"), record("b", "eval")])
