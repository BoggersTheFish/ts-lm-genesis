import json
from pathlib import Path

from tslm.config import sha256_file
from tslm.data import read_jsonl, validate_leakage_splits
from tslm.receipts import verify_receipt
from tslm.tokenizer import GenesisTokenizer


ROOT = Path(__file__).resolve().parents[1]


def test_versioned_sample_has_no_cross_split_leakage() -> None:
    records = list(read_jsonl(ROOT / "data/tokenizer_sample/tokenizer_sample_v1.jsonl"))
    assignments = validate_leakage_splits(records)
    assert len(records) == 1920
    assert len(assignments) == 1248
    assert {record.split for record in records} == {"train", "eval"}


def test_tokenizer_results_match_artifacts() -> None:
    results = json.loads(
        (ROOT / "artifacts/tokenizer_study/results.json").read_text(encoding="utf-8")
    )
    assert results["sample"]["sha256"] == sha256_file(
        ROOT / "data/tokenizer_sample/tokenizer_sample_v1.jsonl"
    )
    for candidate in results["candidates"]:
        path = ROOT / candidate["tokenizer_path"]
        tokenizer = GenesisTokenizer(path, candidate["tokenizer_sha256"])
        assert tokenizer.vocab_size == candidate["vocab_size"]
        assert candidate["eval_fragmentation"]["__all__"]["unk_tokens"] == 0


def test_tokenizer_receipt_verifies() -> None:
    receipt = json.loads(
        (ROOT / "artifacts/tokenizer_study/receipt.json").read_text(encoding="utf-8")
    )
    assert verify_receipt(receipt)
