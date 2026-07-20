import json
from pathlib import Path

from tslm.receipts import verify_receipt


ROOT = Path(__file__).resolve().parents[1]


def test_training_smoke_passed_plumbing_gates() -> None:
    result = json.loads(
        (ROOT / "artifacts/smoke/training_results.json").read_text(encoding="utf-8")
    )
    assert result["purpose"] == "plumbing_only_no_scientific_claim"
    assert result["validation"] == {
        "all_overfit_gates_passed": True,
        "all_resume_checks_exact": True,
        "passed": True,
        "same_input_tensor": True,
    }
    assert all(arm["resume_exact_passed"] for arm in result["arms"])


def test_evaluation_smoke_has_no_accuracy_gate() -> None:
    result = json.loads(
        (ROOT / "artifacts/smoke/evaluation_results.json").read_text(encoding="utf-8")
    )
    assert result["validation"]["passed"]
    assert result["validation"]["same_cases"]
    assert result["validation"]["accuracy_gate_applied"] is False
    assert [arm["metrics"]["exact_answer_accuracy"] for arm in result["arms"]] == [0.0, 0.0]


def test_smoke_receipts_verify() -> None:
    for name in ("training_receipt.json", "evaluation_receipt.json"):
        receipt = json.loads(
            (ROOT / "artifacts/smoke" / name).read_text(encoding="utf-8")
        )
        assert verify_receipt(receipt)
