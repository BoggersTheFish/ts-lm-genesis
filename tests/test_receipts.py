from __future__ import annotations

from tslm.receipts import build_receipt, verify_receipt


def test_receipt_identifier_ignores_observation_time(tmp_path) -> None:
    common = dict(
        receipt_type="unit-test",
        repo_root=tmp_path,
        command="python -m pytest",
        seed=42,
        configs=[{"path": "config.json", "sha256": "a" * 64}],
        inputs=[],
        outputs=[],
        metrics={"value": 1.0},
        caveats=[],
    )
    first = build_receipt(**common, observed_at="2026-01-01T00:00:00+00:00")
    second = build_receipt(**common, observed_at="2026-01-02T00:00:00+00:00")
    assert first["receipt_id"] == second["receipt_id"]
    assert first["observed"] != second["observed"]
    assert verify_receipt(first)

