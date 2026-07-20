from scripts.benchmark_backends import materialize_receipts, percentile, validate_results


def test_percentile_interpolates() -> None:
    assert percentile([1.0, 2.0, 3.0], 0.5) == 2.0
    assert percentile([1.0, 3.0], 0.25) == 1.5


def test_empty_results_fail_validation() -> None:
    config = {
        "backends": [{"name": "e"}],
        "model_shapes": [{"name": "m"}],
        "sequence_lengths": [128],
        "steady_state_repetitions": 3,
    }
    errors = validate_results({"cases": [], "receipts": []}, config)
    assert errors and "case set mismatch" in errors[0]


def test_materialize_receipts(tmp_path) -> None:
    receipt = {"receipt_id": "a", "deterministic": {}}
    paths = materialize_receipts(
        {"cases": [{"case_id": "backend:shape:s128"}], "receipts": [receipt]},
        tmp_path,
    )
    assert paths[0].name == "backend_shape_s128.json"
    assert paths[0].is_file()
