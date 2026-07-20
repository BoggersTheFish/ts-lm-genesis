from tslm.evaluation import EvaluationRecord, evaluation_metrics, expected_calibration_error


def row(task: str, slot: str, correct: bool, intervention: str = "full"):
    return EvaluationRecord(
        model_arm="test",
        semantic_task_id=task,
        family="boolean_dag",
        orbit_slot=slot,
        intervention=intervention,
        response="{}",
        schema_valid=True,
        semantic_answer="true" if correct else "false",
        expected_answer="true",
        correct=correct,
        accepted=True,
        confidence=0.8,
        prompt_tokens=10,
        generated_tokens=2,
        latency_seconds=0.1,
    )


def test_orbit_and_decomposition_metrics_count_both_directions() -> None:
    metrics = evaluation_metrics(
        [
            row("a", "canonical", False),
            row("a", "lexical", True),
            row("a", "canonical", True, "cheap_oracle"),
            row("b", "canonical", True),
            row("b", "lexical", True),
            row("b", "canonical", False, "cheap_oracle"),
        ]
    )
    assert metrics["orbit_correctness_flip_rate"] == 0.5
    assert metrics["decomposition_repairs"] == 1
    assert metrics["decomposition_regressions"] == 1


def test_calibration_perfect_predictions_have_zero_error() -> None:
    assert expected_calibration_error([0.0, 1.0], [False, True]) == 0.0
