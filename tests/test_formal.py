from __future__ import annotations

import pytest

from scripts.seal_formal_training import paired_invariants
from scripts.train_formal import aggregate_training
from tslm.formal import formal_generation_summary, paired_primary_analysis


def evaluation_record(
    *, task: str, transformation: str, correct: bool, decomposition: bool = False
) -> dict:
    expected = "true"
    observed = expected if correct else "false"
    return {
        "semantic_task_id": task,
        "family": "boolean_dag",
        "transformation": transformation,
        "palette": "identity",
        "intervention": "cheap_decomposition" if decomposition else "direct",
        "expected_answer": expected,
        "expected_answer_polarity": "true",
        "response": "",
        "strict_schema_valid": True,
        "tolerant_answer": observed,
        "answer_correct_tolerant": correct,
        "strict_answer_correct": correct,
        "accepted": correct,
        "exact_verifier_correct": correct,
        "token_answer_accuracy": float(correct),
        "component_correct": int(correct),
        "component_total": 1,
        "generation_confidence_geometric_mean": 0.8,
        "prompt_tokens": 80,
        "generated_tokens": 4,
        "sampled_tokens_including_eos": 5,
        "latency_seconds": 0.01,
        "complexity": 7,
    }


def test_formal_summary_uses_only_pairs_touching_heldout_surfaces() -> None:
    rows = [
        evaluation_record(task="t1", transformation="canonical", correct=True),
        evaluation_record(
            task="t1", transformation="lexical_contrast", correct=False
        ),
        evaluation_record(
            task="t1", transformation="structural_contrast", correct=True
        ),
        evaluation_record(task="t1", transformation="adjudicator", correct=True),
        evaluation_record(
            task="t1", transformation="canonical", correct=True, decomposition=True
        ),
    ]
    summary = formal_generation_summary(rows)
    assert summary["all_pair_correctness_flip_rate"] == pytest.approx(3 / 6)
    assert summary["primary_heldout_pair_correctness_flip_rate"] == pytest.approx(
        2 / 5
    )
    assert summary["verifier_outcome_accuracy"] == 1.0


def test_paired_analysis_applies_all_preregistered_success_checks() -> None:
    def arm(value: float, verifier: float, false_accept: float) -> dict:
        return {
            "primary_heldout_pair_correctness_flip_rate": value,
            "verifier_outcome_accuracy": verifier,
            "false_accept_rate": false_accept,
            "per_task": {
                f"task-{index}": {
                    "primary_heldout_pair_flip_fraction": value
                }
                for index in range(8)
            },
        }

    summaries = {
        seed: {"A": arm(0.2, 0.7, 0.2), "B": arm(0.0, 0.7, 0.2)}
        for seed in (11, 23, 37)
    }
    analysis = paired_primary_analysis(
        final_summaries=summaries,
        baseline_arm="A",
        ts_arm="B",
        bootstrap_seed=7,
        bootstrap_replicates=100,
    )
    assert analysis["primary_success"] is True
    assert analysis["absolute_flip_reduction_a_minus_b"] == pytest.approx(0.2)


def test_formal_training_aggregate_preserves_objective_losses() -> None:
    rows = [
        {
            "total": 2.0,
            "next_token": 1.5,
            "orbit": 0.5,
            "gradient_norm_before_clip": 3.0,
            "step_seconds": 0.2,
            "instant_tokens_per_second": 2560.0,
        },
        {
            "total": 1.0,
            "next_token": 0.9,
            "orbit": 0.1,
            "gradient_norm_before_clip": 1.0,
            "step_seconds": 0.1,
            "instant_tokens_per_second": 5120.0,
        },
    ]
    aggregate = aggregate_training(rows)
    assert aggregate["mean_losses"] == {
        "total": 1.5,
        "next_token": 1.2,
        "orbit": 0.3,
    }


def test_formal_training_pair_requires_matched_trunk_and_order() -> None:
    def summary(arm: str, auxiliary: int) -> dict:
        return {
            "arm": arm,
            "seed": 11,
            "shared_initialization_sha256": "shared",
            "data_order": {"unit_index_sequence_sha256": "order"},
            "training": {"steps": 49152, "tokens": 25165824},
            "parameters": {"shared": 5052928, "auxiliary": auxiliary},
        }

    matched = paired_invariants(
        summary("A_next_token_only", 0),
        summary("B_verifier_grounded_semantic_orbit", 1028),
    )
    assert matched["matched"] is True
    assert matched["reported_auxiliary_parameter_difference"] == 1028

    mismatched = summary("B_verifier_grounded_semantic_orbit", 1028)
    mismatched["data_order"]["unit_index_sequence_sha256"] = "different"
    with pytest.raises(RuntimeError, match="unit orders"):
        paired_invariants(summary("A_next_token_only", 0), mismatched)
