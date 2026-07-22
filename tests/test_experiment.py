from __future__ import annotations

import pytest


from tslm.config import read_json, sha256_file
from tslm.experiment import (
    DEFAULT_DOMAIN_CYCLE,
    FrozenUnitDataset,
    data_order_receipt,
    learning_rate_for_step,
    learning_rate_schedule_steps,
)
from tslm.genesis_eval import (
    read_jsonl_dicts,
    select_cases,
    summarize_generation,
    tolerant_answer,
)


def frozen_dataset() -> FrozenUnitDataset:
    manifest_path = "data/manifests/genesis_corpus_v1.json"
    manifest = read_json(manifest_path)
    return FrozenUnitDataset(
        manifest_path=manifest_path,
        expected_manifest_sha256=sha256_file(manifest_path),
        expected_units_sha256=manifest["tokenized_units"]["sha256"],
        expected_tokenizer_sha256=manifest["tokenizer"]["sha256"],
        domain_cycle=DEFAULT_DOMAIN_CYCLE,
    )


def test_frozen_unit_order_is_seeded_repeatable_and_full_work() -> None:
    dataset = frozen_dataset()
    assert dataset.tokens_per_step == 512
    left = data_order_receipt(dataset, seed=101, steps=80)
    right = data_order_receipt(dataset, seed=101, steps=80)
    other = data_order_receipt(dataset, seed=102, steps=80)
    assert left == right
    assert left["unit_index_sequence_sha256"] != other["unit_index_sequence_sha256"]
    assert left["domain_steps"] == {
        "code": 12,
        "exodus_orbit_worlds": 16,
        "general_english_natural": 32,
        "mathematics": 12,
        "tslc": 8,
    }
    inputs, batch, metadata = dataset.batch(step=3, seed=101)
    assert tuple(inputs.shape) == (2, 256)
    assert tuple(batch.labels.shape) == (2, 256)
    assert metadata["domain"] == "exodus_orbit_worlds"


def test_registered_learning_rate_schedule_hits_boundaries() -> None:
    first = learning_rate_for_step(
        step=0,
        total_steps=4096,
        warmup_steps=1024,
        peak=3e-4,
        minimum=3e-5,
    )
    peak = learning_rate_for_step(
        step=1023,
        total_steps=4096,
        warmup_steps=1024,
        peak=3e-4,
        minimum=3e-5,
    )
    final = learning_rate_for_step(
        step=4095,
        total_steps=4096,
        warmup_steps=1024,
        peak=3e-4,
        minimum=3e-5,
    )
    assert first == 3e-4 / 1024
    assert peak == 3e-4
    assert final == 3e-5


def test_frozen_case_selection_contains_registered_lawful_surfaces() -> None:
    tasks = read_jsonl_dicts("artifacts/dataset_v1/semantic_tasks.jsonl")
    cases = select_cases(
        tasks=tasks,
        split="validation",
        per_family={"boolean_dag": 2},
    )
    assert len(cases) == 10
    assert {case.transformation for case in cases} == {
        "canonical",
        "lexical_contrast",
        "structural_contrast",
        "adjudicator",
    }
    assert {case.intervention for case in cases} == {
        "direct",
        "cheap_decomposition",
    }


def test_tolerant_parser_does_not_change_strict_verdicts() -> None:
    assert tolerant_answer('{"answer":"q1","support":"accept"}') == "q1"
    assert tolerant_answer("answer='q1' trailing") == "q1"
    assert tolerant_answer("unrelated output") is None


def test_generation_summary_counts_orbit_repair_and_regression() -> None:
    records = []
    for transformation, correct in (
        ("canonical", True),
        ("lexical_contrast", True),
        ("structural_contrast", False),
        ("adjudicator", True),
    ):
        records.append(
            {
                "semantic_task_id": "task-1",
                "family": "boolean_dag",
                "transformation": transformation,
                "intervention": "direct",
                "strict_schema_valid": True,
                "strict_answer_correct": correct,
                "accepted": True,
                "exact_verifier_correct": correct,
                "token_answer_accuracy": float(correct),
                "component_correct": int(correct),
                "component_total": 1,
                "generation_confidence_geometric_mean": 0.8,
                "sampled_tokens_including_eos": 4,
                "latency_seconds": 0.01,
            }
        )
    records.append(
        {
            **records[0],
            "intervention": "cheap_decomposition",
            "exact_verifier_correct": False,
            "strict_answer_correct": False,
            "component_correct": 0,
        }
    )
    summary = summarize_generation(records)
    assert summary["orbit_correctness_flip_rate"] == 1.0
    assert summary["decomposition_regression_rate"] == 1.0
    assert summary["false_accept_numerator"] == 2

def test_learning_rate_schedule_defaults_to_run_horizon() -> None:
    training = {"optimizer_steps": 49152}
    assert learning_rate_schedule_steps(training) == 49152


def test_short_run_can_preserve_original_schedule() -> None:
    training = {
        "optimizer_steps": 36864,
        "learning_rate_schedule_total_steps": 49152,
    }

    schedule_steps = learning_rate_schedule_steps(training)
    assert schedule_steps == 49152

    preserved = learning_rate_for_step(
        step=36863,
        total_steps=schedule_steps,
        warmup_steps=1024,
        peak=3e-4,
        minimum=3e-5,
    )
    original = learning_rate_for_step(
        step=36863,
        total_steps=49152,
        warmup_steps=1024,
        peak=3e-4,
        minimum=3e-5,
    )
    compressed = learning_rate_for_step(
        step=36863,
        total_steps=36864,
        warmup_steps=1024,
        peak=3e-4,
        minimum=3e-5,
    )

    assert preserved == original
    assert preserved != compressed


def test_schedule_horizon_cannot_be_shorter_than_run() -> None:
    with pytest.raises(ValueError, match="cannot be shorter"):
        learning_rate_schedule_steps(
            {
                "optimizer_steps": 36864,
                "learning_rate_schedule_total_steps": 24576,
            }
        )
