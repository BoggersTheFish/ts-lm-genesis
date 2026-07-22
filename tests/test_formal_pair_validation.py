from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.train_formal import (
    formal_trajectory_steps,
    resolve_formal_pair,
    validate_formal_pair,
)


def make_pair(formal_id: str) -> tuple[dict, dict]:
    common = {
        "schema_version": "tslm.genesis_formal_experiment.v1",
        "formal_id": formal_id,
        "frozen": True,
        "executable": True,
        "runner": {},
        "authorization": {},
        "backend": {},
        "tokenizer": {},
        "data": {},
        "training": {},
        "evaluation": {},
        "decision_rule": {},
        "claim_boundary": "test",
    }

    model = {
        "vocab_size": 4096,
        "context_length": 256,
        "d_model": 256,
        "n_layers": 6,
        "n_heads": 8,
        "d_ff": 768,
        "dropout": 0.1,
        "bias": False,
        "auxiliary_heads": False,
        "verifier_classes": 3,
    }

    baseline = deepcopy(common)
    baseline.update(
        {
            "arm": "A_next_token_only",
            "model": deepcopy(model),
            "objectives": {
                "next_token_weight": 1.0,
                "orbit_weight": 0.0,
                "verifier_weight": 0.0,
                "tension_weight": 0.0,
                "decomposition_weight": 0.0,
            },
        }
    )

    objective = deepcopy(common)
    objective_model = deepcopy(model)

    if formal_id == "genesis-v0-objective-trial-v1":
        objective["arm"] = "B_verifier_grounded_semantic_orbit"
        objective_model["auxiliary_heads"] = True
        objective_weights = {
            "next_token_weight": 1.0,
            "orbit_weight": 0.1,
            "verifier_weight": 0.2,
            "tension_weight": 0.1,
            "decomposition_weight": 0.1,
        }
    elif formal_id == "genesis-v1-orbit-isolation-v1":
        objective["arm"] = "B_semantic_orbit_only"
        objective_weights = {
            "next_token_weight": 1.0,
            "orbit_weight": 0.1,
            "verifier_weight": 0.0,
            "tension_weight": 0.0,
            "decomposition_weight": 0.0,
        }
    else:
        objective["arm"] = "B_unknown"
        objective_weights = baseline["objectives"]

    objective["model"] = objective_model
    objective["objectives"] = objective_weights

    return baseline, objective


def test_v0_pair_remains_registered() -> None:
    baseline, objective = make_pair(
        "genesis-v0-objective-trial-v1"
    )
    validate_formal_pair(baseline, objective)


def test_v1_orbit_only_pair_is_registered() -> None:
    baseline, objective = make_pair(
        "genesis-v1-orbit-isolation-v1"
    )
    validate_formal_pair(baseline, objective)


def test_v1_rejects_hidden_verifier_loss() -> None:
    baseline, objective = make_pair(
        "genesis-v1-orbit-isolation-v1"
    )
    objective["objectives"]["verifier_weight"] = 0.2

    with pytest.raises(
        ValueError,
        match="objective weights differ",
    ):
        validate_formal_pair(baseline, objective)


def test_unregistered_formal_experiment_is_rejected() -> None:
    baseline, objective = make_pair("unknown-formal-id")

    with pytest.raises(
        ValueError,
        match="Unregistered formal experiment",
    ):
        validate_formal_pair(baseline, objective)

def test_resolver_accepts_reversed_v1_config_order() -> None:
    baseline, objective = make_pair(
        "genesis-v1-orbit-isolation-v1"
    )

    resolved_baseline, resolved_objective = resolve_formal_pair(
        objective,
        baseline,
    )

    assert resolved_baseline is baseline
    assert resolved_objective is objective


def test_resolver_rejects_missing_registered_arm() -> None:
    baseline, objective = make_pair(
        "genesis-v1-orbit-isolation-v1"
    )
    objective["arm"] = "B_unregistered_objective"

    with pytest.raises(
        ValueError,
        match="missing a registered arm",
    ):
        resolve_formal_pair(baseline, objective)

def test_v0_trajectory_checkpoint_policy_is_accepted() -> None:
    training = {
        "optimizer_steps": 49152,
        "trajectory_checkpoint_steps": [
            0,
            4096,
            12288,
            24576,
            36864,
            49152,
        ],
    }

    assert formal_trajectory_steps(training) == (
        0,
        4096,
        12288,
        24576,
        36864,
        49152,
    )


def test_v1_trajectory_checkpoint_policy_is_accepted() -> None:
    training = {
        "optimizer_steps": 36864,
        "trajectory_checkpoint_steps": [
            0,
            4096,
            12288,
            24576,
            36864,
        ],
    }

    assert formal_trajectory_steps(training) == (
        0,
        4096,
        12288,
        24576,
        36864,
    )


def test_trajectory_must_end_at_run_horizon() -> None:
    with pytest.raises(
        ValueError,
        match="end at the run horizon",
    ):
        formal_trajectory_steps(
            {
                "optimizer_steps": 36864,
                "trajectory_checkpoint_steps": [
                    0,
                    4096,
                    12288,
                    24576,
                ],
            }
        )


def test_trajectory_must_be_strictly_increasing() -> None:
    with pytest.raises(
        ValueError,
        match="strictly increasing",
    ):
        formal_trajectory_steps(
            {
                "optimizer_steps": 36864,
                "trajectory_checkpoint_steps": [
                    0,
                    4096,
                    4096,
                    36864,
                ],
            }
        )
