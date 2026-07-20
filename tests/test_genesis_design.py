from pathlib import Path

import pytest

from tslm.config import ModelConfig, load_frozen_config
from tslm.model import GenesisDecoder


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def arms():
    return (
        load_frozen_config(ROOT / "configs/genesis_v0_baseline.json"),
        load_frozen_config(ROOT / "configs/genesis_v0_ts_objective.json"),
    )


def test_arms_match_on_all_controlled_inputs(arms) -> None:
    baseline, objective = arms
    for field in ("backend", "tokenizer", "data", "training", "evaluation", "success_and_kill"):
        assert baseline[field] == objective[field]
    baseline_model = dict(baseline["model"])
    objective_model = dict(objective["model"])
    assert baseline_model.pop("auxiliary_heads") is False
    assert objective_model.pop("auxiliary_heads") is True
    assert baseline_model == objective_model
    assert baseline["executable"] is objective["executable"] is False


def test_parameter_accounting_is_instantiated(arms) -> None:
    for experiment in arms:
        config = ModelConfig.from_mapping(experiment["model"])
        observed = GenesisDecoder(config).parameter_counts()
        expected = experiment["parameter_accounting"]
        assert observed["shared"] == expected["shared_trunk"]
        assert observed["auxiliary"] == expected["auxiliary_heads"]
        assert observed["total"] == expected["total"]


def test_only_ts_arm_has_auxiliary_objectives(arms) -> None:
    baseline, objective = arms
    assert baseline["objectives"] == {
        "next_token_weight": 1.0,
        "orbit_weight": 0.0,
        "verifier_weight": 0.0,
        "tension_weight": 0.0,
        "decomposition_weight": 0.0,
    }
    assert objective["objectives"]["next_token_weight"] == 1.0
    assert all(
        objective["objectives"][name] > 0
        for name in ("orbit_weight", "verifier_weight", "tension_weight", "decomposition_weight")
    )
