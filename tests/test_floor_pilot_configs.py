from __future__ import annotations

import json

from scripts.train_floor_pilot import validate_paired_configs
from tslm.config import ModelConfig, load_frozen_config, sha256_file
from tslm.experiment import FrozenUnitDataset
from tslm.model import GenesisDecoder


BASELINE_PATH = "configs/genesis_v0_floor_pilot_baseline.json"
TS_PATH = "configs/genesis_v0_floor_pilot_ts_objective.json"


def test_floor_pilot_configs_are_hash_locked_and_paired() -> None:
    baseline = load_frozen_config(BASELINE_PATH)
    objective = load_frozen_config(TS_PATH)
    validate_paired_configs(baseline, objective)
    assert baseline["training"]["tokens"] == 2_097_152
    assert baseline["training"]["optimizer_steps"] == 4096
    assert baseline["training"]["tokens_per_step"] == 512
    assert baseline["training"]["seed"] == 101
    assert baseline["runner"]["commit"] == "43e5345788bb338ccc095e1d88512fc951ea76b8"
    assert baseline["derived_from_config"]["sha256"] == sha256_file(
        baseline["derived_from_config"]["path"]
    )
    assert objective["derived_from_config"]["sha256"] == sha256_file(
        objective["derived_from_config"]["path"]
    )


def test_floor_pilot_parameter_accounting_matches_unchanged_trunks() -> None:
    baseline = load_frozen_config(BASELINE_PATH)
    objective = load_frozen_config(TS_PATH)
    baseline_model = GenesisDecoder(ModelConfig.from_mapping(baseline["model"]))
    objective_model = GenesisDecoder(ModelConfig.from_mapping(objective["model"]))
    assert baseline_model.parameter_counts() == baseline["parameter_accounting"]
    assert objective_model.parameter_counts() == objective["parameter_accounting"]
    assert baseline_model.parameter_counts()["shared"] == objective_model.parameter_counts()["shared"]
    assert objective_model.parameter_counts()["auxiliary"] == 1028


def test_floor_pilot_data_order_is_identical_and_frozen() -> None:
    baseline = load_frozen_config(BASELINE_PATH)
    objective = load_frozen_config(TS_PATH)
    dataset = FrozenUnitDataset(
        manifest_path=baseline["data"]["manifest_path"],
        expected_manifest_sha256=baseline["data"]["manifest_sha256"],
        expected_units_sha256=baseline["data"]["units_sha256"],
        expected_tokenizer_sha256=baseline["tokenizer"]["sha256"],
        domain_cycle=baseline["data"]["domain_cycle"],
    )
    baseline_hash = dataset.order_sha256(
        seed=baseline["training"]["seed"],
        steps=baseline["training"]["optimizer_steps"],
    )
    objective_hash = dataset.order_sha256(
        seed=objective["training"]["seed"],
        steps=objective["training"]["optimizer_steps"],
    )
    assert baseline_hash == objective_hash


def test_floor_evaluation_manifest_is_exactly_bound() -> None:
    baseline = load_frozen_config(BASELINE_PATH)
    path = baseline["evaluation"]["manifest_path"]
    assert sha256_file(path) == baseline["evaluation"]["manifest_sha256"]
    manifest = json.loads(open(path, encoding="utf-8").read())
    assert manifest["case_count"] == 200
    assert set(manifest["families"]) == set(
        baseline["evaluation"]["semantic_tasks_per_family"]
    )
    assert all(len(tasks) == 8 for tasks in manifest["families"].values())
    assert manifest["split"] == "validation"
