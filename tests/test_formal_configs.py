from __future__ import annotations

from scripts.train_floor_pilot import tensor_state_sha256
from scripts.train_formal import validate_formal_pair, validate_parent_science
from tslm.config import ModelConfig, load_frozen_config, read_json, sha256_file
from tslm.experiment import FrozenUnitDataset, data_order_receipt
from tslm.model import GenesisDecoder
from tslm.training import configure_determinism


BASELINE_PATH = "configs/genesis_v0_formal_baseline_v1.json"
TS_PATH = "configs/genesis_v0_formal_ts_objective_v1.json"
RUN_MANIFEST_PATH = "data/manifests/genesis_v0_formal_run_v1.json"


def configs():
    return load_frozen_config(BASELINE_PATH), load_frozen_config(TS_PATH)


def test_formal_configs_are_paired_executable_and_parent_preserving() -> None:
    baseline, objective = configs()
    validate_formal_pair(baseline, objective)
    validate_parent_science(baseline)
    validate_parent_science(objective)
    assert baseline["training"]["trajectory_checkpoint_steps"] == [
        0,
        4096,
        12288,
        24576,
        36864,
        49152,
    ]
    assert baseline["training"]["tokens_per_seed"] == 25165824
    assert baseline["tokenizer"]["sha256"] == objective["tokenizer"]["sha256"]


def test_formal_run_manifest_binds_all_six_runs_and_data_orders() -> None:
    baseline, _ = configs()
    manifest = read_json(RUN_MANIFEST_PATH)
    assert sha256_file(RUN_MANIFEST_PATH) == open(
        "data/manifests/genesis_v0_formal_run_v1.sha256", encoding="utf-8"
    ).read().split()[0]
    assert manifest["executable"] is True
    assert len(manifest["runs"]) == 6
    assert {(run["arm"], run["seed"]) for run in manifest["runs"]} == {
        (arm, seed)
        for arm in ("A_next_token_only", "B_verifier_grounded_semantic_orbit")
        for seed in (11, 23, 37)
    }
    dataset = FrozenUnitDataset(
        manifest_path=baseline["data"]["manifest_path"],
        expected_manifest_sha256=baseline["data"]["manifest_sha256"],
        expected_units_sha256=baseline["data"]["units_sha256"],
        expected_tokenizer_sha256=baseline["tokenizer"]["sha256"],
        domain_cycle=baseline["data"]["domain_cycle"],
    )
    for seed in (11, 23, 37):
        order = data_order_receipt(dataset, seed=seed, steps=49152)
        assert order["unit_index_sequence_sha256"] == manifest["data_orders"][
            str(seed)
        ]["unit_index_sequence_sha256"]


def test_formal_seed_matched_shared_initializations_are_exact() -> None:
    baseline, objective = configs()
    for seed in baseline["training"]["seeds"]:
        configure_determinism(seed=seed, threads=4, interop_threads=1)
        model_a = GenesisDecoder(ModelConfig.from_mapping(baseline["model"]))
        configure_determinism(seed=seed, threads=4, interop_threads=1)
        model_b = GenesisDecoder(ModelConfig.from_mapping(objective["model"]))
        assert tensor_state_sha256(
            model_a.shared_state_dict()
        ) == tensor_state_sha256(model_b.shared_state_dict())


def test_formal_preflight_estimate_precedes_over_two_hour_runs() -> None:
    benchmark = read_json("artifacts/formal_preflight/backend_benchmark.json")
    assert all(
        arm["formal_estimate"]["exceeds_two_hours"] for arm in benchmark["arms"]
    )
    assert benchmark["aggregate"]["six_run_conservative_hours"] > 12
