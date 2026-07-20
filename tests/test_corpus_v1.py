from __future__ import annotations

from collections import Counter
from copy import deepcopy

from tslm.config import load_frozen_config
from tslm.corpus_v1 import (
    generated_orbit_tasks,
    generate_world,
    parse_strict_response,
    replay_record,
    replay_semantic_task,
    solve_world,
    stable_identifier,
    strict_response,
    validate_global_contamination,
    wrong_answer,
)


def small_config() -> dict:
    config = deepcopy(load_frozen_config("configs/genesis_corpus_v1.json"))
    config["generated_counts"]["orbit_semantic_tasks_per_family"] = 12
    return config


def test_strict_response_parser_rejects_noncanonical_envelopes() -> None:
    canonical = strict_response("true", "accept")
    assert parse_strict_response(canonical) == {
        "answer": "true",
        "support": "accept",
    }
    assert parse_strict_response('{"support":"accept","answer":"true"}') is None
    assert parse_strict_response("```json\n" + canonical + "\n```") is None
    assert parse_strict_response('{"answer":"true"}') is None


def test_fresh_worlds_have_unique_ids_and_exact_wrong_controls() -> None:
    config = small_config()
    for family in config["orbit_families"]:
        identifiers = []
        for index in range(160):
            world = generate_world(family, index, int(config["seed"]))
            expected, _ = solve_world(world)
            assert wrong_answer(world, expected) != expected
            identifiers.append(stable_identifier("orbit", world))
        assert len(identifiers) == len(set(identifiers))


def test_orbit_records_replay_and_preserve_registered_heldouts() -> None:
    config = small_config()
    records, tasks = generated_orbit_tasks(config)
    contamination = validate_global_contamination(records, config)
    assert contamination["no_split_crossings"] is True
    assert contamination["heldouts_absent_from_train"] is True
    by_id = {task["semantic_task_id"]: task for task in tasks}
    for task in tasks:
        assert replay_semantic_task(task) == task["expected_answer"]
    for record in records:
        replay_record(record, by_id[record["semantic_task_id"]])
        if record["split"] == "train":
            assert record["transformation_type"] not in config["transformations"][
                "held_out"
            ]
            assert record["symbol_palette"] not in config["transformations"][
                "held_out_palettes"
            ]


def test_orbit_targets_are_nonconstant_and_include_all_verifier_classes() -> None:
    records, _ = generated_orbit_tasks(small_config())
    train = [record for record in records if record["split"] == "train"]
    verifier = Counter(record["target_labels"]["verifier_class"] for record in train)
    tension = Counter(record["target_labels"]["tension"] for record in train)
    assert set(verifier) == {0, 1, 2}
    assert set(tension) == {0.0, 1.0}
    assert min(verifier.values()) > 0
    assert min(tension.values()) > 0
