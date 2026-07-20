from __future__ import annotations

from pathlib import Path

from tslm.config import load_frozen_config, read_json, sha256_file


ROOT = Path(__file__).resolve().parents[1]


def test_corpus_build_config_locks_planned_manifest() -> None:
    config = load_frozen_config(ROOT / "configs/genesis_corpus_v1.json")
    manifest_path = ROOT / config["planned_manifest_path"]
    assert config["planned_manifest_sha256"] == sha256_file(manifest_path)
    assert config["licence_policy"]["reject"] == [
        "NOASSERTION",
        "unknown",
        "conflicting",
        "unverifiable",
    ]


def test_every_planned_source_is_pinned_and_licence_allowed() -> None:
    manifest = read_json(ROOT / "data/manifests/genesis_corpus_v1.json")
    allowed = set(manifest["licence_policy"]["accepted"])
    assert manifest["release_state"] == "planned_preconstruction"
    assert manifest["sources"]
    for source in manifest["sources"]:
        assert source["allowed"] is True
        assert source["licence"] in allowed
        assert source["revision"]
        assert source["licence_sha256"]


def test_generated_licence_hash_is_exact() -> None:
    manifest = read_json(ROOT / "data/manifests/genesis_corpus_v1.json")
    generated = [source for source in manifest["sources"] if source["source_id"].startswith("genesis-")]
    assert generated
    for source in generated:
        licence_path = ROOT / source["licence_file"]
        assert sha256_file(licence_path) == source["licence_sha256"]
