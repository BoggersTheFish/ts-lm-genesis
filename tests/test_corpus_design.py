from __future__ import annotations

from pathlib import Path

from tslm.config import load_frozen_config, read_json, sha256_file


ROOT = Path(__file__).resolve().parents[1]


def test_corpus_build_config_and_final_manifest_preserve_revision_lineage() -> None:
    config = load_frozen_config(ROOT / "configs/genesis_corpus_v1.json")
    manifest_path = ROOT / config["planned_manifest_path"]
    manifest = read_json(manifest_path)
    assert manifest["manifest_revision"] == 1
    assert manifest["release_state"] == "audited_frozen"
    assert (
        config["planned_manifest_sha256"]
        == manifest["planned_manifest_revision_0_sha256"]
    )
    lock = (ROOT / "data/manifests/genesis_corpus_v1.sha256").read_text(
        encoding="utf-8"
    ).split()[0]
    assert lock == sha256_file(manifest_path)
    assert config["licence_policy"]["reject"] == [
        "NOASSERTION",
        "unknown",
        "conflicting",
        "unverifiable",
    ]


def test_every_planned_source_is_pinned_and_licence_allowed() -> None:
    manifest = read_json(ROOT / "data/manifests/genesis_corpus_v1.json")
    config = load_frozen_config(ROOT / "configs/genesis_corpus_v1.json")
    allowed = set(config["licence_policy"]["allow"])
    assert manifest["release_state"] == "audited_frozen"
    assert manifest["sources"]
    for source in manifest["sources"]:
        assert source["allowed"] is True
        assert source["licence"] in allowed
        assert source["revision"]
        assert source["licence_sha256"]


def test_every_final_manifest_artifact_hash_is_exact() -> None:
    manifest = read_json(ROOT / "data/manifests/genesis_corpus_v1.json")
    for artifact in manifest["artifacts"]:
        path = ROOT / artifact["path"]
        assert path.stat().st_size == artifact["bytes"]
        assert sha256_file(path) == artifact["sha256"]
    for section in (
        "construction_receipt",
        "deterministic_replay",
        "rejected_preflight",
    ):
        assert sha256_file(ROOT / manifest[section]["path"]) == manifest[section][
            "sha256"
        ]


def test_generated_licence_hash_is_exact() -> None:
    manifest = read_json(ROOT / "data/manifests/genesis_corpus_v1.json")
    generated = [source for source in manifest["sources"] if source["source_id"].startswith("genesis-")]
    assert generated
    for source in generated:
        licence_path = ROOT / source["licence_file"]
        assert sha256_file(licence_path) == source["licence_sha256"]
