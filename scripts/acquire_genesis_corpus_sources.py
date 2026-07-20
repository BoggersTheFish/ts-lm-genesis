#!/usr/bin/env python3
"""Acquire and verify only the frozen Genesis corpus-v1 natural sources."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from tslm.config import config_identity, load_frozen_config, read_json, sha256_file
from tslm.receipts import build_receipt, command_string, write_json_atomic


def git(repository: Path, *arguments: str, timeout: int = 120) -> str:
    result = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={repository.resolve()}",
            "-C",
            str(repository),
            *arguments,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(
            f"git -C {repository} {' '.join(arguments)} failed: "
            f"{result.stderr.strip()}"
        )
    return result.stdout.strip()


def checkout_source(source: dict[str, Any], root: Path) -> dict[str, Any]:
    destination = root / source["source_id"]
    repository = str(source["repository"])
    revision = str(source["revision"])
    if not destination.exists():
        root.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{source['source_id']}-", dir=root)
        )
        try:
            # The directory created by mkdtemp must itself be the clone target's
            # parent because git clone rejects a non-empty destination.
            clone = temporary / "repository"
            result = subprocess.run(
                [
                    "git",
                    "clone",
                    "--filter=blob:none",
                    "--no-checkout",
                    repository,
                    str(clone),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode:
                raise RuntimeError(
                    f"git clone failed for {source['source_id']}: "
                    f"{result.stderr.strip()}"
                )
            git(clone, "checkout", "--detach", revision, timeout=300)
            os.replace(clone, destination)
        finally:
            try:
                temporary.rmdir()
            except OSError:
                # Preserve a failed acquisition for inspection; never delete an
                # uncertain tree automatically.
                pass

    if not (destination / ".git").is_dir():
        raise RuntimeError(f"Acquisition path is not a Git checkout: {destination}")
    head = git(destination, "rev-parse", "HEAD")
    origin = git(destination, "remote", "get-url", "origin")
    status = git(destination, "status", "--porcelain=v1", "--untracked-files=all")
    if head != revision:
        raise RuntimeError(
            f"{source['source_id']} is at {head}, frozen revision is {revision}"
        )
    if origin.rstrip("/") != repository.rstrip("/"):
        raise RuntimeError(
            f"{source['source_id']} origin differs: {origin!r} != {repository!r}"
        )
    if status:
        raise RuntimeError(f"Natural source checkout is dirty: {destination}")

    licence = destination / source["licence_file"]
    observed_licence = sha256_file(licence)
    if observed_licence != source["licence_sha256"]:
        raise RuntimeError(
            f"Licence hash mismatch for {source['source_id']}: {observed_licence}"
        )
    selected_files = sorted(destination.glob(source["paths"][0]))
    if not selected_files:
        raise RuntimeError(f"No selected XHTML in {destination}")
    return {
        "source_id": source["source_id"],
        "repository": repository,
        "path": str(destination),
        "revision": head,
        "tree_sha256": git(destination, "rev-parse", "HEAD^{tree}"),
        "clean": True,
        "licence": source["licence"],
        "licence_path": str(licence.relative_to(destination)),
        "licence_sha256": observed_licence,
        "selected_file_count": len(selected_files),
        "selected_files": [
            {
                "path": str(path.relative_to(destination)),
                "bytes": path.stat().st_size,
                "raw_sha256": sha256_file(path),
            }
            for path in selected_files
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/genesis_corpus_v1.json")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/genesis_corpus_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/dataset_v1/source_acquisition.json"),
    )
    arguments = parser.parse_args()
    config = load_frozen_config(arguments.config)
    manifest = read_json(arguments.manifest)
    if sha256_file(arguments.manifest) != config["planned_manifest_sha256"]:
        raise RuntimeError("Frozen build config does not match the planned manifest")
    manifest_sources = {item["source_id"]: item for item in manifest["sources"]}
    natural_sources = []
    for pin in config["natural_sources"]:
        source = manifest_sources.get(pin["source_id"])
        if source is None or source["kind"] != "natural_english":
            raise RuntimeError(f"Natural source is absent from manifest: {pin}")
        if source["repository"] != pin["repository"] or source["revision"] != pin["revision"]:
            raise RuntimeError(f"Config/manifest source pin differs: {pin['source_id']}")
        if not source["allowed"] or source["licence"] not in config["licence_policy"]["allow"]:
            raise RuntimeError(f"Disallowed natural source: {pin['source_id']}")
        natural_sources.append(source)

    root = Path(config["external_source_root"]).resolve()
    source_records = [checkout_source(source, root) for source in natural_sources]
    root_repo = Path(__file__).resolve().parents[1]
    identity = config_identity(arguments.config)
    receipt = build_receipt(
        receipt_type="genesis_corpus_v1_source_acquisition",
        repo_root=root_repo,
        command=command_string(),
        seed=int(config["seed"]),
        configs=[
            {
                "path": str(arguments.config),
                "sha256": identity["sha256"],
                "lock_path": str(Path(identity["lock_path"]).relative_to(root_repo)),
                "lock_sha256": identity["lock_sha256"],
            }
        ],
        inputs=[
            {
                "path": str(arguments.manifest),
                "sha256": sha256_file(arguments.manifest),
                "release_state": manifest["release_state"],
            }
        ],
        outputs=source_records,
        metrics={
            "source_count": len(source_records),
            "selected_file_count": sum(
                record["selected_file_count"] for record in source_records
            ),
            "all_commits_exact": True,
            "all_licence_hashes_exact": True,
            "all_checkouts_clean": True,
        },
        caveats=[
            "Acquisition is metadata/text only; no model or large corpus was downloaded.",
            "External source checkouts are read-only evidence inputs after this receipt.",
        ],
    )
    write_json_atomic(arguments.output, receipt)
    print(
        json.dumps(
            {
                "receipt_id": receipt["receipt_id"],
                "sources": len(source_records),
                "selected_files": sum(
                    item["selected_file_count"] for item in source_records
                ),
                "output": str(arguments.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
