#!/usr/bin/env python3
"""Create the final tracked-file, config, receipt, and commit audit ledger."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any

from tslm.config import config_identity, load_frozen_config, sha256_file
from tslm.receipts import stable_hash, verify_receipt, write_json_atomic


def git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def tracked_files(root: Path, excluded: Path) -> list[dict[str, Any]]:
    paths = [
        Path(line)
        for line in git(root, "ls-files", "--cached", "--others", "--exclude-standard").splitlines()
        if line
    ]
    records: list[dict[str, Any]] = []
    for relative in sorted(paths, key=str):
        path = root / relative
        if path.resolve() == excluded.resolve() or not path.is_file():
            continue
        records.append(
            {
                "path": str(relative),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "git_blob": git(root, "hash-object", str(relative)),
            }
        )
    return records


def commits(root: Path) -> list[dict[str, str]]:
    records = []
    for line in git(
        root, "log", "--reverse", "--format=%H%x09%cI%x09%s"
    ).splitlines():
        commit, timestamp, subject = line.split("\t", 2)
        records.append(
            {"commit": commit, "timestamp": timestamp, "subject": subject}
        )
    return records


def configs(root: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted([*(root / "configs").glob("*.json"), *(root / "benchmarks").glob("*.json")]):
        value = load_frozen_config(path)
        identity = config_identity(path)
        records.append(
            {
                "config_name": value["config_name"],
                "schema_version": value["schema_version"],
                "path": str(path.relative_to(root)),
                "sha256": identity["sha256"],
                "lock_path": str(Path(identity["lock_path"]).relative_to(root)),
                "lock_sha256": identity["lock_sha256"],
                "verified": True,
            }
        )
    return records


def receipts(root: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted((root / "artifacts").rglob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "receipt_id" in value and "deterministic" in value:
            records.append(
                {
                    "path": str(path.relative_to(root)),
                    "receipt_id": value["receipt_id"],
                    "receipt_type": value["deterministic"].get("receipt_type"),
                    "verified": verify_receipt(value),
                }
            )
    backend = json.loads(
        (root / "artifacts/backend_benchmark/results.json").read_text(encoding="utf-8")
    )
    records.append(
        {
            "path": "artifacts/backend_benchmark/results.json#receipts",
            "receipt_type": "embedded_backend_benchmark_cases",
            "count": len(backend["receipts"]),
            "verified": all(verify_receipt(value) for value in backend["receipts"]),
        }
    )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/sprint_manifest.json")
    )
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = arguments.output.resolve()
    file_records = tracked_files(root, destination)
    config_records = configs(root)
    receipt_records = receipts(root)
    deterministic = {
        "schema_version": "tslm.sprint_manifest.deterministic.v1",
        "base_commit": git(root, "rev-parse", "HEAD"),
        "historical_exodus_pin": {
            "tag": "exodus-phase3-orbit-observer-v1",
            "commit": "8c8770dfedab4767fc3145ccf37d212ba969d0ac",
        },
        "selected_backend": "pytorch_cpu_eager_4_threads",
        "selected_tokenizer_sha256": "baf2443361c1904e6b9f5212385d6fec1f5f46a9ef7175b17b52b58f2aa7b1f7",
        "large_training_started": False,
        "files": file_records,
        "configs": config_records,
        "receipts": receipt_records,
        "commits": commits(root),
    }
    manifest = {
        "schema_version": "tslm.sprint_manifest.v1",
        "manifest_id": stable_hash(deterministic),
        "deterministic": deterministic,
        "observed": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_status": git(root, "status", "--porcelain=v1", "--untracked-files=all").splitlines(),
        },
    }
    if not all(record["verified"] for record in config_records):
        raise RuntimeError("A frozen config did not verify")
    if not all(record["verified"] for record in receipt_records):
        raise RuntimeError("A receipt did not verify")
    write_json_atomic(destination, manifest)
    print(
        json.dumps(
            {
                "manifest_id": manifest["manifest_id"],
                "files": len(file_records),
                "configs": len(config_records),
                "receipts": len(receipt_records),
                "commits": len(deterministic["commits"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
