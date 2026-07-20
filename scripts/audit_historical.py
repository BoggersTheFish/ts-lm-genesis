#!/usr/bin/env python3
"""Create a machine-readable ledger for read-only historical evidence.

The script never fetches, checks out, or writes into a historical repository.
It records the exact Git objects and hashes of the files cited by the narrative
audit so that later readers can distinguish evidence from recollection.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import stat
import subprocess
from typing import Any

from tslm.receipts import write_json_atomic


PINNED_EXODUS = "8c8770dfedab4767fc3145ccf37d212ba969d0ac"
PINNED_EXODUS_TAG = "exodus-phase3-orbit-observer-v1"

# Keep this list narrow: every entry is used by docs/HISTORICAL_LLM_AUDIT.md.
SOURCES: dict[str, list[tuple[str, str]]] = {
    "TensionLM": [
        ("HEAD", "PUBLIC_EVIDENCE.md"),
        ("HEAD", "PLAN.md"),
        ("HEAD", "README.md"),
        ("HEAD", "model.py"),
        ("HEAD", "baseline.py"),
        ("HEAD", "train.py"),
        # The pre-archive report contains the original 1.1M narrative.
        ("485fdbf", "README.md"),
    ],
    "Ten-SON-LM": [
        ("HEAD", "README.md"),
        ("HEAD", "docs/scientific_report.md"),
        ("HEAD", "experiments/milestone1_v1.json"),
        ("HEAD", "tension_lm/config.py"),
        ("HEAD", "tension_lm/model/cell.py"),
        ("HEAD", "tension_lm/model/tension.py"),
        ("HEAD", "scripts/train.py"),
    ],
    "TensionForge": [
        ("HEAD", "README.md"),
        ("HEAD", "receipts/runtime_saxpy_receipt.json"),
        ("HEAD", "receipts/runtime_matmul_receipt.json"),
        ("HEAD", "receipts/ten_son_forward_parity_receipt.json"),
        ("HEAD", "receipts/ten_son_training_step_parity_receipt.json"),
        ("HEAD", "receipts/ten_son_training_trajectory_benchmark_receipt.json"),
    ],
    "ts-chat-language": [
        ("HEAD", "README.md"),
        ("HEAD", "artifacts/vertical_slice/evaluation_report.json"),
        ("HEAD", "artifacts/vertical_slice_challenge/challenge_report.json"),
        ("HEAD", "artifacts/vertical_slice_challenge/challenge_report_baseline.json"),
    ],
    "BoggersTheAI": [
        ("HEAD", "README.md"),
        ("HEAD", "core/language/tslc.py"),
        ("HEAD", "inference/tension_lm/model.py"),
        ("HEAD", "inference/tension_lm/baseline.py"),
        ("HEAD", "inference/tension_forge/README.md"),
    ],
    "TS-Benchmarks": [
        ("HEAD", "README.md"),
        ("HEAD", "schemas/benchmark_receipt.schema.json"),
        ("HEAD", "ts_benchmarks/receipts.py"),
    ],
    "ts-exodus": [
        (PINNED_EXODUS, "docs/CLAIMS.md"),
        (PINNED_EXODUS, "docs/DATASET_CARD.md"),
        (PINNED_EXODUS, "docs/phase1-depth2-report.md"),
        (PINNED_EXODUS, "docs/phase2-stable-residual-report.md"),
        (PINNED_EXODUS, "docs/phase2a-response-code-report.md"),
        (PINNED_EXODUS, "docs/phase3-orbit-atlas-report.md"),
        (PINNED_EXODUS, "docs/phase3-orbit-observer-report.md"),
        (PINNED_EXODUS, "configs/phase3-orbit-observer-v1.json"),
    ],
}

SUPPLEMENTAL_FILES = [
    "artifacts/h2h/wave02_pilot_report.json",
    "artifacts/h2h/wave02_pilot_report.md",
    "configs/h2h_22m_softmax.json",
    "configs/h2h_22m_tension.json",
]


class AuditError(RuntimeError):
    """Raised when the supposedly immutable evidence cannot be verified."""


def run_git(repository: Path, *arguments: str, binary: bool = False) -> bytes | str:
    result = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=False,
        capture_output=True,
        text=not binary,
        timeout=30,
    )
    if result.returncode:
        stderr = result.stderr.decode() if binary else result.stderr
        raise AuditError(
            f"git {' '.join(arguments)} failed in {repository}: {stderr.strip()}"
        )
    return result.stdout


def source_record(repository: Path, revision: str, relative_path: str) -> dict[str, Any]:
    commit = str(run_git(repository, "rev-parse", f"{revision}^{{commit}}")).strip()
    object_id = str(run_git(repository, "rev-parse", f"{commit}:{relative_path}")).strip()
    content = run_git(repository, "show", f"{commit}:{relative_path}", binary=True)
    assert isinstance(content, bytes)
    return {
        "revision_requested": revision,
        "commit": commit,
        "path": relative_path,
        "git_blob": object_id,
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def writable_entries(root: Path) -> list[str]:
    writable: list[str] = []
    for directory, directories, files in os.walk(root):
        for name in [*directories, *files]:
            path = Path(directory, name)
            try:
                mode = path.lstat().st_mode
            except OSError:
                continue
            if stat.S_ISLNK(mode):
                continue
            if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                writable.append(str(path.relative_to(root)))
    return sorted(writable)


def repository_record(root: Path, name: str) -> dict[str, Any]:
    repository = root / name
    if not (repository / ".git").exists():
        raise AuditError(f"Missing historical clone: {repository}")
    head = str(run_git(repository, "rev-parse", "HEAD")).strip()
    status = str(run_git(repository, "status", "--porcelain=v1", "--untracked-files=all"))
    tags = [tag for tag in str(run_git(repository, "tag", "--points-at", "HEAD")).splitlines() if tag]
    record: dict[str, Any] = {
        "repository": f"BoggersTheFish/{name}",
        "snapshot_path": str(repository.resolve()),
        "origin": str(run_git(repository, "remote", "get-url", "origin")).strip(),
        "head": head,
        "tree": str(run_git(repository, "rev-parse", "HEAD^{tree}")).strip(),
        "commit_time": str(run_git(repository, "show", "-s", "--format=%cI", "HEAD")).strip(),
        "tags_at_head": sorted(tags),
        "clean": not status.strip(),
        "read_only_snapshot": not writable_entries(repository),
        "writable_entries": writable_entries(repository),
        "cited_sources": [
            source_record(repository, revision, path)
            for revision, path in SOURCES[name]
        ],
    }
    if name == "ts-exodus":
        resolved_tag = str(
            run_git(repository, "rev-parse", f"{PINNED_EXODUS_TAG}^{{commit}}")
        ).strip()
        record["pin"] = {
            "required_tag": PINNED_EXODUS_TAG,
            "required_commit": PINNED_EXODUS,
            "tag_resolved_commit": resolved_tag,
            "verified": head == PINNED_EXODUS and resolved_tag == PINNED_EXODUS,
        }
        if not record["pin"]["verified"]:
            raise AuditError("EXODUS snapshot does not match the required tag and commit")
    return record


def supplemental_record(root: Path | None) -> dict[str, Any]:
    if root is None:
        return {
            "available": False,
            "provenance": "not supplied",
            "files": [],
        }
    files: list[dict[str, Any]] = []
    for relative in SUPPLEMENTAL_FILES:
        path = root / relative
        if not path.is_file():
            continue
        content = path.read_bytes()
        files.append(
            {
                "path": relative,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    git_probe = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    is_git_repository = git_probe.returncode == 0 and git_probe.stdout.strip() == "true"
    return {
        "available": bool(files),
        "snapshot_path": str(root.resolve()),
        "is_git_repository": is_git_repository,
        "provenance": (
            "local supplemental evidence; weaker than a commit-addressed source"
        ),
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--supplemental-root", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/historical_audit/source_manifest.json"),
    )
    arguments = parser.parse_args()

    manifest = {
        "schema_version": "tslm.historical_source_manifest.v1",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": (
            "Read-only local Git object inspection; no historical worktree was modified"
        ),
        "repositories": [
            repository_record(arguments.snapshot_root.resolve(), name)
            for name in SOURCES
        ],
        "supplemental": supplemental_record(
            arguments.supplemental_root.resolve()
            if arguments.supplemental_root is not None
            else None
        ),
    }
    write_json_atomic(arguments.output, manifest)
    print(f"wrote {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
