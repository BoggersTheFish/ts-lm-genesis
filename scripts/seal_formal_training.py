"""Verify and seal compact evidence for all six Genesis v0 formal runs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping

from tslm.config import sha256_file
from tslm.receipts import (
    build_receipt,
    file_records,
    verify_receipt,
    write_json_atomic,
)


EXPECTED_TRAJECTORY_STEPS = [0, 4096, 12288, 24576, 36864, 49152]
EXPECTED_SEEDS = [11, 23, 37]
BASELINE_ARM = "A_next_token_only"
TS_ARM = "B_verifier_grounded_semantic_orbit"


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object at {path}")
    return value


def line_count(path: str | Path) -> int:
    with Path(path).open("rb") as handle:
        return sum(1 for _ in handle)


def require_clean_repository() -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    if status:
        raise RuntimeError("Formal training sealing must start from a clean repository")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()


def verify_receipt_outputs(receipt: Mapping[str, Any]) -> int:
    outputs = receipt["deterministic"]["outputs"]
    verified = 0
    for record in outputs:
        path = Path(record["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(record["bytes"]):
            raise RuntimeError(f"Receipt byte count differs for {path}")
        if sha256_file(path) != record["sha256"]:
            raise RuntimeError(f"Receipt SHA-256 differs for {path}")
        verified += 1
    return verified


def paired_invariants(
    baseline: Mapping[str, Any], objective: Mapping[str, Any]
) -> dict[str, Any]:
    if baseline["seed"] != objective["seed"]:
        raise RuntimeError("Paired formal summaries have different seeds")
    if baseline["arm"] != BASELINE_ARM or objective["arm"] != TS_ARM:
        raise RuntimeError("Formal pair has unexpected arm identities")
    if (
        baseline["shared_initialization_sha256"]
        != objective["shared_initialization_sha256"]
    ):
        raise RuntimeError("Paired shared initialization hashes differ")
    if (
        baseline["data_order"]["unit_index_sequence_sha256"]
        != objective["data_order"]["unit_index_sequence_sha256"]
    ):
        raise RuntimeError("Paired unit orders differ")
    for field in ("steps", "tokens"):
        if baseline["training"][field] != objective["training"][field]:
            raise RuntimeError(f"Paired training {field} differ")
    if baseline["parameters"]["shared"] != objective["parameters"]["shared"]:
        raise RuntimeError("Paired shared parameter counts differ")
    if baseline["parameters"]["auxiliary"] != 0:
        raise RuntimeError("Baseline unexpectedly has auxiliary parameters")
    if objective["parameters"]["auxiliary"] != 1028:
        raise RuntimeError("TS arm auxiliary parameter count differs from freeze")
    return {
        "seed": baseline["seed"],
        "shared_initialization_sha256": baseline[
            "shared_initialization_sha256"
        ],
        "unit_index_sequence_sha256": baseline["data_order"][
            "unit_index_sequence_sha256"
        ],
        "steps_per_arm": baseline["training"]["steps"],
        "tokens_per_arm": baseline["training"]["tokens"],
        "shared_parameters": baseline["parameters"]["shared"],
        "reported_auxiliary_parameter_difference": objective["parameters"][
            "auxiliary"
        ],
        "matched": True,
    }


def verify_run(
    *,
    repo_root: Path,
    run_record: Mapping[str, Any],
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    run_dir = repo_root / run_record["run_directory"]
    summary_path = run_dir / "training_summary.json"
    receipt_path = run_dir / "training_receipt.json"
    sampled_path = run_dir / "sampled_metrics.jsonl"
    events_path = run_dir / "execution_events.jsonl"
    summary = read_json(summary_path)
    receipt = read_json(receipt_path)
    if not verify_receipt(receipt):
        raise RuntimeError(f"Training receipt does not verify: {receipt_path}")
    if summary["run_id"] != run_record["run_id"]:
        raise RuntimeError("Training summary run ID differs from frozen manifest")
    if summary["arm"] != run_record["arm"] or summary["seed"] != run_record["seed"]:
        raise RuntimeError("Training summary arm/seed differs from frozen manifest")
    if summary["config_sha256"] != run_record["config_sha256"]:
        raise RuntimeError("Training config SHA differs from frozen manifest")
    if (
        summary["data_order"]["unit_index_sequence_sha256"]
        != run_record["data_order_sha256"]
    ):
        raise RuntimeError("Training data-order SHA differs from frozen manifest")
    if summary["training"]["steps"] != 49152:
        raise RuntimeError("Formal optimizer-step budget differs")
    if summary["training"]["tokens"] != 25165824:
        raise RuntimeError("Formal token budget differs")
    if summary["training"]["nan_or_nonfinite_observed"]:
        raise RuntimeError("Nonfinite training value was recorded")
    if summary["primary_checkpoint_policy"] != "final_step_49152_only":
        raise RuntimeError("Primary checkpoint policy differs")
    trajectory = summary["trajectory_checkpoints"]
    if [record["step"] for record in trajectory] != EXPECTED_TRAJECTORY_STEPS:
        raise RuntimeError("Trajectory checkpoint steps differ from freeze")
    if summary["final_checkpoint"] != trajectory[-1]:
        raise RuntimeError("Final checkpoint is not the primary trajectory endpoint")

    raw_path = Path(summary["training"]["raw_metrics_path"])
    raw_sha = sha256_file(raw_path)
    raw_rows = line_count(raw_path)
    if raw_sha != summary["training"]["raw_metrics_sha256"]:
        raise RuntimeError("Raw step-metric SHA differs from summary")
    if raw_rows != 49152:
        raise RuntimeError("Raw step-metric row count differs")
    if sha256_file(sampled_path) != summary["training"]["sampled_metrics_sha256"]:
        raise RuntimeError("Sampled metric SHA differs from summary")

    copied_manifests: list[dict[str, Any]] = []
    generated_paths: list[Path] = []
    for checkpoint in trajectory:
        checkpoint_path = Path(checkpoint["path"])
        if sha256_file(checkpoint_path) != checkpoint["sha256"]:
            raise RuntimeError(f"Checkpoint SHA differs: {checkpoint_path}")
        source_manifest = Path(f"{checkpoint_path}.manifest.json")
        source_value = read_json(source_manifest)
        if source_value != checkpoint:
            raise RuntimeError(f"Checkpoint manifest content differs: {source_manifest}")
        destination = (
            output_root
            / "checkpoint_manifests"
            / f"seed_{summary['seed']}"
            / summary["arm"]
            / source_manifest.name
        )
        write_json_atomic(destination, source_value)
        generated_paths.append(destination)
        copied_manifests.append(
            {
                **checkpoint,
                "source_manifest_path": str(source_manifest),
                "source_manifest_sha256": sha256_file(source_manifest),
                "committed_manifest_path": str(destination.relative_to(repo_root)),
                "committed_manifest_sha256": sha256_file(destination),
                "checkpoint_hash_verified": True,
            }
        )

    receipt_outputs_verified = verify_receipt_outputs(receipt)
    evidence = {
        "execution_index": run_record["execution_index"],
        "run_id": summary["run_id"],
        "arm": summary["arm"],
        "seed": summary["seed"],
        "config_sha256": summary["config_sha256"],
        "corpus_manifest_sha256": summary["corpus_manifest_sha256"],
        "tokenizer_sha256": summary["tokenizer_sha256"],
        "units_sha256": summary["units_sha256"],
        "run_manifest_sha256": summary["run_manifest_sha256"],
        "shared_initialization_sha256": summary[
            "shared_initialization_sha256"
        ],
        "full_initialization_sha256": summary["full_initialization_sha256"],
        "data_order": summary["data_order"],
        "parameters": summary["parameters"],
        "training": summary["training"],
        "initial_validation": summary["initial_validation"],
        "final_validation": summary["final_validation"],
        "final_checkpoint": summary["final_checkpoint"],
        "final_state_sha256": summary["final_state_sha256"],
        "trajectory_checkpoints": copied_manifests,
        "resume_events": summary["resume_events"],
        "exact_resume_probe": summary["exact_resume_probe"],
        "raw_metrics": {
            "path": str(raw_path),
            "bytes": raw_path.stat().st_size,
            "sha256": raw_sha,
            "rows": raw_rows,
        },
        "compact_evidence": {
            "training_summary_path": str(summary_path.relative_to(repo_root)),
            "training_summary_sha256": sha256_file(summary_path),
            "training_receipt_path": str(receipt_path.relative_to(repo_root)),
            "training_receipt_sha256": sha256_file(receipt_path),
            "training_receipt_id": receipt["receipt_id"],
            "sampled_metrics_path": str(sampled_path.relative_to(repo_root)),
            "sampled_metrics_sha256": sha256_file(sampled_path),
            "execution_events_path": str(events_path.relative_to(repo_root)),
            "execution_events_sha256": sha256_file(events_path),
        },
        "verification": {
            "receipt_verified": True,
            "receipt_outputs_verified": receipt_outputs_verified,
            "raw_metric_rows_verified": True,
            "trajectory_checkpoint_hashes_verified": len(trajectory),
            "primary_final_checkpoint_verified": True,
        },
    }
    return evidence, summary, generated_paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-manifest",
        type=Path,
        default=Path("data/manifests/genesis_v0_formal_run_v1.json"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/formal_training"),
    )
    arguments = parser.parse_args()
    repo_root = Path.cwd().resolve()
    sealer_commit = require_clean_repository()
    run_manifest_path = arguments.run_manifest.resolve()
    run_manifest = read_json(run_manifest_path)
    lock_path = run_manifest_path.with_suffix(".sha256")
    lock_sha = lock_path.read_text(encoding="utf-8").split()[0]
    run_manifest_sha = sha256_file(run_manifest_path)
    if lock_sha != run_manifest_sha:
        raise RuntimeError("Frozen formal run-manifest lock differs")
    if not run_manifest["frozen"] or not run_manifest["executable"]:
        raise RuntimeError("Formal run manifest is not executable and frozen")
    records = sorted(run_manifest["runs"], key=lambda item: item["execution_index"])
    if len(records) != 6:
        raise RuntimeError("Expected exactly six formal runs")

    output_root = arguments.output_root.resolve()
    run_evidence: list[dict[str, Any]] = []
    summaries: dict[tuple[int, str], dict[str, Any]] = {}
    generated_paths: list[Path] = []
    for record in records:
        evidence, summary, copied = verify_run(
            repo_root=repo_root,
            run_record=record,
            output_root=output_root,
        )
        run_evidence.append(evidence)
        summaries[(summary["seed"], summary["arm"])] = summary
        generated_paths.extend(copied)

    if sorted({seed for seed, _ in summaries}) != EXPECTED_SEEDS:
        raise RuntimeError("Formal seed set differs")
    pairs = [
        paired_invariants(
            summaries[(seed, BASELINE_ARM)], summaries[(seed, TS_ARM)]
        )
        for seed in EXPECTED_SEEDS
    ]
    ts_summaries = [summaries[(seed, TS_ARM)] for seed in EXPECTED_SEEDS]
    for summary in ts_summaries:
        gradient_norms = summary["training"]["gradient_norms"]
        for name in ("gradient_norm_verifier_head", "gradient_norm_tension_head"):
            if gradient_norms[name]["positive_steps"] <= 0:
                raise RuntimeError(f"Auxiliary gradients were never positive: {name}")

    resume_counter = Counter()
    for evidence in run_evidence:
        resume_counter[evidence["run_id"]] = len(evidence["resume_events"])
    exact_probe_runs = [
        evidence["run_id"]
        for evidence in run_evidence
        if evidence["exact_resume_probe"]
        and evidence["exact_resume_probe"]["passed"]
    ]
    if exact_probe_runs != ["genesis-v0-formal-v1-A-seed11"]:
        raise RuntimeError("The preregistered exact resume probe does not verify")

    aggregate = {
        "runs": len(run_evidence),
        "paired_seeds": EXPECTED_SEEDS,
        "tokens_per_run": 25165824,
        "tokens_all_runs": sum(item["training"]["tokens"] for item in run_evidence),
        "steps_all_runs": sum(item["training"]["steps"] for item in run_evidence),
        "raw_metric_rows_all_runs": sum(item["raw_metrics"]["rows"] for item in run_evidence),
        "trajectory_checkpoints": sum(
            len(item["trajectory_checkpoints"]) for item in run_evidence
        ),
        "wall_seconds_all_runs": sum(
            item["training"]["wall_seconds"] for item in run_evidence
        ),
        "wall_tokens_per_second_by_run": {
            item["run_id"]: item["training"]["wall_tokens_per_second"]
            for item in run_evidence
        },
        "peak_host_rss_bytes_max": max(
            item["training"]["peak_host_rss_bytes"] for item in run_evidence
        ),
        "resume_events_by_run": dict(resume_counter),
        "exact_resume_probe_passed_runs": exact_probe_runs,
        "receipts_verified": len(run_evidence),
        "checkpoint_hashes_verified": sum(
            item["verification"]["trajectory_checkpoint_hashes_verified"]
            for item in run_evidence
        ),
        "all_nonfinite_flags_false": True,
        "all_final_checkpoints_primary": True,
    }
    manifest = {
        "schema_version": "tslm.genesis_v0_formal_training_manifest.v1",
        "manifest_id": "genesis-v0-formal-training-v1",
        "formal_id": run_manifest["formal_id"],
        "sealed_sprint_commit": run_manifest["sealed_sprint_commit"],
        "sealer_commit": sealer_commit,
        "repository_clean_at_seal_start": True,
        "run_manifest_path": str(run_manifest_path.relative_to(repo_root)),
        "run_manifest_sha256": run_manifest_sha,
        "runner_amendment_path": "data/manifests/genesis_v0_formal_runner_amendment_v1.json",
        "runner_amendment_sha256": sha256_file(
            repo_root
            / "data/manifests/genesis_v0_formal_runner_amendment_v1.json"
        ),
        "primary_checkpoint_policy": "final_step_49152_only",
        "paired_invariants": pairs,
        "aggregate": aggregate,
        "runs": run_evidence,
        "large_artifact_policy": run_manifest["large_artifact_policy"],
        "claim_boundary": "Training evidence only; no scientific comparison is made before frozen evaluation.",
    }
    manifest_path = output_root / "training_manifest.json"
    write_json_atomic(manifest_path, manifest)
    generated_paths.append(manifest_path)
    receipt = build_receipt(
        receipt_type="genesis_v0_formal_training_seal",
        repo_root=repo_root,
        command=(
            "python -m scripts.seal_formal_training "
            "--run-manifest data/manifests/genesis_v0_formal_run_v1.json "
            "--output-root artifacts/formal_training"
        ),
        seed=None,
        inputs=[
            {
                "path": str(run_manifest_path.relative_to(repo_root)),
                "sha256": run_manifest_sha,
            },
            *[
                {
                    "path": item["compact_evidence"]["training_receipt_path"],
                    "sha256": item["compact_evidence"]["training_receipt_sha256"],
                }
                for item in run_evidence
            ],
        ],
        outputs=file_records(generated_paths, base=repo_root),
        metrics=aggregate,
        caveats=[manifest["claim_boundary"]],
    )
    receipt_path = output_root / "training_seal_receipt.json"
    write_json_atomic(receipt_path, receipt)
    if not verify_receipt(read_json(receipt_path)):
        raise RuntimeError("Formal training seal receipt does not verify")
    print(
        json.dumps(
            {
                "checkpoint_hashes_verified": aggregate[
                    "checkpoint_hashes_verified"
                ],
                "manifest": str(manifest_path.relative_to(repo_root)),
                "raw_metric_rows": aggregate["raw_metric_rows_all_runs"],
                "receipt": str(receipt_path.relative_to(repo_root)),
                "runs": aggregate["runs"],
                "tokens": aggregate["tokens_all_runs"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
