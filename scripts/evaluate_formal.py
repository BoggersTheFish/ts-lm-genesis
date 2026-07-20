#!/usr/bin/env python3
"""Evaluate every frozen trajectory checkpoint for one Genesis v0 formal run."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import subprocess
import time
from typing import Any, Mapping

from tokenizers import Tokenizer

try:
    from scripts.train_formal import optimizer_mapping, validate_formal_pair
except ModuleNotFoundError:
    from train_formal import optimizer_mapping, validate_formal_pair
from tslm.config import ModelConfig, load_frozen_config, read_json, sha256_file
from tslm.corpus_units import load_units
from tslm.formal import (
    formal_generation_summary,
    verify_formal_case_manifest,
    frozen_validation_metrics,
)
from tslm.genesis_eval import (
    generate_case,
    read_jsonl_dicts,
    write_evaluation_jsonl,
)
from tslm.model import GenesisDecoder
from tslm.receipts import build_receipt, command_string, file_records, write_json_atomic
from tslm.training import configure_determinism, load_checkpoint, optimizer_from_mapping


ROOT = Path(__file__).resolve().parents[1]


def check_clean_repository() -> None:
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    if status:
        raise RuntimeError("Formal evaluation requires a clean committed repository")


def verify_existing(summary_path: Path) -> dict[str, Any]:
    summary = read_json(summary_path)
    if sha256_file(summary["records_path"]) != summary["records_sha256"]:
        raise RuntimeError(f"Existing formal evaluation records differ: {summary_path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--paired-config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--run-manifest",
        type=Path,
        default=Path("data/manifests/genesis_v0_formal_run_v1.json"),
    )
    arguments = parser.parse_args()
    check_clean_repository()
    experiment = load_frozen_config(arguments.config)
    paired = load_frozen_config(arguments.paired_config)
    by_arm = {experiment["arm"]: experiment, paired["arm"]: paired}
    validate_formal_pair(
        by_arm["A_next_token_only"],
        by_arm["B_verifier_grounded_semantic_orbit"],
    )
    seed = arguments.seed
    if seed not in experiment["training"]["seeds"]:
        raise ValueError("Evaluation seed is not frozen")
    manifest_lock = arguments.run_manifest.with_suffix(".sha256")
    run_manifest_sha = manifest_lock.read_text(encoding="utf-8").split()[0]
    if sha256_file(arguments.run_manifest) != run_manifest_sha:
        raise RuntimeError("Formal run manifest lock differs")
    run_manifest = read_json(arguments.run_manifest)
    run_record = next(
        record
        for record in run_manifest["runs"]
        if record["arm"] == experiment["arm"] and record["seed"] == seed
    )
    run_dir = Path(run_record["run_directory"])
    training_summary_path = run_dir / "training_summary.json"
    training_summary = read_json(training_summary_path)
    if (
        training_summary["config_sha256"] != sha256_file(arguments.config)
        or training_summary["seed"] != seed
        or training_summary["arm"] != experiment["arm"]
    ):
        raise RuntimeError("Formal evaluation/training identity differs")
    if len(training_summary["trajectory_checkpoints"]) != 6:
        raise RuntimeError("Formal training did not preserve six trajectory checkpoints")
    evaluation_manifest_path = Path(experiment["evaluation"]["manifest_path"])
    if (
        sha256_file(evaluation_manifest_path)
        != experiment["evaluation"]["manifest_sha256"]
    ):
        raise RuntimeError("Formal evaluation manifest hash differs")
    evaluation_manifest = read_json(evaluation_manifest_path)
    tokenizer_path = Path(experiment["tokenizer"]["path"])
    if sha256_file(tokenizer_path) != experiment["tokenizer"]["sha256"]:
        raise RuntimeError("Formal tokenizer hash differs")
    backend = Tokenizer.from_file(str(tokenizer_path))
    tasks_path = Path(evaluation_manifest["semantic_tasks_path"])
    if sha256_file(tasks_path) != evaluation_manifest["semantic_tasks_sha256"]:
        raise RuntimeError("Formal semantic-task artifact hash differs")
    tasks = read_jsonl_dicts(tasks_path)
    cases = verify_formal_case_manifest(
        manifest=evaluation_manifest, tasks=tasks, backend=backend
    )
    case_metadata = evaluation_manifest["cases"]
    validation_record = experiment["evaluation"]["all_validation_units"]
    validation_path = Path(validation_record["path"])
    if sha256_file(validation_path) != validation_record["sha256"]:
        raise RuntimeError("Formal all-validation-unit hash differs")
    validation_arrays = load_units(validation_path)
    configure_determinism(
        seed=seed,
        threads=int(experiment["backend"]["torch_threads"]),
        interop_threads=int(experiment["backend"]["torch_interop_threads"]),
    )
    trajectory_results: list[dict[str, Any]] = []
    evaluation_run_dir = run_dir / "evaluation"
    external_root = Path(run_record["evaluation_directory"])
    for checkpoint_record in training_summary["trajectory_checkpoints"]:
        step = int(checkpoint_record["step"])
        checkpoint = Path(checkpoint_record["path"])
        if sha256_file(checkpoint) != checkpoint_record["sha256"]:
            raise RuntimeError(f"Formal trajectory checkpoint differs at step {step}")
        step_dir = evaluation_run_dir / f"step_{step:06d}"
        records_path = external_root / f"step_{step:06d}" / "evaluation_records.jsonl"
        summary_path = step_dir / "evaluation_summary.json"
        observed_path = step_dir / "evaluation_observed.json"
        receipt_path = step_dir / "evaluation_receipt.json"
        if summary_path.exists():
            summary = verify_existing(summary_path)
            trajectory_results.append(
                {
                    "step": step,
                    "tokens": checkpoint_record["tokens"],
                    "checkpoint_sha256": checkpoint_record["sha256"],
                    "summary_path": str(summary_path),
                    "summary_sha256": sha256_file(summary_path),
                    "records_path": str(records_path),
                    "records_sha256": sha256_file(records_path),
                    "observed_path": str(observed_path),
                    "observed_sha256": sha256_file(observed_path),
                    "receipt_path": str(receipt_path),
                    "receipt_sha256": sha256_file(receipt_path),
                }
            )
            print(json.dumps({"status": "already_evaluated", "step": step}), flush=True)
            continue
        step_dir.mkdir(parents=True, exist_ok=True)
        records_path.parent.mkdir(parents=True, exist_ok=True)
        model = GenesisDecoder(ModelConfig.from_mapping(experiment["model"]))
        optimizer = optimizer_from_mapping(
            model, optimizer_mapping(experiment["training"])
        )
        load_started = time.perf_counter()
        loaded = load_checkpoint(
            checkpoint,
            model=model,
            optimizer=optimizer,
            expected_config_sha256=sha256_file(arguments.config),
            restore_rng=False,
        )
        load_seconds = time.perf_counter() - load_started
        if loaded["step"] != step or loaded["state_sha256"] != checkpoint_record[
            "state_sha256"
        ]:
            raise RuntimeError(f"Loaded formal state differs at step {step}")
        validation_started = time.perf_counter()
        validation = frozen_validation_metrics(
            model=model, arrays=validation_arrays
        )
        validation_seconds = time.perf_counter() - validation_started
        generated: list[dict[str, Any]] = []
        generation_started = time.perf_counter()
        observed_case_latency = 0.0
        for case, metadata in zip(cases, case_metadata, strict=True):
            row = generate_case(
                model=model,
                backend=backend,
                case=case,
                maximum_new_tokens=int(evaluation_manifest["maximum_new_tokens"]),
            )
            observed_case_latency += float(row["latency_seconds"])
            row["latency_seconds"] = 0.0
            row.update(
                {
                    "case_id": metadata["case_id"],
                    "expected_answer_polarity": metadata[
                        "expected_answer_polarity"
                    ],
                    "complexity": metadata["complexity"],
                    "held_out_transformation": metadata[
                        "held_out_transformation"
                    ],
                    "checkpoint_step": step,
                    "arm": experiment["arm"],
                    "seed": seed,
                }
            )
            generated.append(row)
        generation_wall_seconds = time.perf_counter() - generation_started
        write_evaluation_jsonl(records_path, generated)
        generation = formal_generation_summary(generated)
        summary = {
            "schema_version": "tslm.genesis_v0_formal_checkpoint_evaluation.v1",
            "formal_id": experiment["formal_id"],
            "run_id": run_record["run_id"],
            "arm": experiment["arm"],
            "seed": seed,
            "checkpoint": checkpoint_record,
            "loaded_state_sha256": loaded["state_sha256"],
            "evaluation_manifest_sha256": sha256_file(evaluation_manifest_path),
            "validation_units_sha256": validation_record["sha256"],
            "validation": validation,
            "generation": generation,
            "records_path": str(records_path),
            "records_sha256": sha256_file(records_path),
            "exact_parser": "genesis_bare_json_v1_unchanged",
            "diagnostic_parser": "genesis_diagnostic_tolerant_v1",
            "primary_checkpoint": step == int(
                experiment["training"]["optimizer_steps"]
            ),
            "timing_source": "separate observed file and receipt",
        }
        write_json_atomic(summary_path, summary)
        sampled_tokens = int(generation["sampled_tokens"])
        observed = {
            "schema_version": "tslm.genesis_v0_formal_evaluation_observed.v1",
            "run_id": run_record["run_id"],
            "step": step,
            "observed_at_utc": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "checkpoint_load_seconds": load_seconds,
            "all_validation_seconds": validation_seconds,
            "generation_wall_seconds": generation_wall_seconds,
            "summed_case_latency_seconds": observed_case_latency,
            "sampled_tokens": sampled_tokens,
            "inference_sampled_tokens_per_second": (
                sampled_tokens / observed_case_latency
                if observed_case_latency
                else 0.0
            ),
            "peak_host_rss_bytes": int(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            )
            * 1024,
        }
        write_json_atomic(observed_path, observed)
        receipt = build_receipt(
            receipt_type="genesis_v0_formal_checkpoint_evaluation",
            repo_root=ROOT,
            command=command_string(),
            seed=seed,
            configs=[
                {
                    "path": str(arguments.config),
                    "sha256": sha256_file(arguments.config),
                    "lock_sha256": sha256_file(
                        arguments.config.with_suffix(".sha256")
                    ),
                }
            ],
            inputs=[
                {
                    "checkpoint_sha256": checkpoint_record["sha256"],
                    "evaluation_manifest_sha256": sha256_file(
                        evaluation_manifest_path
                    ),
                    "validation_units_sha256": validation_record["sha256"],
                }
            ],
            outputs=file_records(
                [summary_path, records_path, observed_path], base=ROOT
            ),
            metrics={
                "step": step,
                "primary_flip_rate": generation[
                    "primary_heldout_pair_correctness_flip_rate"
                ],
                "verifier_outcome_accuracy": generation[
                    "verifier_outcome_accuracy"
                ],
                "false_accept_rate": generation["false_accept_rate"],
                "sampled_tokens_per_second": observed[
                    "inference_sampled_tokens_per_second"
                ],
            },
            caveats=[
                "Trajectory analysis is diagnostic; final checkpoint remains primary."
            ],
        )
        write_json_atomic(receipt_path, receipt)
        trajectory_results.append(
            {
                "step": step,
                "tokens": checkpoint_record["tokens"],
                "checkpoint_sha256": checkpoint_record["sha256"],
                "summary_path": str(summary_path),
                "summary_sha256": sha256_file(summary_path),
                "records_path": str(records_path),
                "records_sha256": sha256_file(records_path),
                "observed_path": str(observed_path),
                "observed_sha256": sha256_file(observed_path),
                "receipt_path": str(receipt_path),
                "receipt_sha256": sha256_file(receipt_path),
            }
        )
        print(
            json.dumps(
                {
                    "status": "evaluated",
                    "run_id": run_record["run_id"],
                    "step": step,
                    "primary_flip_rate": generation[
                        "primary_heldout_pair_correctness_flip_rate"
                    ],
                    "exact_accuracy": generation["full_exact_verifier_accuracy"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    run_evaluation_manifest = {
        "schema_version": "tslm.genesis_v0_formal_run_evaluation_manifest.v1",
        "formal_id": experiment["formal_id"],
        "run_id": run_record["run_id"],
        "arm": experiment["arm"],
        "seed": seed,
        "run_manifest_sha256": run_manifest_sha,
        "training_summary_path": str(training_summary_path),
        "training_summary_sha256": sha256_file(training_summary_path),
        "evaluation_manifest_sha256": sha256_file(evaluation_manifest_path),
        "trajectory": trajectory_results,
        "primary_step": int(experiment["training"]["optimizer_steps"]),
        "primary_summary_path": next(
            result["summary_path"]
            for result in trajectory_results
            if result["step"] == int(experiment["training"]["optimizer_steps"])
        ),
        "claim_boundary": "Final checkpoint primary; other trajectory points diagnostic.",
    }
    output_manifest = evaluation_run_dir / "evaluation_manifest.json"
    write_json_atomic(output_manifest, run_evaluation_manifest)
    print(
        json.dumps(
            {
                "status": "run_evaluation_complete",
                "run_id": run_record["run_id"],
                "trajectory_checkpoints": len(trajectory_results),
                "manifest_sha256": sha256_file(output_manifest),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
