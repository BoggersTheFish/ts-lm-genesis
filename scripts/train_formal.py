#!/usr/bin/env python3
"""Execute one hash-frozen, resumable Genesis v0 formal training run."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import tempfile
import time
from typing import Any, Mapping

import torch
from tokenizers import Tokenizer

try:
    from scripts.train_floor_pilot import exact_resume_probe, tensor_state_sha256
except ModuleNotFoundError:
    from train_floor_pilot import exact_resume_probe, tensor_state_sha256

from tslm.config import ModelConfig, load_frozen_config, read_json, sha256_file
from tslm.experiment import (
    FrozenUnitDataset,
    data_order_receipt,
    learning_rate_for_step,
    learning_rate_schedule_steps,
    set_learning_rate,
)
from tslm.genesis_eval import load_corpus_records, validation_metrics
from tslm.model import GenesisDecoder
from tslm.objectives import objective_config
from tslm.receipts import (
    build_receipt,
    command_string,
    file_records,
    verify_receipt,
    write_json_atomic,
)
from tslm.training import (
    configure_determinism,
    load_checkpoint,
    optimizer_from_mapping,
    save_checkpoint,
    state_hash,
    training_step,
)


ROOT = Path(__file__).resolve().parents[1]


def optimizer_mapping(training: Mapping[str, Any]) -> dict[str, Any]:
    optimizer = training["optimizer"]
    return {
        "name": "AdamW",
        "learning_rate": float(optimizer["learning_rate_peak"]),
        "betas": list(optimizer["betas"]),
        "epsilon": float(optimizer["epsilon"]),
        "weight_decay": float(optimizer["weight_decay"]),
    }


OBJECTIVE_WEIGHT_NAMES = (
    "next_token_weight",
    "orbit_weight",
    "verifier_weight",
    "tension_weight",
    "decomposition_weight",
)

BASELINE_OBJECTIVE_WEIGHTS = {
    "next_token_weight": 1.0,
    "orbit_weight": 0.0,
    "verifier_weight": 0.0,
    "tension_weight": 0.0,
    "decomposition_weight": 0.0,
}

FORMAL_PAIR_SPECS = {
    "genesis-v0-objective-trial-v1": {
        "baseline_arm": "A_next_token_only",
        "objective_arm": "B_verifier_grounded_semantic_orbit",
        "baseline_auxiliary_heads": False,
        "objective_auxiliary_heads": True,
        "objective_weights": {
            "next_token_weight": 1.0,
            "orbit_weight": 0.1,
            "verifier_weight": 0.2,
            "tension_weight": 0.1,
            "decomposition_weight": 0.1,
        },
    },
    "genesis-v1-orbit-isolation-v1": {
        "baseline_arm": "A_next_token_only",
        "objective_arm": "B_semantic_orbit_only",
        "baseline_auxiliary_heads": False,
        "objective_auxiliary_heads": False,
        "objective_weights": {
            "next_token_weight": 1.0,
            "orbit_weight": 0.1,
            "verifier_weight": 0.0,
            "tension_weight": 0.0,
            "decomposition_weight": 0.0,
        },
    },
}


def formal_pair_spec(formal_id: str) -> Mapping[str, Any]:
    try:
        return FORMAL_PAIR_SPECS[formal_id]
    except KeyError as exc:
        raise ValueError(
            f"Unregistered formal experiment: {formal_id}"
        ) from exc


def registered_objective_weights(
    config: Mapping[str, Any],
) -> dict[str, float]:
    return {
        name: float(config["objectives"][name])
        for name in OBJECTIVE_WEIGHT_NAMES
    }


def validate_formal_pair(
    baseline: Mapping[str, Any], objective: Mapping[str, Any]
) -> None:
    for field in (
        "schema_version",
        "formal_id",
        "frozen",
        "executable",
        "runner",
        "authorization",
        "backend",
        "tokenizer",
        "data",
        "training",
        "evaluation",
        "decision_rule",
        "claim_boundary",
    ):
        if baseline[field] != objective[field]:
            raise ValueError(
                f"Formal arms differ in controlled field: {field}"
            )

    if baseline["executable"] is not True:
        raise ValueError("Formal configuration is not executable")

    spec = formal_pair_spec(str(baseline["formal_id"]))

    if baseline["arm"] != spec["baseline_arm"]:
        raise ValueError("Formal baseline arm identity differs")
    if objective["arm"] != spec["objective_arm"]:
        raise ValueError("Formal objective arm identity differs")

    baseline_model = dict(baseline["model"])
    objective_model = dict(objective["model"])

    baseline_auxiliary = baseline_model.pop("auxiliary_heads")
    objective_auxiliary = objective_model.pop("auxiliary_heads")

    if baseline_auxiliary is not spec["baseline_auxiliary_heads"]:
        raise ValueError(
            "Formal baseline auxiliary-head policy differs"
        )
    if objective_auxiliary is not spec["objective_auxiliary_heads"]:
        raise ValueError(
            "Formal objective auxiliary-head policy differs"
        )
    if baseline_model != objective_model:
        raise ValueError("Formal transformer trunks differ")

    if (
        registered_objective_weights(baseline)
        != BASELINE_OBJECTIVE_WEIGHTS
    ):
        raise ValueError("Formal baseline objective weights differ")

    if (
        registered_objective_weights(objective)
        != spec["objective_weights"]
    ):
        raise ValueError(
            "Formal objective weights differ from the registered experiment"
        )



def resolve_formal_pair(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Resolve and validate a registered formal experiment pair."""

    if first["formal_id"] != second["formal_id"]:
        raise ValueError("Formal pair experiment identities differ")

    spec = formal_pair_spec(str(first["formal_id"]))
    by_arm: dict[str, Mapping[str, Any]] = {}

    for config in (first, second):
        arm = str(config["arm"])
        if arm in by_arm:
            raise ValueError("Formal pair contains a duplicate arm")
        by_arm[arm] = config

    try:
        baseline = by_arm[str(spec["baseline_arm"])]
        objective = by_arm[str(spec["objective_arm"])]
    except KeyError as exc:
        raise ValueError(
            "Formal pair is missing a registered arm"
        ) from exc

    validate_formal_pair(baseline, objective)
    return baseline, objective

def validate_parent_science(config: Mapping[str, Any]) -> None:
    parent_record = config["derived_from_sealed_sprint_config"]
    parent_path = Path(parent_record["path"])
    if sha256_file(parent_path) != parent_record["sha256"]:
        raise RuntimeError("Sealed sprint parent config hash differs")
    parent = load_frozen_config(parent_path)
    if parent["model"] != config["model"] or parent["objectives"] != config["objectives"]:
        raise RuntimeError("Executable config changed frozen model/objectives")
    training = config["training"]
    parent_training = parent["training"]
    comparisons = {
        "seeds": training["seeds"],
        "tokens_per_seed": training["tokens_per_seed"],
        "batch_size": training["batch_size"],
        "gradient_accumulation_steps": training["gradient_accumulation_steps"],
        "tokens_per_step": training["tokens_per_step"],
        "optimizer_steps": training["optimizer_steps"],
    }
    for name, value in comparisons.items():
        if value != parent_training[name]:
            raise RuntimeError(f"Executable config changed frozen training field {name}")
    optimizer = training["optimizer"]
    for name in (
        "learning_rate_peak",
        "learning_rate_minimum",
        "warmup_steps",
        "schedule",
        "betas",
        "epsilon",
        "weight_decay",
        "gradient_clip_norm",
    ):
        if optimizer[name] != parent_training[name]:
            raise RuntimeError(f"Executable config changed frozen optimizer field {name}")


def checkpoint_record(
    *,
    path: Path,
    model: GenesisDecoder,
    optimizer: torch.optim.Optimizer,
    step: int,
    seed: int,
    config_sha256: str,
    dataset: FrozenUnitDataset,
    total_steps: int,
    reason: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    record = save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        step=step,
        seed=seed,
        config_sha256=config_sha256,
        sampler_state={
            "kind": "stateless_domain_epoch_permutation_v1",
            "next_step": step,
            "completed_data_order_sha256": dataset.order_sha256(
                seed=seed, steps=step
            ),
        },
        extra={
            "tokens": step * dataset.tokens_per_step,
            "total_steps": total_steps,
            "reason": reason,
        },
    )
    record.update(
        {
            "save_seconds": time.perf_counter() - started,
            "tokens": step * dataset.tokens_per_step,
            "reason": reason,
        }
    )
    write_json_atomic(path.with_suffix(".pt.manifest.json"), record)
    return record


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(value), sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()


def trim_jsonl(path: Path, completed_step: int) -> int:
    if not path.exists():
        return 0
    retained: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            value = json.loads(line)
            if int(value["step"]) <= completed_step:
                retained.append(line)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.writelines(retained)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return len(retained)


def load_metric_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def aggregate_training(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot aggregate empty formal training metrics")
    metric_names = [
        name
        for name in (
            "total",
            "next_token",
            "orbit",
            "verifier",
            "tension",
            "decomposition",
        )
        if any(name in row for row in rows)
    ]
    gradient_names = (
        "gradient_norm_before_clip",
        "gradient_norm_verifier_head",
        "gradient_norm_tension_head",
    )
    return {
        "mean_losses": {
            name: sum(float(row[name]) for row in rows if name in row)
            / sum(name in row for row in rows)
            for name in metric_names
        },
        "gradient_norms": {
            name: {
                "minimum": min(float(row[name]) for row in rows if name in row),
                "maximum": max(float(row[name]) for row in rows if name in row),
                "mean": sum(float(row[name]) for row in rows if name in row)
                / sum(name in row for row in rows),
                "positive_steps": sum(float(row[name]) > 0 for row in rows if name in row),
            }
            for name in gradient_names
            if any(name in row for row in rows)
        },
        "step_compute_seconds": sum(float(row["step_seconds"]) for row in rows),
        "minimum_instant_tokens_per_second": min(
            float(row["instant_tokens_per_second"]) for row in rows
        ),
        "maximum_instant_tokens_per_second": max(
            float(row["instant_tokens_per_second"]) for row in rows
        ),
        "nan_or_nonfinite_observed": False,
    }



def formal_trajectory_steps(
    training: Mapping[str, Any],
) -> tuple[int, ...]:
    """Validate and return the frozen trajectory checkpoint sequence."""

    run_steps = training.get("optimizer_steps")
    if (
        isinstance(run_steps, bool)
        or not isinstance(run_steps, int)
        or run_steps < 1
    ):
        raise ValueError(
            "Formal optimizer-step count must be a positive integer"
        )

    raw_steps = training.get("trajectory_checkpoint_steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError(
            "Formal trajectory checkpoints must be a non-empty list"
        )

    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in raw_steps
    ):
        raise ValueError(
            "Formal trajectory checkpoints must contain only integers"
        )

    trajectory = tuple(raw_steps)

    if trajectory[0] != 0:
        raise ValueError(
            "Formal trajectory checkpoints must start at zero"
        )

    if trajectory[-1] != run_steps:
        raise ValueError(
            "Formal trajectory checkpoints must end at the run horizon"
        )

    if any(
        left >= right
        for left, right in zip(trajectory, trajectory[1:])
    ):
        raise ValueError(
            "Formal trajectory checkpoints must be strictly increasing"
        )

    return trajectory


def check_clean_repository() -> None:
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    if status:
        raise RuntimeError("Formal training requires a clean committed repository")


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
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-step", type=int)
    arguments = parser.parse_args()
    check_clean_repository()
    experiment = load_frozen_config(arguments.config)
    paired = load_frozen_config(arguments.paired_config)
    baseline, objective = resolve_formal_pair(
        experiment,
        paired,
    )
    validate_parent_science(experiment)
    validate_parent_science(paired)
    seed = arguments.seed
    training = experiment["training"]
    if seed not in training["seeds"]:
        raise ValueError(f"Seed {seed} is not frozen in the formal config")
    manifest_lock = arguments.run_manifest.with_suffix(".sha256")
    lock_hash = manifest_lock.read_text(encoding="utf-8").split()[0]
    if sha256_file(arguments.run_manifest) != lock_hash:
        raise RuntimeError("Formal run manifest SHA lock differs")
    run_manifest = read_json(arguments.run_manifest)
    config_record = next(
        record
        for record in run_manifest["configs"]
        if record["arm"] == experiment["arm"]
    )
    config_sha = sha256_file(arguments.config)
    if config_record["sha256"] != config_sha:
        raise RuntimeError("Formal run manifest/config hash differs")
    run_record = next(
        record
        for record in run_manifest["runs"]
        if record["arm"] == experiment["arm"] and record["seed"] == seed
    )
    if run_record["status_at_freeze"] != "authorized_not_started":
        raise RuntimeError("Formal run was not authorized at freeze")
    gate = read_json(experiment["authorization"]["gate_path"])
    if (
        sha256_file(experiment["authorization"]["gate_path"])
        != experiment["authorization"]["gate_sha256"]
        or gate["formal_training_authorized"] is not True
    ):
        raise RuntimeError("Corrective floor gate does not authorize training")
    dataset = FrozenUnitDataset(
        manifest_path=experiment["data"]["manifest_path"],
        expected_manifest_sha256=experiment["data"]["manifest_sha256"],
        expected_units_sha256=experiment["data"]["units_sha256"],
        expected_tokenizer_sha256=experiment["tokenizer"]["sha256"],
        domain_cycle=experiment["data"]["domain_cycle"],
    )
    steps = int(training["optimizer_steps"])
    schedule_steps = learning_rate_schedule_steps(training)
    if steps * dataset.tokens_per_step != int(training["tokens_per_seed"]):
        raise RuntimeError("Formal token and optimizer-step counts differ")
    stop_after = arguments.stop_after_step
    if stop_after is not None and (
        stop_after <= 0
        or stop_after > steps
        or stop_after % int(training["recovery_checkpoint_every_steps"])
    ):
        raise ValueError("Stop step must be a frozen recovery boundary")
    determinism = configure_determinism(
        seed=seed,
        threads=int(experiment["backend"]["torch_threads"]),
        interop_threads=int(experiment["backend"]["torch_interop_threads"]),
    )
    architecture = ModelConfig.from_mapping(experiment["model"])
    model = GenesisDecoder(architecture)
    optimizer = optimizer_from_mapping(model, optimizer_mapping(training))
    objectives = objective_config(experiment["objectives"])
    if model.parameter_counts() != experiment["parameter_accounting"]:
        raise RuntimeError("Formal parameter accounting differs")
    run_dir = Path(run_record["run_directory"])
    checkpoint_dir = Path(run_record["checkpoint_directory"])
    progress_path = checkpoint_dir / "progress.json"
    raw_metrics = checkpoint_dir / "step_metrics.jsonl"
    sampled_metrics = run_dir / "sampled_metrics.jsonl"
    event_path = run_dir / "execution_events.jsonl"
    summary_path = run_dir / "training_summary.json"
    receipt_path = run_dir / "training_receipt.json"
    if summary_path.exists() and receipt_path.exists():
        summary = read_json(summary_path)
        receipt = read_json(receipt_path)
        checkpoint = Path(summary["final_checkpoint"]["path"])
        if (
            summary["config_sha256"] != config_sha
            or sha256_file(checkpoint) != summary["final_checkpoint"]["sha256"]
            or not verify_receipt(receipt)
        ):
            raise RuntimeError("Existing completed formal run fails identity checks")
        print(json.dumps({"status": "already_complete", "run_id": run_record["run_id"]}))
        return 0
    if summary_path.exists() and not arguments.resume:
        raise RuntimeError("Incomplete formal receipt exists; use --resume to seal it")
    records = load_corpus_records(experiment["data"]["artifact_root"])
    backend = Tokenizer.from_file(str(experiment["tokenizer"]["path"]))
    trajectory_sequence = formal_trajectory_steps(training)
    trajectory_steps = set(trajectory_sequence)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    invocation_started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    segment_started = time.perf_counter()
    if progress_path.exists():
        if not arguments.resume:
            raise RuntimeError("Incomplete formal run exists; use --resume")
        progress = read_json(progress_path)
        if progress["config_sha256"] != config_sha or progress["seed"] != seed:
            raise RuntimeError("Formal progress identity differs")
        latest = progress["latest_checkpoint"]
        latest_path = Path(latest["path"])
        if sha256_file(latest_path) != latest["sha256"]:
            raise RuntimeError("Formal recovery checkpoint hash differs")
        loaded = load_checkpoint(
            latest_path,
            model=model,
            optimizer=optimizer,
            expected_config_sha256=config_sha,
            restore_rng=True,
        )
        completed = int(loaded["step"])
        if (
            completed != int(latest["step"])
            or loaded["state_sha256"] != latest["state_sha256"]
            or loaded["sampler_state"]["next_step"] != completed
        ):
            raise RuntimeError("Formal recovery state does not resume exactly")
        trim_jsonl(raw_metrics, completed)
        trim_jsonl(sampled_metrics, completed)
        progress["resume_events"].append(
            {
                "resumed_at_utc": invocation_started,
                "checkpoint": latest,
                "loaded_state_sha256": loaded["state_sha256"],
                "next_step": completed,
                "duplicate_logged_steps": 0,
            }
        )
        append_jsonl(
            event_path,
            {
                "event": "resume",
                "at_utc": invocation_started,
                "step": completed,
                "checkpoint_sha256": latest["sha256"],
                "state_sha256": loaded["state_sha256"],
            },
        )
    else:
        if arguments.resume:
            raise RuntimeError("No formal progress exists to resume")
        if any(checkpoint_dir.iterdir()) or any(run_dir.iterdir()):
            raise FileExistsError("New formal run targets are not empty")
        shared_initialization = tensor_state_sha256(model.shared_state_dict())
        full_initialization = state_hash(model)
        initial_validation = validation_metrics(
            model=model,
            backend=backend,
            records=records,
            steps=int(training["monitor_validation_steps"]),
        )
        initial = checkpoint_record(
            path=checkpoint_dir / "step_000000.pt",
            model=model,
            optimizer=optimizer,
            step=0,
            seed=seed,
            config_sha256=config_sha,
            dataset=dataset,
            total_steps=steps,
            reason="initialization",
        )
        progress = {
            "schema_version": "tslm.formal_training_progress.v1",
            "formal_id": experiment["formal_id"],
            "run_id": run_record["run_id"],
            "arm": experiment["arm"],
            "seed": seed,
            "config_path": str(arguments.config),
            "config_sha256": config_sha,
            "run_manifest_sha256": lock_hash,
            "status": "running",
            "started_at_utc": invocation_started,
            "wall_seconds_accumulated": 0.0,
            "completed_step": 0,
            "latest_checkpoint": initial,
            "trajectory_checkpoints": [initial],
            "rolling_recovery_checkpoint": None,
            "resume_events": [],
            "exact_resume_probe": None,
            "shared_initialization_sha256": shared_initialization,
            "full_initialization_sha256": full_initialization,
            "initial_validation": initial_validation,
            "determinism": determinism,
            "data_order": data_order_receipt(dataset, seed=seed, steps=steps),
        }
        write_json_atomic(progress_path, progress)
        append_jsonl(
            event_path,
            {
                "event": "start",
                "at_utc": invocation_started,
                "step": 0,
                "initialization_sha256": full_initialization,
            },
        )
        completed = 0
    monitor_every = int(training["monitor_validation_every_steps"])
    recovery_every = int(training["recovery_checkpoint_every_steps"])
    sample_every = int(training["sample_log_every_steps"])
    probe = training["exact_resume_probe"]
    while completed < steps:
        if (
            progress["exact_resume_probe"] is None
            and experiment["arm"] == probe["arm"]
            and seed == int(probe["seed"])
            and completed == int(probe["after_step"])
        ):
            checkpoint = Path(progress["latest_checkpoint"]["path"])
            if int(progress["latest_checkpoint"]["step"]) != completed:
                raise RuntimeError("Exact probe step lacks a matching checkpoint")
            probe_result, metrics, elapsed = exact_resume_probe(
                checkpoint=checkpoint,
                model=model,
                optimizer=optimizer,
                architecture=architecture,
                training=training,
                objectives=objectives,
                dataset=dataset,
                seed=seed,
                config_sha256=config_sha,
                step=completed,
            )
            progress["exact_resume_probe"] = probe_result
            unit = dataset.batch(step=completed, seed=seed)[2]
            completed += 1
        else:
            learning_rate = learning_rate_for_step(
                step=completed,
                total_steps=schedule_steps,
                warmup_steps=int(training["optimizer"]["warmup_steps"]),
                peak=float(training["optimizer"]["learning_rate_peak"]),
                minimum=float(training["optimizer"]["learning_rate_minimum"]),
            )
            set_learning_rate(optimizer, learning_rate)
            inputs, batch, unit = dataset.batch(step=completed, seed=seed)
            tick = time.perf_counter()
            metrics = training_step(
                model=model,
                optimizer=optimizer,
                input_ids=inputs,
                objective_batch=batch,
                objective_config=objectives,
                gradient_clip_norm=float(
                    training["optimizer"]["gradient_clip_norm"]
                ),
            )
            elapsed = time.perf_counter() - tick
            completed += 1
        for name, value in metrics.items():
            if isinstance(value, (int, float)) and not math.isfinite(float(value)):
                raise RuntimeError(
                    f"Non-finite formal metric at step {completed}: {name}={value}"
                )
        row: dict[str, Any] = {
            "step": completed,
            "tokens": completed * dataset.tokens_per_step,
            "unit": unit,
            "step_seconds": elapsed,
            "instant_tokens_per_second": dataset.tokens_per_step / elapsed,
            **metrics,
        }
        if completed % monitor_every == 0 or completed == steps:
            row["monitor_validation"] = validation_metrics(
                model=model,
                backend=backend,
                records=records,
                steps=int(training["monitor_validation_steps"]),
            )
        append_jsonl(raw_metrics, row)
        if completed % sample_every == 0 or completed in trajectory_steps:
            append_jsonl(sampled_metrics, row)
        save_boundary = completed % recovery_every == 0 or completed in trajectory_steps
        if save_boundary:
            if completed in trajectory_steps:
                reason = "primary_final" if completed == steps else "trajectory"
                destination = checkpoint_dir / f"step_{completed:06d}.pt"
            else:
                reason = "rolling_recovery"
                destination = checkpoint_dir / "recovery_latest.pt"
            saved = checkpoint_record(
                path=destination,
                model=model,
                optimizer=optimizer,
                step=completed,
                seed=seed,
                config_sha256=config_sha,
                dataset=dataset,
                total_steps=steps,
                reason=reason,
            )
            progress["latest_checkpoint"] = saved
            if completed in trajectory_steps:
                progress["trajectory_checkpoints"].append(saved)
            else:
                progress["rolling_recovery_checkpoint"] = saved
            progress["completed_step"] = completed
            progress["wall_seconds_accumulated"] = float(
                progress["wall_seconds_accumulated"]
            ) + (time.perf_counter() - segment_started)
            segment_started = time.perf_counter()
            write_json_atomic(progress_path, progress)
            print(
                json.dumps(
                    {
                        "run_id": run_record["run_id"],
                        "step": completed,
                        "tokens": completed * dataset.tokens_per_step,
                        "latest_loss": metrics["total"],
                        "checkpoint": str(destination),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        if stop_after is not None and completed == stop_after:
            if not save_boundary:
                raise RuntimeError("Planned stop lacks a recovery checkpoint")
            progress["status"] = "planned_stop"
            write_json_atomic(progress_path, progress)
            append_jsonl(
                event_path,
                {
                    "event": "planned_stop",
                    "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "step": completed,
                    "checkpoint_sha256": progress["latest_checkpoint"]["sha256"],
                },
            )
            print(json.dumps({"status": "planned_stop", "step": completed}))
            return 0
    progress["wall_seconds_accumulated"] = float(
        progress["wall_seconds_accumulated"]
    ) + (time.perf_counter() - segment_started)
    final_validation = validation_metrics(
        model=model,
        backend=backend,
        records=records,
        steps=int(training["monitor_validation_steps"]),
    )
    rows = load_metric_rows(raw_metrics)
    if len(rows) != steps or [row["step"] for row in rows] != list(range(1, steps + 1)):
        raise RuntimeError("Formal raw metrics do not contain each step exactly once")
    aggregate = aggregate_training(rows)
    final_checkpoint = progress["trajectory_checkpoints"][-1]
    if final_checkpoint["step"] != steps:
        raise RuntimeError("Formal final trajectory checkpoint is missing")
    total_tokens = steps * dataset.tokens_per_step
    summary = {
        "schema_version": "tslm.genesis_v0_formal_training_arm.v1",
        "formal_id": experiment["formal_id"],
        "run_id": run_record["run_id"],
        "arm": experiment["arm"],
        "seed": seed,
        "config_path": str(arguments.config),
        "config_sha256": config_sha,
        "run_manifest_sha256": lock_hash,
        "corpus_manifest_sha256": experiment["data"]["manifest_sha256"],
        "units_sha256": experiment["data"]["units_sha256"],
        "tokenizer_sha256": experiment["tokenizer"]["sha256"],
        "data_order": progress["data_order"],
        "determinism": progress["determinism"],
        "parameters": model.parameter_counts(),
        "shared_initialization_sha256": progress["shared_initialization_sha256"],
        "full_initialization_sha256": progress["full_initialization_sha256"],
        "initial_validation": progress["initial_validation"],
        "final_validation": final_validation,
        "training": {
            "started_at_utc": progress["started_at_utc"],
            "completed_at_utc": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "steps": steps,
            "tokens": total_tokens,
            "wall_seconds": progress["wall_seconds_accumulated"],
            "wall_tokens_per_second": total_tokens
            / float(progress["wall_seconds_accumulated"]),
            "compute_tokens_per_second": total_tokens
            / float(aggregate["step_compute_seconds"]),
            "peak_host_rss_bytes": int(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            )
            * 1024,
            "raw_metrics_path": str(raw_metrics),
            "raw_metrics_sha256": sha256_file(raw_metrics),
            "sampled_metrics_path": str(sampled_metrics),
            "sampled_metrics_sha256": sha256_file(sampled_metrics),
            **aggregate,
        },
        "trajectory_checkpoints": progress["trajectory_checkpoints"],
        "rolling_recovery_checkpoint": progress["rolling_recovery_checkpoint"],
        "resume_events": progress["resume_events"],
        "exact_resume_probe": progress["exact_resume_probe"],
        "final_checkpoint": final_checkpoint,
        "final_state_sha256": state_hash(model, optimizer),
        "primary_checkpoint_policy": "final_step_49152_only",
        "claim_boundary": "Training evidence only; evaluation determines the scientific result.",
    }
    write_json_atomic(summary_path, summary)
    output_paths = [
        summary_path,
        sampled_metrics,
        raw_metrics,
        event_path,
        *(Path(item["path"]) for item in progress["trajectory_checkpoints"]),
        *(
            Path(item["path"]).with_suffix(".pt.manifest.json")
            for item in progress["trajectory_checkpoints"]
        ),
    ]
    if progress["rolling_recovery_checkpoint"] is not None:
        recovery_path = Path(progress["rolling_recovery_checkpoint"]["path"])
        output_paths.extend(
            [recovery_path, recovery_path.with_suffix(".pt.manifest.json")]
        )
    append_jsonl(
        event_path,
        {
            "event": "complete",
            "at_utc": summary["training"]["completed_at_utc"],
            "step": steps,
            "final_checkpoint_sha256": final_checkpoint["sha256"],
        },
    )
    receipt = build_receipt(
        receipt_type="genesis_v0_formal_training_arm",
        repo_root=ROOT,
        command=command_string(),
        seed=seed,
        configs=[
            {
                "path": str(arguments.config),
                "sha256": config_sha,
                "lock_sha256": sha256_file(arguments.config.with_suffix(".sha256")),
            }
        ],
        inputs=[progress["data_order"]],
        outputs=file_records(output_paths, base=ROOT),
        metrics={
            "steps": steps,
            "tokens": total_tokens,
            "wall_tokens_per_second": summary["training"]["wall_tokens_per_second"],
            "compute_tokens_per_second": summary["training"][
                "compute_tokens_per_second"
            ],
            "resume_events": len(summary["resume_events"]),
            "exact_resume_probe_passed": bool(
                summary["exact_resume_probe"]
                and summary["exact_resume_probe"]["passed"]
            ),
        },
        caveats=["Final checkpoint is primary; no evaluation-based selection."],
    )
    write_json_atomic(receipt_path, receipt)
    progress["status"] = "complete"
    progress["completed_step"] = steps
    progress["summary_path"] = str(summary_path)
    progress["summary_sha256"] = sha256_file(summary_path)
    progress["receipt_path"] = str(receipt_path)
    progress["receipt_sha256"] = sha256_file(receipt_path)
    write_json_atomic(progress_path, progress)
    print(
        json.dumps(
            {
                "status": "complete",
                "run_id": run_record["run_id"],
                "wall_seconds": summary["training"]["wall_seconds"],
                "wall_tokens_per_second": summary["training"][
                    "wall_tokens_per_second"
                ],
                "final_checkpoint_sha256": final_checkpoint["sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
