#!/usr/bin/env python3
"""Run the frozen paired Genesis v0 capability-floor pilot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import time
from typing import Any, Mapping

import torch
from tokenizers import Tokenizer

from tslm.config import (
    ModelConfig,
    load_frozen_config,
    sha256_file,
)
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
    write_json_atomic,
)
from tslm.training import (
    assert_exact_training_state,
    configure_determinism,
    load_checkpoint,
    optimizer_from_mapping,
    save_checkpoint,
    state_hash,
    training_step,
)


ROOT = Path(__file__).resolve().parents[1]


def tensor_state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        contiguous = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(str(tuple(contiguous.shape)).encode("ascii"))
        digest.update(contiguous.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def validate_paired_configs(
    baseline: Mapping[str, Any], objective: Mapping[str, Any]
) -> None:
    for field in (
        "schema_version",
        "pilot_id",
        "frozen",
        "executable",
        "backend",
        "tokenizer",
        "data",
        "training",
        "evaluation",
        "floor_gate",
    ):
        if baseline[field] != objective[field]:
            raise ValueError(f"Pilot arms differ in controlled field: {field}")
    if baseline["executable"] is not True:
        raise ValueError("Pilot configuration is not executable")
    baseline_model = dict(baseline["model"])
    objective_model = dict(objective["model"])
    if baseline_model.pop("auxiliary_heads") is not False:
        raise ValueError("Pilot baseline unexpectedly has auxiliary heads")
    if objective_model.pop("auxiliary_heads") is not True:
        raise ValueError("Pilot objective arm lacks auxiliary heads")
    if baseline_model != objective_model:
        raise ValueError("Pilot transformer trunks differ")
    baseline_objectives = baseline["objectives"]
    if any(
        baseline_objectives[name] != 0.0
        for name in (
            "orbit_weight",
            "verifier_weight",
            "tension_weight",
            "decomposition_weight",
        )
    ):
        raise ValueError("Baseline has a non-token objective")


def optimizer_mapping(training: Mapping[str, Any]) -> dict[str, Any]:
    optimizer = training["optimizer"]
    return {
        "name": "AdamW",
        "learning_rate": float(optimizer["learning_rate_peak"]),
        "betas": list(optimizer["betas"]),
        "epsilon": float(optimizer["epsilon"]),
        "weight_decay": float(optimizer["weight_decay"]),
    }


def checkpoint_for_step(
    *,
    destination: Path,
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
        destination,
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
    record["save_seconds"] = time.perf_counter() - started
    record["tokens"] = step * dataset.tokens_per_step
    record["reason"] = reason
    write_json_atomic(destination.with_suffix(".pt.manifest.json"), record)
    return record


def exact_resume_probe(
    *,
    checkpoint: Path,
    model: GenesisDecoder,
    optimizer: torch.optim.Optimizer,
    architecture: ModelConfig,
    training: Mapping[str, Any],
    objectives: Any,
    dataset: FrozenUnitDataset,
    seed: int,
    config_sha256: str,
    step: int,
) -> tuple[dict[str, Any], dict[str, float | int], float]:
    if step >= int(training["optimizer_steps"]):
        raise ValueError("Resume probe needs a following step")
    learning_rate = learning_rate_for_step(
        step=step,
        total_steps=learning_rate_schedule_steps(training),
        warmup_steps=int(training["optimizer"]["warmup_steps"]),
        peak=float(training["optimizer"]["learning_rate_peak"]),
        minimum=float(training["optimizer"]["learning_rate_minimum"]),
    )
    inputs, batch, unit = dataset.batch(step=step, seed=seed)
    set_learning_rate(optimizer, learning_rate)
    started = time.perf_counter()
    primary_metrics = training_step(
        model=model,
        optimizer=optimizer,
        input_ids=inputs,
        objective_batch=batch,
        objective_config=objectives,
        gradient_clip_norm=float(training["optimizer"]["gradient_clip_norm"]),
    )
    primary_seconds = time.perf_counter() - started

    resumed = GenesisDecoder(architecture)
    resumed_optimizer = optimizer_from_mapping(resumed, optimizer_mapping(training))
    loaded = load_checkpoint(
        checkpoint,
        model=resumed,
        optimizer=resumed_optimizer,
        expected_config_sha256=config_sha256,
        restore_rng=True,
    )
    if loaded["step"] != step or loaded["sampler_state"]["next_step"] != step:
        raise RuntimeError("Resume checkpoint step/sampler position differs")
    set_learning_rate(resumed_optimizer, learning_rate)
    resumed_metrics = training_step(
        model=resumed,
        optimizer=resumed_optimizer,
        input_ids=inputs,
        objective_batch=batch,
        objective_config=objectives,
        gradient_clip_norm=float(training["optimizer"]["gradient_clip_norm"]),
    )
    exact_hash = assert_exact_training_state(
        model, optimizer, resumed, resumed_optimizer
    )
    metric_keys = set(primary_metrics) | set(resumed_metrics)
    for key in metric_keys:
        left = float(primary_metrics[key])
        right = float(resumed_metrics[key])
        if left != right:
            raise RuntimeError(f"Resume metric differs for {key}: {left} != {right}")
    return (
        {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": loaded["sha256"],
            "probed_next_step": step + 1,
            "unit": unit,
            "learning_rate": learning_rate,
            "exact_state_sha256": exact_hash,
            "metrics_exact": True,
            "passed": True,
        },
        primary_metrics,
        primary_seconds,
    )


def run_arm(
    *,
    experiment: Mapping[str, Any],
    config_path: Path,
    dataset: FrozenUnitDataset,
    records: list[dict[str, Any]],
    backend: Tokenizer,
    run_root: Path,
    checkpoint_root: Path,
) -> dict[str, Any]:
    arm = str(experiment["arm"])
    training = experiment["training"]
    seed = int(training["seed"])
    steps = int(training["optimizer_steps"])
    tokens = int(training["tokens"])
    if steps * dataset.tokens_per_step != tokens:
        raise ValueError("Pilot token/step count differs from frozen units")
    config_sha = sha256_file(config_path)
    architecture = ModelConfig.from_mapping(experiment["model"])
    objectives = objective_config(experiment["objectives"])
    determinism = configure_determinism(
        seed=seed,
        threads=int(experiment["backend"]["torch_threads"]),
        interop_threads=int(experiment["backend"]["torch_interop_threads"]),
    )
    model = GenesisDecoder(architecture)
    if model.parameter_counts() != experiment["parameter_accounting"]:
        raise RuntimeError("Pilot parameter accounting differs")
    shared_initialization_sha = tensor_state_sha256(model.shared_state_dict())
    full_initialization_sha = state_hash(model)
    optimizer = optimizer_from_mapping(model, optimizer_mapping(training))
    arm_run = run_root / arm
    arm_run.mkdir(parents=True, exist_ok=True)
    arm_checkpoints = checkpoint_root / arm
    if arm_checkpoints.exists() and any(arm_checkpoints.glob("*.pt")):
        raise FileExistsError(f"Pilot checkpoint target is not empty: {arm_checkpoints}")
    arm_checkpoints.mkdir(parents=True, exist_ok=True)
    raw_metrics = arm_checkpoints / "step_metrics.jsonl"
    sampled_metrics = arm_run / "sampled_metrics.jsonl"
    data_order = data_order_receipt(dataset, seed=seed, steps=steps)
    initial_validation = validation_metrics(
        model=model,
        backend=backend,
        records=records,
        steps=int(experiment["evaluation"]["validation_steps"]),
    )
    checkpoint_records: list[dict[str, Any]] = []
    checkpoint_steps = set(int(value) for value in training["checkpoint_steps"])
    if 0 not in checkpoint_steps or steps not in checkpoint_steps:
        raise ValueError("Pilot checkpoints must include initialization and final")
    checkpoint_records.append(
        checkpoint_for_step(
            destination=arm_checkpoints / "step_000000.pt",
            model=model,
            optimizer=optimizer,
            step=0,
            seed=seed,
            config_sha256=config_sha,
            dataset=dataset,
            total_steps=steps,
            reason="initialization",
        )
    )
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    training_started = time.perf_counter()
    completed = 0
    cumulative_tokens = 0
    resume_probe: dict[str, Any] | None = None
    minimum_aux_gradients = {
        "gradient_norm_verifier_head": float("inf"),
        "gradient_norm_tension_head": float("inf"),
    }
    maximum_aux_gradients = {
        "gradient_norm_verifier_head": 0.0,
        "gradient_norm_tension_head": 0.0,
    }
    positive_aux_gradient_steps = {
        "gradient_norm_verifier_head": 0,
        "gradient_norm_tension_head": 0,
    }
    with raw_metrics.open("w", encoding="utf-8") as raw, sampled_metrics.open(
        "w", encoding="utf-8"
    ) as sampled:
        while completed < steps:
            if completed == int(training["resume_probe_after_step"]):
                checkpoint = arm_checkpoints / f"step_{completed:06d}.pt"
                resume_probe, metrics, elapsed = exact_resume_probe(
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
                unit = dataset.batch(step=completed, seed=seed)[2]
                completed += 1
            else:
                step = completed
                learning_rate = learning_rate_for_step(
                    step=step,
                    total_steps=steps,
                    warmup_steps=int(training["optimizer"]["warmup_steps"]),
                    peak=float(training["optimizer"]["learning_rate_peak"]),
                    minimum=float(training["optimizer"]["learning_rate_minimum"]),
                )
                set_learning_rate(optimizer, learning_rate)
                inputs, batch, unit = dataset.batch(step=step, seed=seed)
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
            cumulative_tokens += dataset.tokens_per_step
            for name in minimum_aux_gradients:
                if name in metrics:
                    value = float(metrics[name])
                    minimum_aux_gradients[name] = min(
                        minimum_aux_gradients[name], value
                    )
                    maximum_aux_gradients[name] = max(
                        maximum_aux_gradients[name], value
                    )
                    positive_aux_gradient_steps[name] += int(value > 0.0)
            for name, value in metrics.items():
                if isinstance(value, (int, float)) and not __import__("math").isfinite(
                    float(value)
                ):
                    raise RuntimeError(
                        f"Non-finite pilot metric at step {completed}: {name}={value}"
                    )
            row = {
                "step": completed,
                "tokens": cumulative_tokens,
                "unit": unit,
                "step_seconds": elapsed,
                "instant_tokens_per_second": dataset.tokens_per_step / elapsed,
                **metrics,
            }
            raw.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            raw.flush()
            if completed % int(training["sample_log_every_steps"]) == 0 or completed in checkpoint_steps:
                sampled.write(
                    json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                )
                sampled.flush()
            if completed in checkpoint_steps and completed != 0:
                checkpoint_records.append(
                    checkpoint_for_step(
                        destination=arm_checkpoints / f"step_{completed:06d}.pt",
                        model=model,
                        optimizer=optimizer,
                        step=completed,
                        seed=seed,
                        config_sha256=config_sha,
                        dataset=dataset,
                        total_steps=steps,
                        reason=(
                            "primary_final" if completed == steps else "trajectory"
                        ),
                    )
                )
    training_seconds = time.perf_counter() - training_started
    final_validation = validation_metrics(
        model=model,
        backend=backend,
        records=records,
        steps=int(experiment["evaluation"]["validation_steps"]),
    )
    final_checkpoint = checkpoint_records[-1]
    if final_checkpoint["step"] != steps:
        raise RuntimeError("Final pilot checkpoint is not primary final step")
    summary = {
        "schema_version": "tslm.floor_pilot_training_arm.v1",
        "pilot_id": experiment["pilot_id"],
        "arm": arm,
        "config_path": str(config_path),
        "config_sha256": config_sha,
        "data_manifest_path": experiment["data"]["manifest_path"],
        "data_manifest_sha256": experiment["data"]["manifest_sha256"],
        "tokenizer_sha256": experiment["tokenizer"]["sha256"],
        "units_sha256": experiment["data"]["units_sha256"],
        "data_order": data_order,
        "determinism": determinism,
        "parameters": model.parameter_counts(),
        "shared_initialization_sha256": shared_initialization_sha,
        "full_initialization_sha256": full_initialization_sha,
        "initial_validation": initial_validation,
        "final_validation": final_validation,
        "validation_loss_ratio": final_validation["next_token_loss"]
        / initial_validation["next_token_loss"],
        "validation_loss_improvement": initial_validation["next_token_loss"]
        - final_validation["next_token_loss"],
        "training": {
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "steps": steps,
            "tokens": tokens,
            "wall_seconds": training_seconds,
            "tokens_per_second": tokens / training_seconds,
            "peak_host_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
            "raw_metrics_path": str(raw_metrics),
            "raw_metrics_sha256": sha256_file(raw_metrics),
            "sampled_metrics_path": str(sampled_metrics),
            "sampled_metrics_sha256": sha256_file(sampled_metrics),
            "minimum_auxiliary_gradient_norms": {
                name: value
                for name, value in minimum_aux_gradients.items()
                if value != float("inf")
            },
            "maximum_auxiliary_gradient_norms": {
                name: value
                for name, value in maximum_aux_gradients.items()
                if name in final_validation.get("verifier_head", {})
                or value > 0
            },
            "positive_auxiliary_gradient_steps": {
                name: value
                for name, value in positive_aux_gradient_steps.items()
                if value > 0
            },
            "nan_or_nonfinite_observed": False,
        },
        "checkpoints": checkpoint_records,
        "resume_probe": resume_probe,
        "final_checkpoint": final_checkpoint,
        "final_state_sha256": state_hash(model, optimizer),
        "primary_checkpoint_policy": "final_step_only",
    }
    summary_path = arm_run / "training_summary.json"
    receipt_path = arm_run / "training_receipt.json"
    summary["receipt_path"] = str(receipt_path)
    write_json_atomic(summary_path, summary)
    receipt = build_receipt(
        receipt_type="genesis_v0_floor_pilot_training_arm",
        repo_root=ROOT,
        command=command_string(),
        seed=seed,
        configs=[
            {
                "path": str(config_path),
                "sha256": config_sha,
                "lock_path": str(config_path.with_suffix(".sha256")),
                "lock_sha256": sha256_file(config_path.with_suffix(".sha256")),
            }
        ],
        inputs=[data_order],
        outputs=file_records(
            [summary_path, sampled_metrics, raw_metrics, *(Path(item["path"]) for item in checkpoint_records)],
            base=ROOT,
        ),
        metrics={
            "validation_loss_ratio": summary["validation_loss_ratio"],
            "tokens_per_second": summary["training"]["tokens_per_second"],
            "resume_exact": bool(resume_probe and resume_probe["passed"]),
        },
        caveats=["Capability-floor pilot only; no scientific objective claim."],
    )
    write_json_atomic(receipt_path, receipt)
    summary["receipt_id"] = receipt["receipt_id"]
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=Path("configs/genesis_v0_floor_pilot_baseline.json"),
    )
    parser.add_argument(
        "--ts-config",
        type=Path,
        default=Path("configs/genesis_v0_floor_pilot_ts_objective.json"),
    )
    parser.add_argument(
        "--run-root", type=Path, default=Path("runs/genesis-v0-floor-pilot")
    )
    arguments = parser.parse_args()
    baseline = load_frozen_config(arguments.baseline_config)
    objective = load_frozen_config(arguments.ts_config)
    validate_paired_configs(baseline, objective)
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    if status:
        raise RuntimeError("Pilot training requires a clean committed repository")
    dataset = FrozenUnitDataset(
        manifest_path=baseline["data"]["manifest_path"],
        expected_manifest_sha256=baseline["data"]["manifest_sha256"],
        expected_units_sha256=baseline["data"]["units_sha256"],
        expected_tokenizer_sha256=baseline["tokenizer"]["sha256"],
        domain_cycle=baseline["data"]["domain_cycle"],
    )
    records = load_corpus_records(baseline["data"]["artifact_root"])
    backend = Tokenizer.from_file(str(baseline["tokenizer"]["path"]))
    checkpoint_root = Path(baseline["training"]["checkpoint_root"])
    arguments.run_root.mkdir(parents=True, exist_ok=True)
    data_order = data_order_receipt(
        dataset,
        seed=int(baseline["training"]["seed"]),
        steps=int(baseline["training"]["optimizer_steps"]),
    )
    write_json_atomic(arguments.run_root / "data_order.json", data_order)
    arms = [
        run_arm(
            experiment=experiment,
            config_path=config_path,
            dataset=dataset,
            records=records,
            backend=backend,
            run_root=arguments.run_root,
            checkpoint_root=checkpoint_root,
        )
        for experiment, config_path in (
            (baseline, arguments.baseline_config),
            (objective, arguments.ts_config),
        )
    ]
    if arms[0]["shared_initialization_sha256"] != arms[1]["shared_initialization_sha256"]:
        raise RuntimeError("Paired pilot transformer initialization differs")
    if arms[0]["data_order"] != arms[1]["data_order"]:
        raise RuntimeError("Paired pilot data order differs")
    pair = {
        "schema_version": "tslm.floor_pilot_training_pair.v1",
        "pilot_id": baseline["pilot_id"],
        "shared_initialization_sha256": arms[0]["shared_initialization_sha256"],
        "data_order": data_order,
        "arms": [
            {
                "arm": arm["arm"],
                "config_sha256": arm["config_sha256"],
                "summary_path": str(arguments.run_root / arm["arm"] / "training_summary.json"),
                "summary_sha256": sha256_file(
                    arguments.run_root / arm["arm"] / "training_summary.json"
                ),
                "final_checkpoint": arm["final_checkpoint"],
                "validation_loss_ratio": arm["validation_loss_ratio"],
                "tokens_per_second": arm["training"]["tokens_per_second"],
            }
            for arm in arms
        ],
        "paired_controls_passed": True,
        "claim_boundary": "Floor pilot proves capability and plumbing only.",
    }
    write_json_atomic(arguments.run_root / "training_pair.json", pair)
    print(
        json.dumps(
            {
                "pilot_id": pair["pilot_id"],
                "paired_controls_passed": True,
                "arms": [
                    {
                        "arm": arm["arm"],
                        "validation_loss_ratio": arm["validation_loss_ratio"],
                        "tokens_per_second": arm["training"]["tokens_per_second"],
                    }
                    for arm in arms
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
