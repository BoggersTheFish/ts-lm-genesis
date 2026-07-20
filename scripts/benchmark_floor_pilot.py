#!/usr/bin/env python3
"""Benchmark exact pilot full steps and write the pre-run wall-clock estimate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import statistics
import tempfile
import time
from typing import Any, Mapping

from tslm.config import ModelConfig, load_frozen_config, sha256_file
from tslm.experiment import FrozenUnitDataset, learning_rate_for_step, set_learning_rate
from tslm.model import GenesisDecoder
from tslm.objectives import objective_config
from tslm.receipts import build_receipt, command_string, file_records, write_json_atomic
from tslm.training import (
    configure_determinism,
    load_checkpoint,
    optimizer_from_mapping,
    save_checkpoint,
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


def benchmark_arm(
    *,
    experiment: Mapping[str, Any],
    config_path: Path,
    dataset: FrozenUnitDataset,
    warmup_steps: int,
    measured_steps: int,
) -> dict[str, Any]:
    training = experiment["training"]
    seed = int(training["seed"])
    configure_determinism(
        seed=seed,
        threads=int(experiment["backend"]["torch_threads"]),
        interop_threads=int(experiment["backend"]["torch_interop_threads"]),
    )
    model = GenesisDecoder(ModelConfig.from_mapping(experiment["model"]))
    optimizer = optimizer_from_mapping(model, optimizer_mapping(training))
    objectives = objective_config(experiment["objectives"])
    latencies: list[float] = []
    for step in range(warmup_steps + measured_steps):
        learning_rate = learning_rate_for_step(
            step=step,
            total_steps=int(training["optimizer_steps"]),
            warmup_steps=int(training["optimizer"]["warmup_steps"]),
            peak=float(training["optimizer"]["learning_rate_peak"]),
            minimum=float(training["optimizer"]["learning_rate_minimum"]),
        )
        set_learning_rate(optimizer, learning_rate)
        started = time.perf_counter()
        inputs, batch, _ = dataset.batch(step=step, seed=seed)
        training_step(
            model=model,
            optimizer=optimizer,
            input_ids=inputs,
            objective_batch=batch,
            objective_config=objectives,
            gradient_clip_norm=float(training["optimizer"]["gradient_clip_norm"]),
        )
        elapsed = time.perf_counter() - started
        if step >= warmup_steps:
            latencies.append(elapsed)
    total_seconds = sum(latencies)
    with tempfile.TemporaryDirectory(prefix="tslm-pilot-benchmark-") as directory:
        checkpoint = Path(directory) / "benchmark.pt"
        started = time.perf_counter()
        checkpoint_record = save_checkpoint(
            checkpoint,
            model=model,
            optimizer=optimizer,
            step=warmup_steps + measured_steps,
            seed=seed,
            config_sha256=sha256_file(config_path),
            sampler_state={"next_step": warmup_steps + measured_steps},
            extra={"benchmark_only": True},
        )
        save_seconds = time.perf_counter() - started
        reload_model = GenesisDecoder(ModelConfig.from_mapping(experiment["model"]))
        reload_optimizer = optimizer_from_mapping(
            reload_model, optimizer_mapping(training)
        )
        started = time.perf_counter()
        load_checkpoint(
            checkpoint,
            model=reload_model,
            optimizer=reload_optimizer,
            expected_config_sha256=sha256_file(config_path),
            restore_rng=False,
        )
        load_seconds = time.perf_counter() - started
    tokens = measured_steps * dataset.tokens_per_step
    return {
        "arm": experiment["arm"],
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "measured_tokens": tokens,
        "full_step_includes": [
            "final_corpus_unit_selection",
            "host_tensor_conversion",
            "forward",
            "all_registered_losses",
            "backward",
            "gradient_clip",
            "AdamW_update"
        ],
        "latency_seconds": {
            "mean": statistics.mean(latencies),
            "median": statistics.median(latencies),
            "minimum": min(latencies),
            "maximum": max(latencies),
            "population_std": statistics.pstdev(latencies),
        },
        "tokens_per_second": tokens / total_seconds,
        "checkpoint": {
            "bytes": checkpoint_record["bytes"],
            "save_seconds": save_seconds,
            "load_seconds": load_seconds,
        },
        "peak_host_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        * 1024,
    }


def estimate(arms: list[Mapping[str, Any]], optimizer_steps: int) -> dict[str, Any]:
    estimates = []
    for arm in arms:
        raw = float(arm["latency_seconds"]["mean"]) * optimizer_steps
        checkpoint_overhead = float(arm["checkpoint"]["save_seconds"]) * 5
        estimates.append(
            {
                "arm": arm["arm"],
                "raw_training_seconds": raw,
                "five_checkpoint_save_seconds": checkpoint_overhead,
                "training_plus_checkpoint_seconds": raw + checkpoint_overhead,
            }
        )
    training_total = sum(item["training_plus_checkpoint_seconds"] for item in estimates)
    validation_generation_allowance = 15 * 60
    total = training_total + validation_generation_allowance
    return {
        "arms": estimates,
        "paired_training_plus_checkpoint_seconds": training_total,
        "validation_and_generation_allowance_seconds": validation_generation_allowance,
        "paired_pilot_wall_clock_estimate_seconds": total,
        "paired_pilot_wall_clock_estimate_minutes": total / 60,
        "under_two_hours": total < 2 * 60 * 60,
        "under_requested_thirty_minutes": total < 30 * 60,
        "estimate_basis": "mean measured complete-step latency plus five measured checkpoint saves per arm and a conservative 15-minute paired validation/generation allowance",
    }


def report_markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# Genesis v0 floor-pilot throughput estimate",
        "",
        "Measured before pilot training on the exact final corpus units and frozen executable configs.",
        "",
        "| Arm | Full-step tok/s | Mean step (s) | Median step (s) | Checkpoint save (s) | Estimated training + checkpoints (min) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    estimate_by_arm = {item["arm"]: item for item in result["estimate"]["arms"]}
    for arm in result["arms"]:
        estimate_arm = estimate_by_arm[arm["arm"]]
        lines.append(
            f"| {arm['arm']} | {arm['tokens_per_second']:.1f} | {arm['latency_seconds']['mean']:.6f} | {arm['latency_seconds']['median']:.6f} | {arm['checkpoint']['save_seconds']:.3f} | {estimate_arm['training_plus_checkpoint_seconds'] / 60:.2f} |"
        )
    lines.extend(
        [
            "",
            f"Paired pilot estimate including a conservative 15-minute validation/generation allowance: **{result['estimate']['paired_pilot_wall_clock_estimate_minutes']:.2f} minutes**.",
            "",
            f"Under two hours: `{str(result['estimate']['under_two_hours']).lower()}`. Under the requested 30-minute pilot target: `{str(result['estimate']['under_requested_thirty_minutes']).lower()}`.",
            "",
            "The benchmark includes final-corpus selection, host conversion, forward pass, every registered objective, backward pass, gradient clipping, and AdamW update. It is not an isolated matrix multiplication result and conveys no capability evidence.",
            "",
        ]
    )
    return "\n".join(lines)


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
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measured-steps", type=int, default=40)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/genesis_v0_floor_pilot_benchmark.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/GENESIS_V0_FLOOR_PILOT_ESTIMATE.md"),
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=Path("artifacts/genesis_v0_floor_pilot_benchmark_receipt.json"),
    )
    arguments = parser.parse_args()
    configs = [
        (arguments.baseline_config, load_frozen_config(arguments.baseline_config)),
        (arguments.ts_config, load_frozen_config(arguments.ts_config)),
    ]
    baseline = configs[0][1]
    dataset = FrozenUnitDataset(
        manifest_path=baseline["data"]["manifest_path"],
        expected_manifest_sha256=baseline["data"]["manifest_sha256"],
        expected_units_sha256=baseline["data"]["units_sha256"],
        expected_tokenizer_sha256=baseline["tokenizer"]["sha256"],
        domain_cycle=baseline["data"]["domain_cycle"],
    )
    arms = [
        benchmark_arm(
            experiment=config,
            config_path=path,
            dataset=dataset,
            warmup_steps=arguments.warmup_steps,
            measured_steps=arguments.measured_steps,
        )
        for path, config in configs
    ]
    result = {
        "schema_version": "tslm.floor_pilot_benchmark.v1",
        "purpose": "pretraining_full_step_runtime_estimate_no_capability_claim",
        "corpus_manifest_sha256": baseline["data"]["manifest_sha256"],
        "units_sha256": baseline["data"]["units_sha256"],
        "tokenizer_sha256": baseline["tokenizer"]["sha256"],
        "arms": arms,
        "estimate": estimate(arms, int(baseline["training"]["optimizer_steps"])),
    }
    if not result["estimate"]["under_two_hours"]:
        raise RuntimeError("Measured pilot estimate exceeds two hours")
    write_json_atomic(arguments.output, result)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(report_markdown(result), encoding="utf-8")
    receipt = build_receipt(
        receipt_type="genesis_v0_floor_pilot_pretraining_benchmark",
        repo_root=ROOT,
        command=command_string(),
        seed=int(baseline["training"]["seed"]),
        configs=[
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "lock_sha256": sha256_file(path.with_suffix(".sha256")),
            }
            for path, _ in configs
        ],
        inputs=[
            {
                "corpus_manifest_sha256": baseline["data"]["manifest_sha256"],
                "units_sha256": baseline["data"]["units_sha256"],
            }
        ],
        outputs=file_records([arguments.output, arguments.report], base=ROOT),
        metrics=result["estimate"],
        caveats=["Runtime benchmark only; no pilot data is interpreted as capability."],
    )
    write_json_atomic(arguments.receipt, receipt)
    print(
        json.dumps(
            {
                "estimate_minutes": result["estimate"]["paired_pilot_wall_clock_estimate_minutes"],
                "under_two_hours": result["estimate"]["under_two_hours"],
                "under_thirty_minutes": result["estimate"]["under_requested_thirty_minutes"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
