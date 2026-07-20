#!/usr/bin/env python3
"""Benchmark complete formal-shape steps and write the mandatory >2-hour estimate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

from tokenizers import Tokenizer

try:
    from scripts.benchmark_floor_pilot import benchmark_arm
except ModuleNotFoundError:
    from benchmark_floor_pilot import benchmark_arm

from tslm.config import ModelConfig, load_frozen_config, read_json, sha256_file
from tslm.corpus_units import load_units
from tslm.experiment import FrozenUnitDataset
from tslm.formal import frozen_validation_metrics
from tslm.genesis_eval import load_corpus_records, validation_metrics
from tslm.model import GenesisDecoder
from tslm.receipts import build_receipt, command_string, file_records, write_json_atomic
from tslm.training import configure_determinism


ROOT = Path(__file__).resolve().parents[1]
FORMAL_STEPS = 49152
TRAJECTORY_CHECKPOINTS = 6
RECOVERY_INTERVAL = 1024


def validation_timings(
    *,
    experiment: Mapping[str, Any],
    records: list[dict[str, Any]],
    backend: Tokenizer,
    arrays: Mapping[str, Any],
) -> dict[str, float]:
    configure_determinism(
        seed=int(experiment["training"]["seed"]),
        threads=int(experiment["backend"]["torch_threads"]),
        interop_threads=int(experiment["backend"]["torch_interop_threads"]),
    )
    model = GenesisDecoder(ModelConfig.from_mapping(experiment["model"]))
    started = time.perf_counter()
    validation_metrics(model=model, backend=backend, records=records, steps=40)
    monitor_seconds = time.perf_counter() - started
    started = time.perf_counter()
    frozen_validation_metrics(model=model, arrays=arrays)
    all_unit_seconds = time.perf_counter() - started
    return {
        "forty_unit_monitor_seconds": monitor_seconds,
        "all_692_unit_formal_seconds": all_unit_seconds,
    }


def report(result: Mapping[str, Any]) -> str:
    lines = [
        "# Genesis v0 formal-run throughput estimate",
        "",
        "Measured after the floor gate passed and before freezing or executing formal run configs. The benchmark uses the exact corpus-v1 serialized units, model shape, batch, backend, objectives, backward pass, gradient clipping, and AdamW update.",
        "",
        "| Arm | Full-step tok/s | Mean step (s) | Raw 49,152-step training (h) | Training + monitoring/checkpoints (h) | Six-checkpoint evaluation (h) | Conservative per-run budget (h) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in result["arms"]:
        estimate = arm["formal_estimate"]
        lines.append(
            f"| {arm['arm']} | {arm['tokens_per_second']:.1f} | {arm['latency_seconds']['mean']:.6f} | {estimate['raw_training_seconds'] / 3600:.2f} | {estimate['training_with_monitoring_and_checkpoint_seconds'] / 3600:.2f} | {estimate['trajectory_evaluation_seconds'] / 3600:.2f} | {estimate['conservative_total_seconds'] / 3600:.2f} |"
        )
    lines.extend(
        [
            "",
            f"All six formal runs are estimated at **{result['aggregate']['six_run_conservative_hours']:.2f} CPU hours**. Each run exceeds two hours; this document is the required written review and estimate before execution.",
            "",
            f"Estimated external checkpoint storage is {result['aggregate']['checkpoint_storage_bytes'] / 1e9:.2f} GB for six trajectory checkpoints plus one rolling recovery checkpoint per run. Checkpoints stay outside Git; only manifests and hashes are committed.",
            "",
            "The 10% contingency is applied after measured training, periodic frozen validation, checkpoint saves, and six trajectory evaluations. The estimate is operational evidence only and makes no capability or reasoning claim.",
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
    parser.add_argument(
        "--eval-manifest",
        type=Path,
        default=Path("data/manifests/genesis_v0_formal_eval_v1.json"),
    )
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measured-steps", type=int, default=100)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/formal_preflight/backend_benchmark.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/GENESIS_V0_FORMAL_RUNTIME_ESTIMATE.md"),
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=Path("artifacts/formal_preflight/backend_benchmark_receipt.json"),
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
    eval_manifest = read_json(arguments.eval_manifest)
    if eval_manifest["corpus_manifest_sha256"] != baseline["data"]["manifest_sha256"]:
        raise RuntimeError("Formal benchmark evaluation/corpus hash differs")
    backend = Tokenizer.from_file(str(baseline["tokenizer"]["path"]))
    records = load_corpus_records(baseline["data"]["artifact_root"])
    arrays = load_units("artifacts/floor_pilot_v2/validation_aux_units.npz")
    pilot_evaluations = {
        arm: read_json(
            f"runs/genesis-v0-floor-pilot/{arm}/evaluation_summary.json"
        )["generation"]
        for arm in (configs[0][1]["arm"], configs[1][1]["arm"])
    }
    arms: list[dict[str, Any]] = []
    for path, config in configs:
        measured = benchmark_arm(
            experiment=config,
            config_path=path,
            dataset=dataset,
            warmup_steps=arguments.warmup_steps,
            measured_steps=arguments.measured_steps,
        )
        validation = validation_timings(
            experiment=config, records=records, backend=backend, arrays=arrays
        )
        raw_training = measured["latency_seconds"]["mean"] * FORMAL_STEPS
        monitor_count = math.ceil(FORMAL_STEPS / 1024) + 1
        checkpoint_save_count = math.ceil(FORMAL_STEPS / RECOVERY_INTERVAL) + 1
        monitoring = validation["forty_unit_monitor_seconds"] * monitor_count
        checkpointing = measured["checkpoint"]["save_seconds"] * checkpoint_save_count
        training_total = raw_training + monitoring + checkpointing
        pilot_generation = pilot_evaluations[config["arm"]]
        sampled_per_case = pilot_generation["sampled_tokens"] / pilot_generation["cases"]
        generation_per_checkpoint = (
            eval_manifest["case_count"]
            * sampled_per_case
            / pilot_generation["inference_sampled_tokens_per_second"]
        )
        trajectory_evaluation = TRAJECTORY_CHECKPOINTS * (
            generation_per_checkpoint + validation["all_692_unit_formal_seconds"]
        )
        conservative = 1.10 * (training_total + trajectory_evaluation)
        measured["validation_benchmark"] = validation
        measured["formal_estimate"] = {
            "optimizer_steps": FORMAL_STEPS,
            "tokens": FORMAL_STEPS * dataset.tokens_per_step,
            "raw_training_seconds": raw_training,
            "monitor_count": monitor_count,
            "monitoring_seconds": monitoring,
            "checkpoint_save_count": checkpoint_save_count,
            "checkpoint_seconds": checkpointing,
            "training_with_monitoring_and_checkpoint_seconds": training_total,
            "evaluation_case_count_per_checkpoint": eval_manifest["case_count"],
            "trajectory_checkpoint_count": TRAJECTORY_CHECKPOINTS,
            "generation_seconds_per_checkpoint": generation_per_checkpoint,
            "all_unit_validation_seconds_per_checkpoint": validation[
                "all_692_unit_formal_seconds"
            ],
            "trajectory_evaluation_seconds": trajectory_evaluation,
            "contingency_fraction": 0.10,
            "conservative_total_seconds": conservative,
            "exceeds_two_hours": conservative > 7200,
        }
        arms.append(measured)
    checkpoint_bytes = max(arm["checkpoint"]["bytes"] for arm in arms)
    result = {
        "schema_version": "tslm.genesis_v0_formal_backend_benchmark.v1",
        "purpose": "mandatory_pretraining_full_step_runtime_and_storage_estimate",
        "formal_optimizer_steps": FORMAL_STEPS,
        "tokens_per_run": FORMAL_STEPS * dataset.tokens_per_step,
        "corpus_manifest_sha256": baseline["data"]["manifest_sha256"],
        "units_sha256": baseline["data"]["units_sha256"],
        "tokenizer_sha256": baseline["tokenizer"]["sha256"],
        "formal_eval_manifest_sha256": sha256_file(arguments.eval_manifest),
        "arms": arms,
        "aggregate": {
            "six_run_conservative_seconds": 3
            * sum(arm["formal_estimate"]["conservative_total_seconds"] for arm in arms),
            "six_run_conservative_hours": 3
            * sum(arm["formal_estimate"]["conservative_total_seconds"] for arm in arms)
            / 3600,
            "checkpoint_bytes_measured": checkpoint_bytes,
            "checkpoints_retained_per_run": 7,
            "checkpoint_storage_bytes": checkpoint_bytes * 7 * 6,
        },
        "authorization_note": "All runs exceed two hours; benchmark and estimate completed before any formal training step.",
        "claim_boundary": "Performance planning only; no model capability claim.",
    }
    write_json_atomic(arguments.output, result)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(report(result), encoding="utf-8")
    receipt = build_receipt(
        receipt_type="genesis_v0_formal_pretraining_benchmark",
        repo_root=ROOT,
        command=command_string(),
        seed=101,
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
                "corpus_manifest_sha256": result["corpus_manifest_sha256"],
                "units_sha256": result["units_sha256"],
                "formal_eval_manifest_sha256": result[
                    "formal_eval_manifest_sha256"
                ],
            }
        ],
        outputs=file_records([arguments.output, arguments.report], base=ROOT),
        metrics=result["aggregate"],
        caveats=["Runtime estimate only; no formal optimizer step was run."],
    )
    write_json_atomic(arguments.receipt, receipt)
    print(json.dumps(result["aggregate"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
