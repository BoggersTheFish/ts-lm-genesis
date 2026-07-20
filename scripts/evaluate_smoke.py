#!/usr/bin/env python3
"""Evaluate smoke checkpoints through the pinned EXODUS adapter, without a claim."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
from typing import Any

from tslm.config import ModelConfig, config_identity, load_frozen_config, sha256_file
from tslm.evaluation import ExodusAdapter, evaluate_model_on_exodus, evaluation_metrics
from tslm.model import GenesisDecoder
from tslm.receipts import build_receipt, file_records, write_json_atomic
from tslm.tokenizer import GenesisTokenizer
from tslm.training import configure_determinism, load_checkpoint, optimizer_from_mapping


def load_model(experiment: dict[str, Any], config_path: Path, checkpoint: Path) -> GenesisDecoder:
    configure_determinism(
        seed=int(experiment["training"]["seed"]),
        threads=int(experiment["backend"]["torch_threads"]),
        interop_threads=int(experiment["backend"]["torch_interop_threads"]),
    )
    model = GenesisDecoder(ModelConfig.from_mapping(experiment["model"]))
    optimizer = optimizer_from_mapping(model, experiment["training"]["optimizer"])
    loaded = load_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        expected_config_sha256=sha256_file(config_path),
        restore_rng=False,
    )
    if loaded["step"] != int(experiment["training"]["steps"]):
        raise RuntimeError("Smoke evaluator did not load the final step")
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/smoke_baseline.json"))
    parser.add_argument("--ts-config", type=Path, default=Path("configs/smoke_ts_objective.json"))
    parser.add_argument("--exodus-root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/smoke"))
    parser.add_argument("--training-results", type=Path, default=Path("artifacts/smoke/training_results.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/smoke/evaluation_results.json"))
    parser.add_argument("--receipt", type=Path, default=Path("artifacts/smoke/evaluation_receipt.json"))
    arguments = parser.parse_args()
    training_results = json.loads(arguments.training_results.read_text(encoding="utf-8"))
    if not training_results["validation"]["passed"]:
        raise RuntimeError("Training smoke did not pass")
    baseline = load_frozen_config(arguments.baseline_config)
    objective = load_frozen_config(arguments.ts_config)
    tokenizer = GenesisTokenizer(
        baseline["tokenizer"]["path"], baseline["tokenizer"]["sha256"]
    )
    adapter = ExodusAdapter(arguments.exodus_root)
    all_records = []
    arm_results = []
    for experiment, config_path in (
        (baseline, arguments.baseline_config.resolve()),
        (objective, arguments.ts_config.resolve()),
    ):
        checkpoint = arguments.checkpoint_dir / f"{experiment['arm']}_final.pt"
        model = load_model(experiment, config_path, checkpoint)
        records = evaluate_model_on_exodus(
            model=model,
            tokenizer=tokenizer,
            adapter=adapter,
            model_arm=experiment["arm"],
            tasks_per_family=int(experiment["evaluation"]["tasks_per_family"]),
            task_offset=int(experiment["evaluation"]["task_offset"]),
            maximum_new_tokens=int(experiment["evaluation"]["maximum_new_tokens"]),
        )
        all_records.extend(records)
        arm_results.append(
            {
                "arm": experiment["arm"],
                "checkpoint": str(checkpoint),
                "metrics": evaluation_metrics(records),
                "records": [record.to_dict() for record in records],
            }
        )
    baseline_cases = [
        (row["semantic_task_id"], row["orbit_slot"], row["intervention"])
        for row in arm_results[0]["records"]
    ]
    objective_cases = [
        (row["semantic_task_id"], row["orbit_slot"], row["intervention"])
        for row in arm_results[1]["records"]
    ]
    if baseline_cases != objective_cases:
        raise RuntimeError("Smoke arms were evaluated on different EXODUS cases")
    results = {
        "schema_version": "tslm.smoke_evaluation_results.v1",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "adapter_and_metric_plumbing_only",
        "exodus": adapter.snapshot,
        "oracle_self_check": "passed_on_one_task_per_family_all_four_orbit_slots",
        "arms": arm_results,
        "validation": {
            "same_cases": True,
            "expected_records_per_arm": 24,
            "observed_records_per_arm": [len(arm["records"]) for arm in arm_results],
            "accuracy_gate_applied": False,
            "passed": all(len(arm["records"]) == 24 for arm in arm_results),
        },
        "claim_boundary": (
            "No accuracy, orbit, repair, calibration, or language claim may be made from this smoke."
        ),
    }
    if not results["validation"]["passed"]:
        raise RuntimeError("Smoke evaluation record-count check failed")
    write_json_atomic(arguments.output, results)
    root = Path(__file__).resolve().parents[1]
    configs = []
    for path in (arguments.baseline_config, arguments.ts_config):
        identity = config_identity(path)
        configs.append(
            {
                "path": str(path),
                "sha256": identity["sha256"],
                "lock_path": str(Path(identity["lock_path"]).relative_to(root)),
                "lock_sha256": identity["lock_sha256"],
            }
        )
    receipt = build_receipt(
        receipt_type="exodus_evaluation_smoke",
        repo_root=root,
        command=shlex.join(sys.argv),
        seed=int(baseline["training"]["seed"]),
        configs=configs,
        inputs=[adapter.snapshot, *file_records([arguments.training_results], base=root)],
        outputs=file_records([arguments.output], base=root),
        metrics={
            arm["arm"]: arm["metrics"] for arm in arm_results
        },
        caveats=["No scientific or capability claim is permitted from the smoke."],
    )
    write_json_atomic(arguments.receipt, receipt)
    print(json.dumps(results["validation"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
