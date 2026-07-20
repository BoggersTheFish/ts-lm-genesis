#!/usr/bin/env python3
"""Apply the single frozen auxiliary-sampling correction to the failed pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

try:
    from scripts.evaluate_floor_pilot import apply_gate
except ModuleNotFoundError:
    from evaluate_floor_pilot import apply_gate
from tslm.config import ModelConfig, load_frozen_config, sha256_file
from tslm.corpus_units import load_units
from tslm.genesis_eval import auxiliary_metrics_all_units
from tslm.model import GenesisDecoder
from tslm.receipts import build_receipt, command_string, file_records, write_json_atomic
from tslm.training import configure_determinism, load_checkpoint, optimizer_from_mapping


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


def report_markdown(
    *, config: Mapping[str, Any], metrics: Mapping[str, Any], gate: Mapping[str, Any]
) -> str:
    verifier = metrics["verifier_head"]
    tension = metrics["tension_head"]
    lines = [
        "# Genesis v0 corrective floor-pilot report",
        "",
        f"Corrective gate result: **{'PASS' if gate['passed'] else 'FAIL'}**.",
        "",
        "The original v1 gate remains FAIL. This is the single allowed corrective pilot, restricted to auxiliary validation sampling. It reuses the exact v1 final checkpoints and performs no optimization.",
        "",
        "## Frozen correction",
        "",
        f"- Corrective config: `{config['config_name']}`.",
        f"- Validation units: {metrics['units']} (every frozen validation unit).",
        f"- Verifier targets: `{json.dumps(verifier['target_counts'], sort_keys=True)}`.",
        f"- Tension targets: `{json.dumps(tension['target_counts'], sort_keys=True)}`.",
        "- All v1 thresholds, training evidence, generation cases, parsers, and final-checkpoint policy are unchanged.",
        "",
        "## Auxiliary result",
        "",
        f"Verifier accuracy is {verifier['accuracy']:.6f}; prediction counts are `{json.dumps(verifier['prediction_counts'], sort_keys=True)}`; class recalls are `{json.dumps(verifier['recall_by_class'], sort_keys=True)}`; correct-class probability standard deviation is {verifier['correct_class_probability_std']:.9f}.",
        "",
        f"Tension Brier score is {tension['brier_score']:.6f}, ECE is {tension['ece_10_equal_width']:.6f}, binary accuracy is {tension['binary_accuracy_at_0_5']:.6f}, and probability standard deviation is {tension['probability_std']:.9f}.",
        "",
        "## Reapplied gate",
        "",
    ]
    for item in gate["checks"]:
        lines.append(
            f"- {'PASS' if item['passed'] else 'FAIL'} — `{item['name']}`: observed `{item['observed']}`, required `{item['required']}`."
        )
    lines.extend(
        [
            "",
            (
                "The capability floor is cleared and formal-run freezing is authorized. This does not predict or constitute the primary Genesis result."
                if gate["passed"]
                else "The capability floor remains failed; formal training is blocked and no further corrective pilot is allowed."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/genesis_v0_floor_pilot_corrective_v2.json"),
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/genesis-v0-floor-pilot-v2-auxiliary-audit"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/GENESIS_V0_FLOOR_PILOT_CORRECTIVE_V2_REPORT.md"),
    )
    parser.add_argument(
        "--artifact-manifest",
        type=Path,
        default=Path("artifacts/genesis_v0_floor_pilot_corrective_v2_manifest.json"),
    )
    arguments = parser.parse_args()
    config = load_frozen_config(arguments.config)
    parent = config["parent_failed_pilot"]
    for name in (
        "gate",
        "pilot_manifest",
        "diagnosis",
        "training_pair",
        "evaluation_pair",
    ):
        record = parent[name]
        if sha256_file(record["path"]) != record["sha256"]:
            raise RuntimeError(f"Corrective parent evidence hash differs: {name}")
    original_gate = json.loads(Path(parent["gate"]["path"]).read_text(encoding="utf-8"))
    if original_gate["passed"] is not False:
        raise RuntimeError("Corrective pilot requires the preserved v1 failure")
    auxiliary_manifest_path = Path(config["auxiliary_audit"]["manifest_path"])
    if sha256_file(auxiliary_manifest_path) != config["auxiliary_audit"]["manifest_sha256"]:
        raise RuntimeError("Corrective auxiliary manifest hash differs")
    auxiliary_manifest = json.loads(auxiliary_manifest_path.read_text(encoding="utf-8"))
    units_path = Path(auxiliary_manifest["units"]["path"])
    if sha256_file(units_path) != auxiliary_manifest["units"]["sha256"]:
        raise RuntimeError("Corrective validation unit hash differs")
    arrays = load_units(units_path)

    parent_ts_config_path = Path(config["parent_ts_config"]["path"])
    parent_ts = load_frozen_config(parent_ts_config_path)
    if sha256_file(parent_ts_config_path) != config["parent_ts_config"]["sha256"]:
        raise RuntimeError("Corrective parent TS config hash differs")
    if config["floor_gate"] != parent_ts["floor_gate"]:
        raise RuntimeError("Corrective pilot changed a frozen floor threshold")

    training_pair = json.loads(
        Path(parent["training_pair"]["path"]).read_text(encoding="utf-8")
    )
    evaluation_pair = json.loads(
        Path(parent["evaluation_pair"]["path"]).read_text(encoding="utf-8")
    )
    training: dict[str, Mapping[str, Any]] = {}
    evaluations: dict[str, Mapping[str, Any]] = {}
    for arm_record in training_pair["arms"]:
        arm = arm_record["arm"]
        summary_path = Path(arm_record["summary_path"])
        if sha256_file(summary_path) != arm_record["summary_sha256"]:
            raise RuntimeError(f"Corrective parent training summary differs: {arm}")
        training[arm] = json.loads(summary_path.read_text(encoding="utf-8"))
        evaluation_record = evaluation_pair["arms"][arm]
        evaluation_path = Path(evaluation_record["evaluation_summary_path"])
        if (
            sha256_file(evaluation_path)
            != evaluation_record["evaluation_summary_sha256"]
        ):
            raise RuntimeError(f"Corrective parent evaluation summary differs: {arm}")
        evaluations[arm] = json.loads(evaluation_path.read_text(encoding="utf-8"))
    ts_arm = parent_ts["arm"]
    ts_summary_path = Path(config["checkpoints"]["ts_summary_path"])
    if sha256_file(ts_summary_path) != config["checkpoints"]["ts_summary_sha256"]:
        raise RuntimeError("Corrective TS training summary hash differs")
    ts_summary = training[ts_arm]
    if ts_summary_path != Path(
        next(
            record["summary_path"]
            for record in training_pair["arms"]
            if record["arm"] == ts_arm
        )
    ):
        raise RuntimeError("Corrective TS summary path differs from frozen pair")
    checkpoint = Path(ts_summary["final_checkpoint"]["path"])
    if (
        sha256_file(checkpoint) != config["checkpoints"]["ts_final_checkpoint_sha256"]
        or checkpoint != Path(config["checkpoints"]["ts_final_checkpoint_path"])
        or ts_summary["final_checkpoint"]["step"] != 4096
    ):
        raise RuntimeError("Corrective audit checkpoint differs from v1 final")
    configure_determinism(
        seed=int(parent_ts["training"]["seed"]),
        threads=int(parent_ts["backend"]["torch_threads"]),
        interop_threads=int(parent_ts["backend"]["torch_interop_threads"]),
    )
    model = GenesisDecoder(ModelConfig.from_mapping(parent_ts["model"]))
    optimizer = optimizer_from_mapping(model, optimizer_mapping(parent_ts["training"]))
    loaded = load_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        expected_config_sha256=sha256_file(parent_ts_config_path),
        restore_rng=False,
    )
    metrics = auxiliary_metrics_all_units(model=model, arrays=arrays)
    if metrics["units"] != auxiliary_manifest["units"]["count"]:
        raise RuntimeError("Corrective auxiliary metric unit count differs")

    evaluations[ts_arm] = dict(evaluations[ts_arm])
    evaluations[ts_arm]["validation"] = dict(evaluations[ts_arm]["validation"])
    evaluations[ts_arm]["validation"]["verifier_head"] = metrics["verifier_head"]
    evaluations[ts_arm]["validation"]["tension_head"] = metrics["tension_head"]
    gate = apply_gate(
        thresholds=config["floor_gate"],
        training=training,
        evaluations=evaluations,
        ts_arm=ts_arm,
    )
    gate["schema_version"] = "tslm.floor_pilot_corrective_gate.v2"
    gate["parent_v1_gate_passed"] = False
    gate["correction"] = "all_frozen_validation_units_for_auxiliary_metrics"
    gate["retraining"] = False
    arguments.run_root.mkdir(parents=True, exist_ok=True)
    metrics_path = arguments.run_root / "auxiliary_metrics.json"
    gate_path = arguments.run_root / "floor_gate.json"
    write_json_atomic(metrics_path, metrics)
    write_json_atomic(gate_path, gate)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(
        report_markdown(config=config, metrics=metrics, gate=gate), encoding="utf-8"
    )
    receipt = build_receipt(
        receipt_type="genesis_v0_floor_pilot_v2_corrective_auxiliary_audit",
        repo_root=ROOT,
        command=command_string(),
        seed=int(parent_ts["training"]["seed"]),
        configs=[
            {
                "path": str(arguments.config),
                "sha256": sha256_file(arguments.config),
                "lock_sha256": sha256_file(arguments.config.with_suffix(".sha256")),
            }
        ],
        inputs=[
            {
                "original_gate_sha256": parent["gate"]["sha256"],
                "ts_final_checkpoint_sha256": sha256_file(checkpoint),
                "auxiliary_units_sha256": sha256_file(units_path),
            }
        ],
        outputs=file_records([metrics_path, gate_path, arguments.report], base=ROOT),
        metrics={
            "gate_passed": gate["passed"],
            "failed_checks": gate["failed_checks"],
            "retraining": False,
        },
        caveats=[
            "Single sampling correction after preserved v1 failure; no optimization or threshold change.",
            "Capability floor only; no primary objective claim.",
        ],
    )
    receipt_path = arguments.run_root / "evaluation_receipt.json"
    write_json_atomic(receipt_path, receipt)
    manifest = {
        "schema_version": "tslm.floor_pilot_corrective_manifest.v2",
        "pilot_id": config["pilot_id"],
        "parent_pilot_gate_passed": False,
        "corrective_gate_passed": gate["passed"],
        "formal_training_authorized": gate["formal_training_authorized"],
        "retraining": False,
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": sha256_file(checkpoint),
            "state_sha256": loaded["state_sha256"],
            "step": loaded["step"],
        },
        "files": file_records(
            [metrics_path, gate_path, receipt_path, arguments.report], base=ROOT
        ),
        "claim_boundary": "Corrective capability-floor gate only.",
    }
    write_json_atomic(arguments.artifact_manifest, manifest)
    print(
        json.dumps(
            {
                "gate_passed": gate["passed"],
                "failed_checks": gate["failed_checks"],
                "formal_training_authorized": gate["formal_training_authorized"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
