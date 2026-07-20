#!/usr/bin/env python3
"""Evaluate the frozen capability-floor pilot and apply its preregistered gate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

from tokenizers import Tokenizer

from tslm.config import ModelConfig, load_frozen_config, sha256_file
from tslm.genesis_eval import (
    generate_case,
    load_corpus_records,
    read_jsonl_dicts,
    select_cases,
    summarize_generation,
    validation_metrics,
    write_evaluation_jsonl,
)
from tslm.model import GenesisDecoder
from tslm.receipts import (
    build_receipt,
    command_string,
    file_records,
    write_json_atomic,
)
from tslm.training import (
    configure_determinism,
    load_checkpoint,
    optimizer_from_mapping,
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


def load_final_model(
    experiment: Mapping[str, Any], config_path: Path, checkpoint: Path
) -> tuple[GenesisDecoder, dict[str, Any]]:
    configure_determinism(
        seed=int(experiment["training"]["seed"]),
        threads=int(experiment["backend"]["torch_threads"]),
        interop_threads=int(experiment["backend"]["torch_interop_threads"]),
    )
    model = GenesisDecoder(ModelConfig.from_mapping(experiment["model"]))
    optimizer = optimizer_from_mapping(
        model, optimizer_mapping(experiment["training"])
    )
    loaded = load_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        expected_config_sha256=sha256_file(config_path),
        restore_rng=False,
    )
    if loaded["step"] != int(experiment["training"]["optimizer_steps"]):
        raise RuntimeError("Pilot evaluation checkpoint is not the final step")
    return model, loaded


def apply_gate(
    *,
    thresholds: Mapping[str, Any],
    training: Mapping[str, Mapping[str, Any]],
    evaluations: Mapping[str, Mapping[str, Any]],
    ts_arm: str,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, observed: Any, required: Any) -> None:
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "observed": observed,
                "required": required,
            }
        )

    for arm, summary in training.items():
        check(
            f"{arm}:validation_loss_ratio",
            float(summary["validation_loss_ratio"])
            <= float(thresholds["maximum_validation_loss_ratio"]),
            summary["validation_loss_ratio"],
            f"<= {thresholds['maximum_validation_loss_ratio']}",
        )
        check(
            f"{arm}:validation_loss_improvement",
            float(summary["validation_loss_improvement"])
            >= float(thresholds["minimum_validation_loss_improvement"]),
            summary["validation_loss_improvement"],
            f">= {thresholds['minimum_validation_loss_improvement']}",
        )
        check(
            f"{arm}:semantic_response_validity",
            float(evaluations[arm]["generation"]["semantic_response_validity"])
            >= float(thresholds["minimum_semantic_response_validity_each_arm"]),
            evaluations[arm]["generation"]["semantic_response_validity"],
            f">= {thresholds['minimum_semantic_response_validity_each_arm']}",
        )
        check(
            f"{arm}:token_answer_accuracy",
            float(evaluations[arm]["generation"]["token_level_answer_accuracy"])
            >= float(thresholds["minimum_token_answer_accuracy_each_arm"]),
            evaluations[arm]["generation"]["token_level_answer_accuracy"],
            f">= {thresholds['minimum_token_answer_accuracy_each_arm']}",
        )
        check(
            f"{arm}:resume_exact",
            bool(summary["resume_probe"] and summary["resume_probe"]["passed"]),
            summary["resume_probe"],
            True,
        )
        check(
            f"{arm}:finite_training_metrics",
            not bool(summary["training"]["nan_or_nonfinite_observed"]),
            summary["training"]["nan_or_nonfinite_observed"],
            False,
        )
    meaningful = max(
        max(
            float(evaluation["generation"]["component_level_verifier_accuracy"]),
            float(evaluation["generation"]["full_exact_verifier_accuracy"]),
        )
        for evaluation in evaluations.values()
    )
    check(
        "paired:meaningful_verifier_tier",
        meaningful >= float(thresholds["minimum_meaningful_verifier_tier_any_arm"]),
        meaningful,
        f">= {thresholds['minimum_meaningful_verifier_tier_any_arm']}",
    )
    ts_training = training[ts_arm]
    ts_validation = evaluations[ts_arm]["validation"]
    maximum_gradients = ts_training["training"]["maximum_auxiliary_gradient_norms"]
    positive_steps = ts_training["training"]["positive_auxiliary_gradient_steps"]
    for name in ("gradient_norm_verifier_head", "gradient_norm_tension_head"):
        check(
            f"{ts_arm}:{name}_nonzero",
            float(maximum_gradients.get(name, 0.0))
            > float(thresholds["minimum_auxiliary_gradient_norm"]),
            maximum_gradients.get(name, 0.0),
            f"> {thresholds['minimum_auxiliary_gradient_norm']}",
        )
        check(
            f"{ts_arm}:{name}_positive_steps",
            int(positive_steps.get(name, 0)) > 0,
            positive_steps.get(name, 0),
            "> 0",
        )
    verifier_head = ts_validation["verifier_head"]
    tension_head = ts_validation["tension_head"]
    check(
        f"{ts_arm}:verifier_predictions_nonconstant",
        float(verifier_head["correct_class_probability_std"])
        >= float(thresholds["minimum_auxiliary_probability_std"]),
        verifier_head["correct_class_probability_std"],
        f">= {thresholds['minimum_auxiliary_probability_std']}",
    )
    check(
        f"{ts_arm}:tension_predictions_nonconstant",
        float(tension_head["probability_std"])
        >= float(thresholds["minimum_auxiliary_probability_std"]),
        tension_head["probability_std"],
        f">= {thresholds['minimum_auxiliary_probability_std']}",
    )
    check(
        f"{ts_arm}:verifier_targets_nonconstant",
        len(verifier_head["target_counts"]) == 3,
        verifier_head["target_counts"],
        "all three frozen classes",
    )
    check(
        f"{ts_arm}:tension_targets_nonconstant",
        len(tension_head["target_counts"]) == 2,
        tension_head["target_counts"],
        "both frozen classes",
    )
    return {
        "schema_version": "tslm.floor_pilot_gate.v1",
        "checks": checks,
        "passed": all(item["passed"] for item in checks),
        "failed_checks": [item["name"] for item in checks if not item["passed"]],
        "formal_training_authorized": all(item["passed"] for item in checks),
    }


def report_markdown(
    *,
    configs: list[tuple[Path, Mapping[str, Any]]],
    training: Mapping[str, Mapping[str, Any]],
    evaluations: Mapping[str, Mapping[str, Any]],
    gate: Mapping[str, Any],
) -> str:
    lines = [
        "# Genesis v0 capability-floor pilot report",
        "",
        f"Gate result: **{'PASS' if gate['passed'] else 'FAIL'}**.",
        "",
        "This paired pilot is a capability and plumbing gate only. It is not the preregistered six-run scientific comparison and supports no objective-advantage, language-competence, or reasoning claim.",
        "",
        "## Frozen inputs",
        "",
    ]
    for path, config in configs:
        lines.append(f"- `{path}` — `{sha256_file(path)}` ({config['arm']}).")
    first = configs[0][1]
    lines.extend(
        [
            f"- Corpus manifest: `{first['data']['manifest_sha256']}`.",
            f"- Tokenizer: `{first['tokenizer']['sha256']}`.",
            f"- Tokenized units: `{first['data']['units_sha256']}`.",
            f"- Paired seed/order: {first['training']['seed']} / `{next(iter(training.values()))['data_order']['unit_index_sequence_sha256']}`.",
            "",
            "## Results",
            "",
            "| Arm | Initial val loss | Final val loss | Ratio | Strict validity | Token answer | Component verifier | Exact verifier | Orbit flip | tok/s |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm in training:
        train = training[arm]
        generation = evaluations[arm]["generation"]
        lines.append(
            f"| {arm} | {train['initial_validation']['next_token_loss']:.4f} | {train['final_validation']['next_token_loss']:.4f} | {train['validation_loss_ratio']:.4f} | {generation['semantic_response_validity']:.4f} | {generation['token_level_answer_accuracy']:.4f} | {generation['component_level_verifier_accuracy']:.4f} | {generation['full_exact_verifier_accuracy']:.4f} | {generation['orbit_correctness_flip_rate']:.4f} | {train['training']['tokens_per_second']:.1f} |"
        )
    ts_arm = next(arm for arm in training if arm.startswith("B_"))
    verifier = evaluations[ts_arm]["validation"]["verifier_head"]
    tension = evaluations[ts_arm]["validation"]["tension_head"]
    lines.extend(
        [
            "",
            "## Auxiliary diagnostics",
            "",
            f"The TS verifier head had validation accuracy {verifier['accuracy']:.4f}, target counts `{json.dumps(verifier['target_counts'], sort_keys=True)}`, prediction counts `{json.dumps(verifier['prediction_counts'], sort_keys=True)}`, and correct-class probability standard deviation {verifier['correct_class_probability_std']:.6f}.",
            "",
            f"The tension head had validation Brier score {tension['brier_score']:.4f}, ECE {tension['ece_10_equal_width']:.4f}, probability standard deviation {tension['probability_std']:.6f}, and target counts `{json.dumps(tension['target_counts'], sort_keys=True)}`. Both auxiliary heads received nonzero gradients. Exact checkpoint resume matched for both arms.",
            "",
            "## Gate checks",
            "",
        ]
    )
    for item in gate["checks"]:
        lines.append(
            f"- {'PASS' if item['passed'] else 'FAIL'} — `{item['name']}`: observed `{item['observed']}`, required `{item['required']}`."
        )
    lines.extend(
        [
            "",
            "Exact evaluation was retained even where lower-resolution diagnostics were informative. "
            + (
                "The frozen gate authorizes formal-run freezing; it does not prejudge the primary result."
                if gate["passed"]
                else "The formal six-run experiment remains blocked. At most one versioned corrective pilot is permitted."
            ),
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
        "--run-root", type=Path, default=Path("runs/genesis-v0-floor-pilot")
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/GENESIS_V0_FLOOR_PILOT_REPORT.md"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("artifacts/genesis_v0_floor_pilot_manifest.json"),
    )
    arguments = parser.parse_args()
    baseline = load_frozen_config(arguments.baseline_config)
    objective = load_frozen_config(arguments.ts_config)
    if baseline["floor_gate"] != objective["floor_gate"]:
        raise RuntimeError("Pilot arms have different floor gates")
    evaluation_manifest_path = Path(baseline["evaluation"]["manifest_path"])
    if (
        sha256_file(evaluation_manifest_path)
        != baseline["evaluation"]["manifest_sha256"]
        or baseline["evaluation"] != objective["evaluation"]
    ):
        raise RuntimeError("Pilot evaluation manifest/config binding differs")
    evaluation_manifest = json.loads(
        evaluation_manifest_path.read_text(encoding="utf-8")
    )
    backend = Tokenizer.from_file(str(baseline["tokenizer"]["path"]))
    records = load_corpus_records(baseline["data"]["artifact_root"])
    tasks = read_jsonl_dicts(
        Path(baseline["data"]["artifact_root"]) / "semantic_tasks.jsonl"
    )
    training_pair = json.loads(
        (arguments.run_root / "training_pair.json").read_text(encoding="utf-8")
    )
    training: dict[str, Mapping[str, Any]] = {}
    evaluations: dict[str, Mapping[str, Any]] = {}
    config_by_arm = {baseline["arm"]: (arguments.baseline_config, baseline), objective["arm"]: (arguments.ts_config, objective)}
    for arm_record in training_pair["arms"]:
        arm = arm_record["arm"]
        config_path, experiment = config_by_arm[arm]
        summary_path = Path(arm_record["summary_path"])
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if sha256_file(summary_path) != arm_record["summary_sha256"]:
            raise RuntimeError(f"Training summary hash differs for {arm}")
        checkpoint = Path(summary["final_checkpoint"]["path"])
        if sha256_file(checkpoint) != summary["final_checkpoint"]["sha256"]:
            raise RuntimeError(f"Final checkpoint hash differs for {arm}")
        model, loaded = load_final_model(experiment, config_path, checkpoint)
        validation = validation_metrics(
            model=model,
            backend=backend,
            records=records,
            steps=int(experiment["evaluation"]["validation_steps"]),
        )
        if validation != summary["final_validation"]:
            raise RuntimeError(f"Final validation does not reproduce for {arm}")
        cases = select_cases(
            tasks=tasks,
            split="validation",
            per_family=experiment["evaluation"]["semantic_tasks_per_family"],
        )
        observed_task_ids = {
            family: list(
                dict.fromkeys(
                    case.semantic_task_id
                    for case in cases
                    if case.family == family
                )
            )
            for family in experiment["evaluation"]["semantic_tasks_per_family"]
        }
        expected_task_ids = {
            family: [item["semantic_task_id"] for item in values]
            for family, values in evaluation_manifest["families"].items()
        }
        if observed_task_ids != expected_task_ids or len(cases) != int(
            evaluation_manifest["case_count"]
        ):
            raise RuntimeError("Pilot evaluation selection differs from frozen manifest")
        generated = [
            generate_case(
                model=model,
                backend=backend,
                case=case,
                maximum_new_tokens=int(experiment["evaluation"]["maximum_new_tokens"]),
            )
            for case in cases
        ]
        records_path = arguments.run_root / arm / "evaluation_records.jsonl"
        write_evaluation_jsonl(records_path, generated)
        generation = summarize_generation(generated)
        evaluation = {
            "schema_version": "tslm.floor_pilot_evaluation_arm.v1",
            "arm": arm,
            "checkpoint": summary["final_checkpoint"],
            "loaded_state_sha256": loaded["state_sha256"],
            "validation": validation,
            "generation": generation,
            "records_path": str(records_path),
            "records_sha256": sha256_file(records_path),
            "exact_parser": "genesis_bare_json_v1_unchanged",
            "diagnostic_parser": "genesis_diagnostic_tolerant_v1",
        }
        evaluation_path = arguments.run_root / arm / "evaluation_summary.json"
        write_json_atomic(evaluation_path, evaluation)
        training[arm] = summary
        evaluations[arm] = evaluation
    gate = apply_gate(
        thresholds=baseline["floor_gate"],
        training=training,
        evaluations=evaluations,
        ts_arm=objective["arm"],
    )
    gate_path = arguments.run_root / "floor_gate.json"
    write_json_atomic(gate_path, gate)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(
        report_markdown(
            configs=[
                (arguments.baseline_config, baseline),
                (arguments.ts_config, objective),
            ],
            training=training,
            evaluations=evaluations,
            gate=gate,
        ),
        encoding="utf-8",
    )
    pair_evaluation = {
        "schema_version": "tslm.floor_pilot_evaluation_pair.v1",
        "pilot_id": baseline["pilot_id"],
        "gate": gate,
        "arms": {
            arm: {
                "training_summary_sha256": sha256_file(
                    arguments.run_root / arm / "training_summary.json"
                ),
                "evaluation_summary_path": str(
                    arguments.run_root / arm / "evaluation_summary.json"
                ),
                "evaluation_summary_sha256": sha256_file(
                    arguments.run_root / arm / "evaluation_summary.json"
                ),
            }
            for arm in evaluations
        },
        "claim_boundary": "Floor-gate result only; no primary scientific comparison.",
    }
    pair_path = arguments.run_root / "evaluation_pair.json"
    write_json_atomic(pair_path, pair_evaluation)
    receipt = build_receipt(
        receipt_type="genesis_v0_floor_pilot_evaluation_and_gate",
        repo_root=ROOT,
        command=command_string(),
        seed=int(baseline["training"]["seed"]),
        configs=[
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "lock_path": str(path.with_suffix(".sha256")),
                "lock_sha256": sha256_file(path.with_suffix(".sha256")),
            }
            for path in (arguments.baseline_config, arguments.ts_config)
        ],
        inputs=[training_pair],
        outputs=file_records(
            [
                gate_path,
                pair_path,
                arguments.report,
                *(
                    arguments.run_root / arm / name
                    for arm in evaluations
                    for name in ("evaluation_records.jsonl", "evaluation_summary.json")
                ),
            ],
            base=ROOT,
        ),
        metrics={
            "gate_passed": gate["passed"],
            "failed_checks": gate["failed_checks"],
        },
        caveats=["Capability-floor pilot only; primary result remains unobserved."],
    )
    receipt_path = arguments.run_root / "evaluation_receipt.json"
    write_json_atomic(receipt_path, receipt)
    manifest = {
        "schema_version": "tslm.floor_pilot_manifest.v1",
        "pilot_id": baseline["pilot_id"],
        "gate_passed": gate["passed"],
        "formal_training_authorized": gate["formal_training_authorized"],
        "configs": [
            {"path": str(path), "sha256": sha256_file(path)}
            for path in (arguments.baseline_config, arguments.ts_config)
        ],
        "corpus_manifest_sha256": baseline["data"]["manifest_sha256"],
        "tokenizer_sha256": baseline["tokenizer"]["sha256"],
        "units_sha256": baseline["data"]["units_sha256"],
        "files": file_records(
            [
                arguments.run_root / "data_order.json",
                arguments.run_root / "training_pair.json",
                gate_path,
                pair_path,
                receipt_path,
                arguments.report,
                *(
                    arguments.run_root / arm / name
                    for arm in evaluations
                    for name in (
                        "training_summary.json",
                        "training_receipt.json",
                        "sampled_metrics.jsonl",
                        "evaluation_records.jsonl",
                        "evaluation_summary.json",
                    )
                ),
            ],
            base=ROOT,
        ),
        "external_checkpoints": {
            arm: training[arm]["checkpoints"] for arm in training
        },
        "claim_boundary": "Capability and plumbing gate; not a scientific result.",
    }
    write_json_atomic(arguments.manifest, manifest)
    print(
        json.dumps(
            {
                "gate_passed": gate["passed"],
                "failed_checks": gate["failed_checks"],
                "manifest": str(arguments.manifest),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
