#!/usr/bin/env python3
"""Apply the frozen paired Genesis v0 decision rule to final checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tslm.config import load_frozen_config, read_json, sha256_file
from tslm.formal import paired_primary_analysis
from tslm.receipts import build_receipt, command_string, file_records, write_json_atomic


ROOT = Path(__file__).resolve().parents[1]


def classify(analysis: dict[str, Any], summaries: list[dict[str, Any]]) -> str:
    maximum_exact = max(
        float(summary["full_exact_verifier_accuracy"]) for summary in summaries
    )
    minimum_validity = min(
        float(summary["semantic_response_validity"]) for summary in summaries
    )
    if maximum_exact < 0.10 or minimum_validity < 0.10:
        return "evaluation floor"
    if analysis["primary_success"]:
        return "TS objective advantage"
    checks = analysis["success_checks"]
    if (
        analysis["b_minus_a_flip_rate"] >= 0.02
        or not checks["verifier_accuracy_no_worse_than_0_01"]
        or not checks["false_accept_no_worse_than_0_01"]
    ):
        return "TS objective harm"
    return "neutral"


def report(result: dict[str, Any]) -> str:
    analysis = result["primary_analysis"]
    checks = analysis["success_checks"]
    lines = [
        "# Genesis v0 sealed primary result",
        "",
        f"Classification: **{result['classification']}**.",
        "",
        "This report applies the frozen decision rule to final step-49,152 checkpoints only. No ablation result or trajectory checkpoint contributed to the classification.",
        "",
        "## Primary comparison",
        "",
        f"Model A held-out pair flip rate: {analysis['baseline_flip_rate']:.6f}.",
        f"Model B held-out pair flip rate: {analysis['ts_flip_rate']:.6f}.",
        f"B minus A: {analysis['b_minus_a_flip_rate']:.6f}; absolute A-minus-B reduction: {analysis['absolute_flip_reduction_a_minus_b']:.6f}.",
        f"Paired 95% bootstrap interval for B minus A: [{analysis['paired_bootstrap']['lower']:.6f}, {analysis['paired_bootstrap']['upper']:.6f}].",
        "",
        "## Frozen success checks",
        "",
    ]
    for name, passed in checks.items():
        lines.append(f"- {'PASS' if passed else 'FAIL'} — `{name}`.")
    lines.extend(
        [
            "",
            f"Verifier-outcome accuracy B-minus-A: {analysis['verifier_accuracy']['b_minus_a']:.6f} (noninferiority margin -0.01).",
            f"False-accept rate B-minus-A: {analysis['false_accept_rate']['b_minus_a']:.6f} (noninferiority margin +0.01).",
            "",
            "The primary estimator is the correctness-disagreement rate over the five unordered within-task representation pairs that include a held-out structural or adjudicator surface. The bootstrap resamples semantic task IDs and keeps all three paired seeds together.",
            "",
            "This synthetic held-out result does not establish general language competence or broad reasoning. Next-token loss is diagnostic only. The final checkpoint was fixed in advance and was not selected from the trajectory.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=Path("configs/genesis_v0_formal_baseline_v1.json"),
    )
    parser.add_argument(
        "--ts-config",
        type=Path,
        default=Path("configs/genesis_v0_formal_ts_objective_v1.json"),
    )
    parser.add_argument(
        "--run-manifest",
        type=Path,
        default=Path("data/manifests/genesis_v0_formal_run_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/formal_results/primary_analysis.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/GENESIS_V0_PRIMARY_RESULT.md"),
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=Path("artifacts/formal_results/primary_analysis_receipt.json"),
    )
    arguments = parser.parse_args()
    baseline = load_frozen_config(arguments.baseline_config)
    objective = load_frozen_config(arguments.ts_config)
    run_manifest_lock = arguments.run_manifest.with_suffix(".sha256")
    run_manifest_sha = run_manifest_lock.read_text(encoding="utf-8").split()[0]
    if sha256_file(arguments.run_manifest) != run_manifest_sha:
        raise RuntimeError("Formal analysis run-manifest lock differs")
    run_manifest = read_json(arguments.run_manifest)
    final_summaries: dict[int, dict[str, dict[str, Any]]] = {}
    summary_records: list[dict[str, Any]] = []
    summary_inputs: list[dict[str, Any]] = []
    for run in run_manifest["runs"]:
        evaluation_manifest_path = (
            Path(run["run_directory"]) / "evaluation" / "evaluation_manifest.json"
        )
        evaluation_manifest = read_json(evaluation_manifest_path)
        if (
            evaluation_manifest["run_id"] != run["run_id"]
            or evaluation_manifest["primary_step"] != 49152
        ):
            raise RuntimeError(f"Formal run evaluation identity differs: {run['run_id']}")
        primary_path = Path(evaluation_manifest["primary_summary_path"])
        primary_record = next(
            record
            for record in evaluation_manifest["trajectory"]
            if record["step"] == 49152
        )
        if sha256_file(primary_path) != primary_record["summary_sha256"]:
            raise RuntimeError(f"Formal primary summary hash differs: {run['run_id']}")
        checkpoint_summary = read_json(primary_path)
        if checkpoint_summary["primary_checkpoint"] is not True:
            raise RuntimeError("Formal analysis attempted a non-primary checkpoint")
        generation = checkpoint_summary["generation"]
        final_summaries.setdefault(int(run["seed"]), {})[run["arm"]] = generation
        summary_records.append(generation)
        summary_inputs.append(
            {
                "run_id": run["run_id"],
                "evaluation_manifest_path": str(evaluation_manifest_path),
                "evaluation_manifest_sha256": sha256_file(
                    evaluation_manifest_path
                ),
                "primary_summary_path": str(primary_path),
                "primary_summary_sha256": primary_record["summary_sha256"],
                "final_checkpoint_sha256": primary_record["checkpoint_sha256"],
            }
        )
    if any(set(arms) != {baseline["arm"], objective["arm"]} for arms in final_summaries.values()):
        raise RuntimeError("Formal paired analysis is missing an arm")
    bootstrap = baseline["evaluation"]["bootstrap"]
    analysis = paired_primary_analysis(
        final_summaries=final_summaries,
        baseline_arm=baseline["arm"],
        ts_arm=objective["arm"],
        bootstrap_seed=int(bootstrap["seed"]),
        bootstrap_replicates=int(bootstrap["replicates"]),
    )
    result = {
        "schema_version": "tslm.genesis_v0_primary_result.v1",
        "formal_id": baseline["formal_id"],
        "run_manifest_path": str(arguments.run_manifest),
        "run_manifest_sha256": run_manifest_sha,
        "primary_checkpoint_step": 49152,
        "primary_analysis": analysis,
        "classification": classify(analysis, summary_records),
        "classification_rules": baseline["decision_rule"]["classification"],
        "inputs": summary_inputs,
        "primary_result_sealed_before_ablation": True,
        "claim_boundary": "Registered synthetic held-outs only; no broad language or reasoning claim.",
    }
    write_json_atomic(arguments.output, result)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(report(result), encoding="utf-8")
    receipt = build_receipt(
        receipt_type="genesis_v0_formal_primary_analysis",
        repo_root=ROOT,
        command=command_string(),
        seed=int(bootstrap["seed"]),
        configs=[
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "lock_sha256": sha256_file(path.with_suffix(".sha256")),
            }
            for path in (arguments.baseline_config, arguments.ts_config)
        ],
        inputs=summary_inputs,
        outputs=file_records([arguments.output, arguments.report], base=ROOT),
        metrics={
            "classification": result["classification"],
            "primary_success": analysis["primary_success"],
            "b_minus_a_flip_rate": analysis["b_minus_a_flip_rate"],
            "paired_95pct_upper": analysis["paired_bootstrap"]["upper"],
        },
        caveats=["Final checkpoints only; synthetic held-outs do not establish general reasoning."],
    )
    write_json_atomic(arguments.receipt, receipt)
    print(
        json.dumps(
            {
                "classification": result["classification"],
                "primary_success": analysis["primary_success"],
                "b_minus_a_flip_rate": analysis["b_minus_a_flip_rate"],
                "paired_95pct_upper": analysis["paired_bootstrap"]["upper"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
