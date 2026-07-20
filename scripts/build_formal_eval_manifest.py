#!/usr/bin/env python3
"""Build the output-independent Genesis v0 formal evaluation manifest."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from tokenizers import Tokenizer

from tslm.config import sha256_file
from tslm.experiment import verify_release_manifest
from tslm.formal import formal_cases
from tslm.genesis_eval import read_jsonl_dicts
from tslm.receipts import build_receipt, command_string, file_records, write_json_atomic


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-manifest",
        type=Path,
        default=Path("data/manifests/genesis_corpus_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/genesis_v0_formal_eval_v1.json"),
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=Path("artifacts/formal_preflight/formal_eval_build_receipt.json"),
    )
    arguments = parser.parse_args()
    corpus = verify_release_manifest(arguments.corpus_manifest)
    tasks_record = next(
        record
        for record in corpus["artifacts"]
        if record["path"].endswith("semantic_tasks.jsonl")
    )
    tasks_path = Path(tasks_record["path"])
    if sha256_file(tasks_path) != tasks_record["sha256"]:
        raise RuntimeError("Formal semantic-task artifact hash differs")
    tokenizer_path = Path(corpus["tokenizer"]["path"])
    if sha256_file(tokenizer_path) != corpus["tokenizer"]["sha256"]:
        raise RuntimeError("Formal tokenizer artifact hash differs")
    backend = Tokenizer.from_file(str(tokenizer_path))
    tasks = read_jsonl_dicts(tasks_path)
    cases, case_records, per_family = formal_cases(tasks=tasks, backend=backend)
    task_ids = list(dict.fromkeys(case.semantic_task_id for case in cases))
    transformations = Counter(case.transformation for case in cases)
    interventions = Counter(case.intervention for case in cases)
    polarities = Counter(record["expected_answer_polarity"] for record in case_records)
    manifest = {
        "schema_version": "tslm.genesis_v0_formal_eval_manifest.v1",
        "manifest_id": "genesis-v0-formal-eval-v1",
        "frozen": True,
        "selection": "every corpus-v1 test semantic task in all six ORBIT families",
        "corpus_manifest_path": str(arguments.corpus_manifest),
        "corpus_manifest_sha256": sha256_file(arguments.corpus_manifest),
        "semantic_tasks_path": str(tasks_path),
        "semantic_tasks_sha256": tasks_record["sha256"],
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": corpus["tokenizer"]["sha256"],
        "semantic_task_count": len(task_ids),
        "semantic_task_ids": task_ids,
        "semantic_tasks_per_family": per_family,
        "case_count": len(case_records),
        "transformation_case_counts": dict(sorted(transformations.items())),
        "intervention_case_counts": dict(sorted(interventions.items())),
        "expected_answer_polarity_counts": dict(sorted(polarities.items())),
        "representations": [
            {
                "transformation": "canonical",
                "palette": "identity",
                "intervention": "direct",
                "training_status": "transformation_and_palette_seen; semantic_ID_held_out",
            },
            {
                "transformation": "lexical_contrast",
                "palette": "palette_a",
                "intervention": "direct",
                "training_status": "transformation_and_palette_seen; semantic_ID_held_out",
            },
            {
                "transformation": "structural_contrast",
                "palette": "palette_b",
                "intervention": "direct",
                "training_status": "transformation_and_palette_held_out",
            },
            {
                "transformation": "adjudicator",
                "palette": "generated_palette_holdout_v1",
                "intervention": "direct",
                "training_status": "transformation_and_palette_held_out",
            },
            {
                "transformation": "canonical",
                "palette": "identity",
                "intervention": "cheap_decomposition",
                "training_status": "semantic_ID_held_out",
            },
        ],
        "primary_flip_estimator": {
            "unit": "unordered representation pair within semantic task",
            "eligible_direct_pairs": "five of six pairs: at least one member is structural_contrast or adjudicator",
            "pairs_per_task": 5,
            "pair_observations_per_seed": len(task_ids) * 5,
            "bootstrap_unit": "semantic_task_id_with_all_paired_seeds",
            "bootstrap_seed": 20260720,
            "bootstrap_replicates": 10000,
            "confidence": 0.95,
        },
        "diagnostic_flip_estimators": [
            "all_six_unordered_direct_representation_pairs",
            "task_any_correctness_flip",
        ],
        "held_out_axes": {
            "semantic_task_ids": "all listed IDs are corpus test split",
            "symbol_palettes": ["palette_b", "generated_palette_holdout_v1"],
            "transformations": ["structural_contrast", "adjudicator"],
            "task_family": "finite_constraint forced wholly to test",
            "orbit_groups": "one leakage group per listed semantic task",
        },
        "maximum_new_tokens": 32,
        "context_length": 256,
        "maximum_observed_prompt_tokens": max(
            record["prompt_tokens"] for record in case_records
        ),
        "exact_parser": "genesis_bare_json_v1_unchanged",
        "diagnostic_parser": "genesis_diagnostic_tolerant_v1",
        "cases": case_records,
        "claim_boundary": "Frozen formal test definition; contains no model output.",
    }
    write_json_atomic(arguments.output, manifest)
    receipt = build_receipt(
        receipt_type="genesis_v0_formal_evaluation_manifest_build",
        repo_root=ROOT,
        command=command_string(),
        seed=20260720,
        configs=[],
        inputs=[
            {
                "corpus_manifest_sha256": manifest["corpus_manifest_sha256"],
                "semantic_tasks_sha256": manifest["semantic_tasks_sha256"],
                "tokenizer_sha256": manifest["tokenizer_sha256"],
            }
        ],
        outputs=file_records([arguments.output], base=ROOT),
        metrics={
            "semantic_tasks": manifest["semantic_task_count"],
            "cases": manifest["case_count"],
            "primary_pair_observations_per_seed": manifest[
                "primary_flip_estimator"
            ]["pair_observations_per_seed"],
        },
        caveats=["Selection is output-independent and precedes formal training."],
    )
    write_json_atomic(arguments.receipt, receipt)
    print(
        json.dumps(
            {
                "semantic_tasks": manifest["semantic_task_count"],
                "cases": manifest["case_count"],
                "maximum_prompt_tokens": manifest[
                    "maximum_observed_prompt_tokens"
                ],
                "manifest_sha256": sha256_file(arguments.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
