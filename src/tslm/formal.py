"""Frozen Genesis v0 formal-evaluation and paired-analysis primitives."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import hashlib
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .config import canonical_json_bytes
from .corpus_units import DOMAIN_ORDER
from .corpus_v1 import ORBIT_FAMILIES
from .genesis_eval import (
    GenesisCase,
    auxiliary_metrics_all_units,
    select_cases,
    summarize_generation,
)
from .model import GenesisDecoder


DIRECT_TRANSFORMATIONS = (
    "canonical",
    "lexical_contrast",
    "structural_contrast",
    "adjudicator",
)
HELD_OUT_TRANSFORMATIONS = frozenset({"structural_contrast", "adjudicator"})


def expected_answer_polarity(answer: str) -> str:
    if answer in {"true", "false"}:
        return answer
    if answer.lstrip("-").isdigit():
        return "integer"
    if "=" in answer and "," in answer:
        return "assignment"
    return "symbol"


def semantic_complexity(semantic: Mapping[str, Any]) -> int:
    family = semantic["family"]
    if family == "boolean_dag":
        return len(semantic["nodes"])
    if family == "deterministic_fsm":
        return len(semantic["states"]) * len(semantic["input"])
    if family == "typed_stack_machine":
        return len(semantic["program"])
    if family == "modular_chain":
        return len(semantic["operations"])
    if family == "labelled_graph":
        return len(semantic["edges"])
    if family == "finite_constraint":
        return len(semantic["variables"]) * len(semantic["constraints"])
    raise ValueError(f"No formal complexity definition for {family}")


def case_id(case: GenesisCase) -> str:
    payload = {
        "semantic_task_id": case.semantic_task_id,
        "transformation": case.transformation,
        "palette": case.palette,
        "intervention": case.intervention,
    }
    return "formal-case-" + hashlib.sha256(canonical_json_bytes(payload)).hexdigest()[:24]


def formal_cases(
    *, tasks: Iterable[Mapping[str, Any]], backend: Tokenizer
) -> tuple[list[GenesisCase], list[dict[str, Any]], dict[str, int]]:
    task_list = list(tasks)
    counts = Counter(
        task["semantic_family"]
        for task in task_list
        if task["split"] == "test" and task["semantic_family"] in ORBIT_FAMILIES
    )
    per_family = {family: counts[family] for family in ORBIT_FAMILIES}
    if any(count < 1 for count in per_family.values()):
        raise ValueError("Formal test split does not cover every ORBIT family")
    cases = select_cases(tasks=task_list, split="test", per_family=per_family)
    task_by_id = {task["semantic_task_id"]: task for task in task_list}
    records: list[dict[str, Any]] = []
    for case in cases:
        task = task_by_id[case.semantic_task_id]
        prefix = f"[BOS] {' '.join(case.prompt.split())} [SEP]"
        prompt_tokens = len(backend.encode(prefix).ids)
        records.append(
            {
                "case_id": case_id(case),
                "semantic_task_id": case.semantic_task_id,
                "family": case.family,
                "transformation": case.transformation,
                "palette": case.palette,
                "intervention": case.intervention,
                "expected_answer": case.expected_answer,
                "expected_answer_polarity": expected_answer_polarity(
                    case.expected_answer
                ),
                "semantic_sha256": hashlib.sha256(
                    canonical_json_bytes(task["semantic"])
                ).hexdigest(),
                "prompt_sha256": hashlib.sha256(
                    case.prompt.encode("utf-8")
                ).hexdigest(),
                "prompt_tokens": prompt_tokens,
                "complexity": semantic_complexity(task["semantic"]),
                "primary_pair_eligible": case.intervention == "direct",
                "held_out_transformation": case.transformation
                in HELD_OUT_TRANSFORMATIONS,
            }
        )
    if len({record["case_id"] for record in records}) != len(records):
        raise AssertionError("Formal case IDs are not unique")
    if any(record["prompt_tokens"] > 256 for record in records):
        raise ValueError("Formal evaluation prompt exceeds context 256")
    return cases, records, per_family


def verify_formal_case_manifest(
    *, manifest: Mapping[str, Any], tasks: Iterable[Mapping[str, Any]], backend: Tokenizer
) -> list[GenesisCase]:
    cases, records, per_family = formal_cases(tasks=tasks, backend=backend)
    if (
        records != manifest["cases"]
        or per_family != manifest["semantic_tasks_per_family"]
        or len(cases) != manifest["case_count"]
    ):
        raise RuntimeError("Formal case selection differs from frozen manifest")
    return cases


def _group_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "cases": len(records),
        "exact_accuracy": sum(bool(row["exact_verifier_correct"]) for row in records)
        / len(records),
        "schema_validity": sum(bool(row["strict_schema_valid"]) for row in records)
        / len(records),
        "token_answer_accuracy": sum(float(row["token_answer_accuracy"]) for row in records)
        / len(records),
    }


def _bucket(value: int, boundaries: Sequence[int]) -> str:
    lower = 0
    for upper in boundaries:
        if value <= upper:
            return f"{lower}-{upper}"
        lower = upper + 1
    return f"{lower}+"


def formal_generation_summary(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Add preregistered formal metrics to the unchanged smoke/pilot summary."""

    summary = summarize_generation(records)
    # Wall-clock observations are stored in a separate receipt so this
    # scientific summary is byte-reproducible across identical reruns.
    summary.pop("inference_sampled_tokens_per_second")
    summary.pop("latency_seconds")
    summary["timing_source"] = "separate_observed_evaluation_timing"
    direct_by_task: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    decomposition_by_task: dict[str, Mapping[str, Any]] = {}
    for row in records:
        if row["intervention"] == "cheap_decomposition":
            decomposition_by_task[row["semantic_task_id"]] = row
        else:
            direct_by_task[row["semantic_task_id"]][row["transformation"]] = row
    primary_disagreements = primary_pairs = 0
    all_disagreements = all_pairs = 0
    per_task: dict[str, Any] = {}
    direct_decomposition_disagreements = 0
    for task_id, transformed in sorted(direct_by_task.items()):
        if set(transformed) != set(DIRECT_TRANSFORMATIONS):
            raise ValueError(f"Incomplete formal orbit for {task_id}")
        primary_task_disagreements = primary_task_pairs = 0
        all_task_disagreements = all_task_pairs = 0
        for left, right in combinations(DIRECT_TRANSFORMATIONS, 2):
            differs = bool(transformed[left]["exact_verifier_correct"]) != bool(
                transformed[right]["exact_verifier_correct"]
            )
            all_task_disagreements += int(differs)
            all_task_pairs += 1
            if left in HELD_OUT_TRANSFORMATIONS or right in HELD_OUT_TRANSFORMATIONS:
                primary_task_disagreements += int(differs)
                primary_task_pairs += 1
        decomposition = decomposition_by_task[task_id]
        canonical = transformed["canonical"]
        direct_decomposition_disagrees = (
            canonical.get("tolerant_answer") != decomposition.get("tolerant_answer")
        )
        direct_decomposition_disagreements += int(direct_decomposition_disagrees)
        primary_disagreements += primary_task_disagreements
        primary_pairs += primary_task_pairs
        all_disagreements += all_task_disagreements
        all_pairs += all_task_pairs
        per_task[task_id] = {
            **summary["per_task"][task_id],
            "primary_heldout_pair_flip_fraction": primary_task_disagreements
            / primary_task_pairs,
            "primary_heldout_pair_disagreements": primary_task_disagreements,
            "primary_heldout_pairs": primary_task_pairs,
            "all_pair_flip_fraction": all_task_disagreements / all_task_pairs,
            "all_pair_disagreements": all_task_disagreements,
            "all_pairs": all_task_pairs,
            "direct_decomposition_answer_disagreement": direct_decomposition_disagrees,
        }

    outcome_confusion = {
        "accept": {"accept": 0, "reject": 0, "invalid": 0},
        "reject": {"accept": 0, "reject": 0, "invalid": 0},
    }
    for row in records:
        expected = "accept" if row["strict_answer_correct"] else "reject"
        predicted = (
            "invalid"
            if not row["strict_schema_valid"]
            else ("accept" if row["accepted"] else "reject")
        )
        outcome_confusion[expected][predicted] += 1
    outcome_correct = sum(
        outcome_confusion[label][label] for label in ("accept", "reject")
    )
    f1_values: list[float] = []
    for label in ("accept", "reject"):
        other = "reject" if label == "accept" else "accept"
        true_positive = outcome_confusion[label][label]
        false_positive = outcome_confusion[other][label]
        false_negative = sum(
            outcome_confusion[label][prediction]
            for prediction in ("accept", "reject", "invalid")
            if prediction != label
        )
        denominator = 2 * true_positive + false_positive + false_negative
        f1_values.append(2 * true_positive / denominator if denominator else 0.0)

    def grouped(field: str) -> dict[str, Any]:
        values: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in records:
            values[str(row[field])].append(row)
        return {key: _group_metrics(value) for key, value in sorted(values.items())}

    complexity_records: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    length_records: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        complexity_records[_bucket(int(row["complexity"]), (5, 8, 16, 32))].append(row)
        length_records[_bucket(int(row["prompt_tokens"]), (96, 128, 160))].append(row)
    strict_wrong_valid = [
        row
        for row in records
        if row["strict_schema_valid"] and not row["strict_answer_correct"]
    ]
    return {
        **summary,
        "primary_heldout_pair_correctness_flip_rate": primary_disagreements
        / primary_pairs,
        "primary_heldout_pair_disagreements": primary_disagreements,
        "primary_heldout_representation_pairs": primary_pairs,
        "all_pair_correctness_flip_rate": all_disagreements / all_pairs,
        "all_pair_disagreements": all_disagreements,
        "all_representation_pairs": all_pairs,
        "task_any_flip_rate": summary["orbit_correctness_flip_rate"],
        "verifier_outcome_accuracy": outcome_correct / len(records),
        "verifier_outcome_macro_f1": sum(f1_values) / len(f1_values),
        "verifier_outcome_confusion": outcome_confusion,
        "schema_valid_wrong_answer_false_accept_rate": (
            sum(bool(row["accepted"]) for row in strict_wrong_valid)
            / len(strict_wrong_valid)
            if strict_wrong_valid
            else 0.0
        ),
        "schema_valid_wrong_answer_count": len(strict_wrong_valid),
        "direct_decomposition_answer_disagreement_rate": (
            direct_decomposition_disagreements / len(direct_by_task)
        ),
        "by_expected_answer_polarity": grouped("expected_answer_polarity"),
        "by_output_schema": {
            key: _group_metrics(value)
            for key, value in sorted(
                {
                    "bare_json_valid": [
                        row for row in records if row["strict_schema_valid"]
                    ],
                    "invalid": [
                        row for row in records if not row["strict_schema_valid"]
                    ],
                }.items()
            )
            if value
        },
        "by_complexity_bin": {
            key: _group_metrics(value)
            for key, value in sorted(complexity_records.items())
        },
        "by_prompt_token_bin": {
            key: _group_metrics(value)
            for key, value in sorted(length_records.items())
        },
        "per_task": per_task,
    }


@torch.no_grad()
def frozen_validation_metrics(
    *, model: GenesisDecoder, arrays: Mapping[str, np.ndarray]
) -> dict[str, Any]:
    """Measure all frozen validation units, with natural loss reported separately."""

    totals: dict[str, dict[str, float | int]] = {
        domain: {"loss_sum": 0.0, "correct": 0, "tokens": 0, "units": 0}
        for domain in DOMAIN_ORDER
    }
    model.eval()
    for unit in range(len(arrays["input_ids"])):
        inputs = torch.from_numpy(arrays["input_ids"][unit].astype(np.int64))
        labels = torch.from_numpy(arrays["labels"][unit].astype(np.int64))
        output = model(inputs)
        domain = DOMAIN_ORDER[int(arrays["domain_ids"][unit])]
        entry = totals[domain]
        entry["loss_sum"] = float(entry["loss_sum"]) + float(
            F.cross_entropy(
                output.logits.reshape(-1, output.logits.shape[-1]),
                labels.reshape(-1),
                reduction="sum",
            )
        )
        entry["correct"] = int(entry["correct"]) + int(
            (output.logits.argmax(dim=-1) == labels).sum()
        )
        entry["tokens"] = int(entry["tokens"]) + labels.numel()
        entry["units"] = int(entry["units"]) + 1
    by_domain = {
        domain: {
            "units": int(values["units"]),
            "tokens": int(values["tokens"]),
            "next_token_loss": float(values["loss_sum"]) / int(values["tokens"]),
            "next_token_accuracy": int(values["correct"]) / int(values["tokens"]),
        }
        for domain, values in totals.items()
        if int(values["tokens"])
    }
    tokens = sum(int(values["tokens"]) for values in totals.values())
    result: dict[str, Any] = {
        "schema_version": "tslm.formal_validation_metrics.v1",
        "units": int(len(arrays["input_ids"])),
        "tokens": tokens,
        "next_token_loss": sum(float(values["loss_sum"]) for values in totals.values())
        / tokens,
        "next_token_accuracy": sum(int(values["correct"]) for values in totals.values())
        / tokens,
        "natural_validation": by_domain["general_english_natural"],
        "by_domain": by_domain,
    }
    if model.verifier_head is not None:
        auxiliary = auxiliary_metrics_all_units(model=model, arrays=arrays)
        result["verifier_head"] = auxiliary["verifier_head"]
        result["tension_head"] = auxiliary["tension_head"]
    return result


def paired_primary_analysis(
    *,
    final_summaries: Mapping[int, Mapping[str, Mapping[str, Any]]],
    baseline_arm: str,
    ts_arm: str,
    bootstrap_seed: int,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    seeds = sorted(final_summaries)
    task_ids: set[str] | None = None
    for seed in seeds:
        for arm in (baseline_arm, ts_arm):
            observed = set(final_summaries[seed][arm]["per_task"])
            if task_ids is None:
                task_ids = observed
            elif observed != task_ids:
                raise ValueError("Paired primary semantic-task sets differ")
    ordered_tasks = sorted(task_ids or ())
    if not ordered_tasks:
        raise ValueError("Paired primary analysis has no common semantic tasks")
    deltas = np.asarray(
        [
            [
                float(
                    final_summaries[seed][ts_arm]["per_task"][task][
                        "primary_heldout_pair_flip_fraction"
                    ]
                )
                - float(
                    final_summaries[seed][baseline_arm]["per_task"][task][
                        "primary_heldout_pair_flip_fraction"
                    ]
                )
                for seed in seeds
            ]
            for task in ordered_tasks
        ],
        dtype=np.float64,
    )
    generator = np.random.default_rng(bootstrap_seed)
    bootstrap = np.empty(bootstrap_replicates, dtype=np.float64)
    for replicate in range(bootstrap_replicates):
        sampled = generator.integers(0, len(ordered_tasks), size=len(ordered_tasks))
        bootstrap[replicate] = float(deltas[sampled].mean())
    baseline_flip = float(
        np.mean(
            [
                final_summaries[seed][baseline_arm][
                    "primary_heldout_pair_correctness_flip_rate"
                ]
                for seed in seeds
            ]
        )
    )
    ts_flip = float(
        np.mean(
            [
                final_summaries[seed][ts_arm][
                    "primary_heldout_pair_correctness_flip_rate"
                ]
                for seed in seeds
            ]
        )
    )

    def arm_mean(metric: str, arm: str) -> float:
        return float(np.mean([final_summaries[seed][arm][metric] for seed in seeds]))

    verifier_delta = arm_mean("verifier_outcome_accuracy", ts_arm) - arm_mean(
        "verifier_outcome_accuracy", baseline_arm
    )
    false_accept_delta = arm_mean("false_accept_rate", ts_arm) - arm_mean(
        "false_accept_rate", baseline_arm
    )
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    absolute_reduction = baseline_flip - ts_flip
    success_checks = {
        "absolute_flip_reduction_at_least_0_02": absolute_reduction >= 0.02,
        "upper_paired_95pct_bound_below_zero": float(upper) < 0.0,
        "verifier_accuracy_no_worse_than_0_01": verifier_delta >= -0.01,
        "false_accept_no_worse_than_0_01": false_accept_delta <= 0.01,
    }
    return {
        "schema_version": "tslm.genesis_v0_paired_primary_analysis.v1",
        "seeds": seeds,
        "semantic_tasks": len(ordered_tasks),
        "paired_observations": int(deltas.size),
        "baseline_flip_rate": baseline_flip,
        "ts_flip_rate": ts_flip,
        "b_minus_a_flip_rate": ts_flip - baseline_flip,
        "absolute_flip_reduction_a_minus_b": absolute_reduction,
        "paired_bootstrap": {
            "unit": "semantic_task_id_with_all_paired_seeds",
            "seed": bootstrap_seed,
            "replicates": bootstrap_replicates,
            "confidence": 0.95,
            "lower": float(lower),
            "upper": float(upper),
        },
        "verifier_accuracy": {
            "baseline": arm_mean("verifier_outcome_accuracy", baseline_arm),
            "ts": arm_mean("verifier_outcome_accuracy", ts_arm),
            "b_minus_a": verifier_delta,
        },
        "false_accept_rate": {
            "baseline": arm_mean("false_accept_rate", baseline_arm),
            "ts": arm_mean("false_accept_rate", ts_arm),
            "b_minus_a": false_accept_delta,
        },
        "success_checks": success_checks,
        "primary_success": all(success_checks.values()),
        "per_seed": {
            str(seed): {
                "baseline_flip_rate": final_summaries[seed][baseline_arm][
                    "primary_heldout_pair_correctness_flip_rate"
                ],
                "ts_flip_rate": final_summaries[seed][ts_arm][
                    "primary_heldout_pair_correctness_flip_rate"
                ],
            }
            for seed in seeds
        },
    }
