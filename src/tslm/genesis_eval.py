"""Frozen multi-resolution evaluation for Genesis corpus-v1 experiments."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .config import canonical_json_bytes
from .corpus_units import DOMAIN_ORDER, arrays_from_units, build_unit_specs
from .corpus_v1 import (
    ORBIT_FAMILIES,
    parse_strict_response,
    render_world,
    strict_response,
    wrong_answer,
)
from .model import GenesisDecoder


TOLERANT_PARSER_VERSION = "genesis_diagnostic_tolerant_v1"


def read_jsonl_dicts(path: str | Path) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Non-object JSONL {path}:{line_number}")
            values.append(value)
    return values


def load_corpus_records(artifact_root: str | Path) -> list[dict[str, Any]]:
    root = Path(artifact_root)
    return [
        record
        for split in ("train", "validation", "test")
        for record in read_jsonl_dicts(root / "corpus" / f"{split}.jsonl")
    ]


def equal_width_ece(
    probabilities: Sequence[float], outcomes: Sequence[bool], bins: int = 10
) -> float:
    if len(probabilities) != len(outcomes):
        raise ValueError("Calibration probability/outcome lengths differ")
    if not probabilities:
        return 0.0
    total = len(probabilities)
    error = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        selected = [
            item
            for item, probability in enumerate(probabilities)
            if lower <= probability < upper or (index == bins - 1 and probability == 1.0)
        ]
        if not selected:
            continue
        confidence = sum(probabilities[item] for item in selected) / len(selected)
        accuracy = sum(outcomes[item] for item in selected) / len(selected)
        error += len(selected) / total * abs(confidence - accuracy)
    return error


def confusion_matrix(
    expected: Sequence[int], predicted: Sequence[int], classes: int
) -> list[list[int]]:
    matrix = [[0 for _ in range(classes)] for _ in range(classes)]
    for target, guess in zip(expected, predicted, strict=True):
        matrix[target][guess] += 1
    return matrix


def validation_metrics(
    *,
    model: GenesisDecoder,
    backend: Tokenizer,
    records: Iterable[Mapping[str, Any]],
    steps: int,
) -> dict[str, Any]:
    specs = build_unit_specs(records, backend, model.config.context_length, split="validation")
    arrays, _ = arrays_from_units(specs)
    domain_indices = {
        domain: np.flatnonzero(arrays["domain_ids"] == DOMAIN_ORDER.index(domain))
        for domain in DOMAIN_ORDER
    }
    cycle = (
        "general_english_natural",
        "code",
        "general_english_natural",
        "exodus_orbit_worlds",
        "general_english_natural",
        "mathematics",
        "general_english_natural",
        "tslc",
        "general_english_natural",
        "exodus_orbit_worlds",
        "code",
        "general_english_natural",
        "mathematics",
        "general_english_natural",
        "exodus_orbit_worlds",
        "tslc",
        "general_english_natural",
        "code",
        "mathematics",
        "exodus_orbit_worlds",
    )
    occurrences = Counter()
    loss_sum = 0.0
    correct_tokens = 0
    total_tokens = 0
    verifier_targets: list[int] = []
    verifier_predictions: list[int] = []
    verifier_correct_probabilities: list[float] = []
    tension_targets: list[float] = []
    tension_probabilities: list[float] = []
    model.eval()
    with torch.no_grad():
        for step in range(steps):
            domain = cycle[step % len(cycle)]
            candidates = domain_indices[domain]
            if not len(candidates):
                raise ValueError(f"Validation split has no units for {domain}")
            unit = int(candidates[occurrences[domain] % len(candidates)])
            occurrences[domain] += 1
            inputs = torch.from_numpy(arrays["input_ids"][unit].astype(np.int64))
            labels = torch.from_numpy(arrays["labels"][unit].astype(np.int64))
            output = model(inputs)
            loss_sum += float(
                F.cross_entropy(
                    output.logits.reshape(-1, output.logits.shape[-1]),
                    labels.reshape(-1),
                    reduction="sum",
                )
            )
            predictions = output.logits.argmax(dim=-1)
            correct_tokens += int((predictions == labels).sum())
            total_tokens += labels.numel()
            positions = torch.from_numpy(
                arrays["answer_positions"][unit].astype(np.int64)
            )
            verifier = arrays["verifier_targets"][unit]
            verifier_mask = verifier != -100
            if output.verifier_logits is not None and np.any(verifier_mask):
                rows = torch.from_numpy(np.flatnonzero(verifier_mask).astype(np.int64))
                selected = output.verifier_logits[rows, positions[rows]].softmax(dim=-1)
                targets = torch.from_numpy(verifier[verifier_mask].astype(np.int64))
                verifier_targets.extend(int(value) for value in targets)
                verifier_predictions.extend(int(value) for value in selected.argmax(dim=-1))
                verifier_correct_probabilities.extend(
                    float(selected[index, target])
                    for index, target in enumerate(targets)
                )
            tension = arrays["tension_targets"][unit]
            tension_mask = np.isfinite(tension)
            if output.tension_logits is not None and np.any(tension_mask):
                rows = torch.from_numpy(np.flatnonzero(tension_mask).astype(np.int64))
                selected = output.tension_logits[rows, positions[rows]].sigmoid()
                tension_targets.extend(float(value) for value in tension[tension_mask])
                tension_probabilities.extend(float(value) for value in selected)
    result: dict[str, Any] = {
        "steps": steps,
        "tokens": total_tokens,
        "next_token_loss": loss_sum / total_tokens,
        "next_token_accuracy": correct_tokens / total_tokens,
        "domain_steps": dict(sorted(occurrences.items())),
    }
    if verifier_targets:
        result["verifier_head"] = {
            "eligible": len(verifier_targets),
            "accuracy": sum(
                target == prediction
                for target, prediction in zip(
                    verifier_targets, verifier_predictions, strict=True
                )
            )
            / len(verifier_targets),
            "target_counts": {
                str(key): value
                for key, value in sorted(Counter(verifier_targets).items())
            },
            "prediction_counts": {
                str(key): value
                for key, value in sorted(Counter(verifier_predictions).items())
            },
            "confusion_matrix_rows_target_columns_prediction": confusion_matrix(
                verifier_targets, verifier_predictions, 3
            ),
            "correct_class_probability_std": float(
                np.std(verifier_correct_probabilities)
            ),
        }
    if tension_targets:
        outcomes = [bool(value) for value in tension_targets]
        result["tension_head"] = {
            "eligible": len(tension_targets),
            "target_counts": {
                str(key): value
                for key, value in sorted(Counter(tension_targets).items())
            },
            "probability_mean": float(np.mean(tension_probabilities)),
            "probability_std": float(np.std(tension_probabilities)),
            "brier_score": float(
                np.mean(
                    [
                        (probability - target) ** 2
                        for probability, target in zip(
                            tension_probabilities, tension_targets, strict=True
                        )
                    ]
                )
            ),
            "ece_10_equal_width": equal_width_ece(
                tension_probabilities, outcomes, bins=10
            ),
            "binary_accuracy_at_0_5": sum(
                (probability >= 0.5) == outcome
                for probability, outcome in zip(
                    tension_probabilities, outcomes, strict=True
                )
            )
            / len(outcomes),
        }
    return result


def auxiliary_metrics_all_units(
    *, model: GenesisDecoder, arrays: Mapping[str, np.ndarray]
) -> dict[str, Any]:
    """Audit auxiliary heads on every supplied unit without resampling."""

    if model.verifier_head is None or model.tension_head is None:
        raise ValueError("All-unit auxiliary audit requires both frozen heads")
    verifier_targets: list[int] = []
    verifier_predictions: list[int] = []
    verifier_correct_probabilities: list[float] = []
    verifier_probabilities: list[list[float]] = []
    tension_targets: list[float] = []
    tension_probabilities: list[float] = []
    model.eval()
    with torch.no_grad():
        for unit in range(len(arrays["input_ids"])):
            inputs = torch.from_numpy(arrays["input_ids"][unit].astype(np.int64))
            output = model(inputs)
            positions = torch.from_numpy(
                arrays["answer_positions"][unit].astype(np.int64)
            )
            verifier = arrays["verifier_targets"][unit]
            verifier_mask = verifier != -100
            if np.any(verifier_mask):
                rows = torch.from_numpy(np.flatnonzero(verifier_mask).astype(np.int64))
                selected = output.verifier_logits[rows, positions[rows]].softmax(dim=-1)
                targets = torch.from_numpy(verifier[verifier_mask].astype(np.int64))
                verifier_targets.extend(int(value) for value in targets)
                verifier_predictions.extend(int(value) for value in selected.argmax(dim=-1))
                verifier_probabilities.extend(
                    [float(value) for value in row] for row in selected
                )
                verifier_correct_probabilities.extend(
                    float(selected[index, target])
                    for index, target in enumerate(targets)
                )
            tension = arrays["tension_targets"][unit]
            tension_mask = np.isfinite(tension)
            if np.any(tension_mask):
                rows = torch.from_numpy(np.flatnonzero(tension_mask).astype(np.int64))
                selected = output.tension_logits[rows, positions[rows]].sigmoid()
                tension_targets.extend(float(value) for value in tension[tension_mask])
                tension_probabilities.extend(float(value) for value in selected)
    if not verifier_targets or not tension_targets:
        raise ValueError("All-unit auxiliary audit has no eligible labels")
    verifier_array = np.asarray(verifier_probabilities)
    verifier_accuracy = sum(
        target == prediction
        for target, prediction in zip(
            verifier_targets, verifier_predictions, strict=True
        )
    ) / len(verifier_targets)
    recalls = {}
    for target_class in range(3):
        selected = [
            index
            for index, target in enumerate(verifier_targets)
            if target == target_class
        ]
        recalls[str(target_class)] = (
            sum(verifier_predictions[index] == target_class for index in selected)
            / len(selected)
            if selected
            else None
        )
    tension_outcomes = [bool(value) for value in tension_targets]
    return {
        "schema_version": "tslm.auxiliary_all_unit_metrics.v1",
        "units": int(len(arrays["input_ids"])),
        "verifier_head": {
            "eligible": len(verifier_targets),
            "accuracy": verifier_accuracy,
            "recall_by_class": recalls,
            "target_counts": {
                str(key): value
                for key, value in sorted(Counter(verifier_targets).items())
            },
            "prediction_counts": {
                str(key): value
                for key, value in sorted(Counter(verifier_predictions).items())
            },
            "confusion_matrix_rows_target_columns_prediction": confusion_matrix(
                verifier_targets, verifier_predictions, 3
            ),
            "correct_class_probability_std": float(
                np.std(verifier_correct_probabilities)
            ),
            "probability_std_by_predicted_class": [
                float(value) for value in verifier_array.std(axis=0)
            ],
        },
        "tension_head": {
            "eligible": len(tension_targets),
            "target_counts": {
                str(key): value
                for key, value in sorted(Counter(tension_targets).items())
            },
            "probability_mean": float(np.mean(tension_probabilities)),
            "probability_std": float(np.std(tension_probabilities)),
            "brier_score": float(
                np.mean(
                    [
                        (probability - target) ** 2
                        for probability, target in zip(
                            tension_probabilities, tension_targets, strict=True
                        )
                    ]
                )
            ),
            "ece_10_equal_width": equal_width_ece(
                tension_probabilities, tension_outcomes, bins=10
            ),
            "binary_accuracy_at_0_5": sum(
                (probability >= 0.5) == outcome
                for probability, outcome in zip(
                    tension_probabilities, tension_outcomes, strict=True
                )
            )
            / len(tension_outcomes),
        },
    }


@dataclass(frozen=True)
class GenesisCase:
    semantic_task_id: str
    family: str
    transformation: str
    palette: str
    intervention: str
    prompt: str
    expected_answer: str


def select_cases(
    *,
    tasks: Iterable[Mapping[str, Any]],
    split: str,
    per_family: Mapping[str, int],
) -> list[GenesisCase]:
    selected: list[GenesisCase] = []
    task_list = list(tasks)
    for family, wanted in per_family.items():
        candidates = sorted(
            (
                task
                for task in task_list
                if task["split"] == split and task["semantic_family"] == family
            ),
            key=lambda task: hashlib_sha(task["semantic_task_id"]),
        )
        if len(candidates) < wanted:
            raise ValueError(f"Not enough {split} tasks for {family}: {len(candidates)}")
        for task in candidates[:wanted]:
            world = task["semantic"]
            expected = task["expected_answer"]
            proposal = wrong_answer(world, expected)
            for transformation, palette in (
                ("canonical", "identity"),
                ("lexical_contrast", "palette_a"),
                ("structural_contrast", "palette_b"),
                ("adjudicator", "generated_palette_holdout_v1"),
            ):
                selected.append(
                    GenesisCase(
                        semantic_task_id=task["semantic_task_id"],
                        family=family,
                        transformation=transformation,
                        palette=palette,
                        intervention="direct",
                        prompt=render_world(
                            world,
                            transformation=transformation,
                            palette=palette,
                            proposal=(proposal if transformation == "adjudicator" else None),
                            intervention="direct",
                        ),
                        expected_answer=expected,
                    )
                )
            selected.append(
                GenesisCase(
                    semantic_task_id=task["semantic_task_id"],
                    family=family,
                    transformation="canonical",
                    palette="identity",
                    intervention="cheap_decomposition",
                    prompt=render_world(
                        world,
                        transformation="canonical",
                        palette="identity",
                        decomposition=list(task["trace"]),
                        intervention="cheap_decomposition",
                    ),
                    expected_answer=expected,
                )
            )
    return selected


def hashlib_sha(value: str) -> str:
    return __import__("hashlib").sha256(value.encode("utf-8")).hexdigest()


def tolerant_answer(response: str) -> str | None:
    try:
        parsed = json.loads(response)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("answer"), (str, int, bool)):
        value = parsed["answer"]
        if isinstance(value, bool):
            return str(value).lower()
        return str(value)
    match = re.search(r'["\']?answer["\']?\s*[:=]\s*["\']([^"\'\n}]+)', response)
    if match:
        return match.group(1).strip()
    return None


def token_position_accuracy(expected: str, observed: str | None, backend: Tokenizer) -> float:
    expected_ids = backend.encode(expected).ids
    observed_ids = backend.encode(observed).ids if observed is not None else []
    denominator = max(len(expected_ids), len(observed_ids), 1)
    matches = sum(
        left == right for left, right in zip(expected_ids, observed_ids, strict=False)
    )
    return matches / denominator


def answer_components(family: str, answer: str | None) -> dict[str, str]:
    if answer is None:
        return {}
    if family == "finite_constraint":
        try:
            return dict(item.split("=", 1) for item in answer.split(","))
        except ValueError:
            return {}
    return {"answer": answer}


@torch.no_grad()
def generate_case(
    *,
    model: GenesisDecoder,
    backend: Tokenizer,
    case: GenesisCase,
    maximum_new_tokens: int,
) -> dict[str, Any]:
    prefix = f"[BOS] {' '.join(case.prompt.split())} [SEP]"
    prompt_ids = backend.encode(prefix).ids
    if len(prompt_ids) > model.config.context_length:
        raise ValueError(
            f"Evaluation prompt exceeds context: {case.semantic_task_id}/"
            f"{case.transformation} ({len(prompt_ids)})"
        )
    eos = backend.token_to_id("[EOS]")
    working = list(prompt_ids)
    generated: list[int] = []
    token_probabilities: list[float] = []
    model.eval()
    started = time.perf_counter()
    for _ in range(maximum_new_tokens):
        input_ids = torch.tensor(
            [working[-model.config.context_length :]], dtype=torch.long
        )
        output = model(input_ids)
        probabilities = output.logits[0, -1].softmax(dim=-1)
        token = int(torch.argmax(probabilities))
        token_probabilities.append(float(probabilities[token]))
        if token == eos:
            break
        generated.append(token)
        working.append(token)
    latency = time.perf_counter() - started
    response = backend.decode(generated, skip_special_tokens=True).strip()
    strict = parse_strict_response(response)
    tolerant = tolerant_answer(response)
    strict_answer_correct = strict is not None and strict["answer"] == case.expected_answer
    exact_correct = (
        strict_answer_correct and strict is not None and strict["support"] == "accept"
    )
    expected_components = answer_components(case.family, case.expected_answer)
    observed_components = answer_components(case.family, tolerant)
    component_total = len(expected_components)
    component_correct = sum(
        observed_components.get(key) == value for key, value in expected_components.items()
    )
    confidence = (
        math.exp(
            sum(math.log(max(probability, 1e-12)) for probability in token_probabilities)
            / len(token_probabilities)
        )
        if token_probabilities
        else 0.0
    )
    return {
        "schema_version": "tslm.genesis_evaluation_record.v1",
        "semantic_task_id": case.semantic_task_id,
        "family": case.family,
        "transformation": case.transformation,
        "palette": case.palette,
        "intervention": case.intervention,
        "expected_answer": case.expected_answer,
        "response": response,
        "strict_schema_valid": strict is not None,
        "tolerant_parser_version": TOLERANT_PARSER_VERSION,
        "tolerant_answer": tolerant,
        "answer_correct_tolerant": tolerant == case.expected_answer,
        "strict_answer_correct": strict_answer_correct,
        "accepted": strict is not None and strict["support"] == "accept",
        "exact_verifier_correct": exact_correct,
        "token_answer_accuracy": token_position_accuracy(
            case.expected_answer, tolerant, backend
        ),
        "component_correct": component_correct,
        "component_total": component_total,
        "generation_confidence_geometric_mean": confidence,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated),
        "sampled_tokens_including_eos": len(token_probabilities),
        "latency_seconds": latency,
    }


def summarize_generation(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("Generation summary needs records")
    exact = [bool(record["exact_verifier_correct"]) for record in records]
    confidences = [
        float(record["generation_confidence_geometric_mean"]) for record in records
    ]
    incorrect = [record for record in records if not record["strict_answer_correct"]]
    false_accepts = sum(bool(record["accepted"]) for record in incorrect)
    direct_by_task: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    decomposition_by_task: dict[str, Mapping[str, Any]] = {}
    for record in records:
        if record["intervention"] == "cheap_decomposition":
            decomposition_by_task[record["semantic_task_id"]] = record
        else:
            direct_by_task[record["semantic_task_id"]][record["transformation"]] = record
    flips: list[bool] = []
    repairs = repair_denominator = regressions = regression_denominator = 0
    per_task: dict[str, Any] = {}
    for task_id, transformations in direct_by_task.items():
        lawful = [
            transformations[name]
            for name in (
                "canonical",
                "lexical_contrast",
                "structural_contrast",
                "adjudicator",
            )
        ]
        outcomes = [bool(record["exact_verifier_correct"]) for record in lawful]
        flip = any(outcome != outcomes[0] for outcome in outcomes[1:])
        flips.append(flip)
        direct = transformations["canonical"]
        decomposition = decomposition_by_task[task_id]
        if not direct["exact_verifier_correct"]:
            repair_denominator += 1
            repairs += int(bool(decomposition["exact_verifier_correct"]))
        if direct["exact_verifier_correct"]:
            regression_denominator += 1
            regressions += int(not bool(decomposition["exact_verifier_correct"]))
        per_task[task_id] = {
            "family": direct["family"],
            "orbit_flip": flip,
            "direct_correct": bool(direct["exact_verifier_correct"]),
            "decomposition_correct": bool(decomposition["exact_verifier_correct"]),
            "transformation_correctness": {
                name: bool(value["exact_verifier_correct"])
                for name, value in sorted(transformations.items())
            },
        }
    sampled_tokens = sum(int(record["sampled_tokens_including_eos"]) for record in records)
    latency = sum(float(record["latency_seconds"]) for record in records)
    return {
        "cases": len(records),
        "semantic_tasks": len(direct_by_task),
        "semantic_response_validity": sum(record["strict_schema_valid"] for record in records) / len(records),
        "token_level_answer_accuracy": sum(float(record["token_answer_accuracy"]) for record in records) / len(records),
        "component_level_verifier_accuracy": sum(int(record["component_correct"]) for record in records)
        / sum(int(record["component_total"]) for record in records),
        "full_exact_verifier_accuracy": sum(exact) / len(exact),
        "false_accept_rate": false_accepts / len(incorrect) if incorrect else 0.0,
        "false_accept_numerator": false_accepts,
        "false_accept_denominator": len(incorrect),
        "orbit_correctness_flip_rate": sum(flips) / len(flips),
        "orbit_stability": 1.0 - sum(flips) / len(flips),
        "decomposition_repair_rate": repairs / repair_denominator if repair_denominator else 0.0,
        "decomposition_repair_numerator": repairs,
        "decomposition_repair_denominator": repair_denominator,
        "decomposition_regression_rate": regressions / regression_denominator if regression_denominator else 0.0,
        "decomposition_regression_numerator": regressions,
        "decomposition_regression_denominator": regression_denominator,
        "brier_score": sum(
            (confidence - float(outcome)) ** 2
            for confidence, outcome in zip(confidences, exact, strict=True)
        )
        / len(exact),
        "ece_10_equal_width": equal_width_ece(confidences, exact, bins=10),
        "inference_sampled_tokens_per_second": sampled_tokens / latency if latency else 0.0,
        "sampled_tokens": sampled_tokens,
        "latency_seconds": latency,
        "by_family": {
            family: {
                "cases": len(family_records),
                "exact_accuracy": sum(record["exact_verifier_correct"] for record in family_records) / len(family_records),
                "schema_validity": sum(record["strict_schema_valid"] for record in family_records) / len(family_records),
            }
            for family, family_records in sorted(
                (
                    (family, [record for record in records if record["family"] == family])
                    for family in sorted({record["family"] for record in records})
                )
            )
        },
        "by_transformation": {
            transformation: {
                "cases": len(transformation_records),
                "exact_accuracy": sum(record["exact_verifier_correct"] for record in transformation_records) / len(transformation_records),
                "schema_validity": sum(record["strict_schema_valid"] for record in transformation_records) / len(transformation_records),
            }
            for transformation, transformation_records in sorted(
                (
                    (
                        transformation,
                        [record for record in records if record["transformation"] == transformation],
                    )
                    for transformation in sorted({record["transformation"] for record in records})
                )
            )
        },
        "per_task": per_task,
    }


def write_evaluation_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(
        b"".join(canonical_json_bytes(dict(record)) for record in records)
    )
