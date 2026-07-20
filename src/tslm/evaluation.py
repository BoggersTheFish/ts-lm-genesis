"""Exact-orbit metrics and the pinned read-only EXODUS evaluation adapter."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping

import torch

from .config import sha256_file
from .model import GenesisDecoder
from .tokenizer import GenesisTokenizer


PINNED_EXODUS_COMMIT = "8c8770dfedab4767fc3145ccf37d212ba969d0ac"
PINNED_EXODUS_TAG = "exodus-phase3-orbit-observer-v1"
PINNED_TASK_PATH = "runs/phase3-orbit-campaign-v1/tasks.jsonl"
PINNED_TASK_SHA256 = "c4da89c5e0c79d7ebad3e398f3cea1257d409a89a3c4d73dadf55497d29f7c89"


@dataclass(frozen=True)
class ExodusCase:
    task: Any
    plan: Any
    family: str
    orbit_group: str
    orbit_slot: str
    intervention: str
    prompt: str
    oracle_response: str


@dataclass(frozen=True)
class EvaluationRecord:
    model_arm: str
    semantic_task_id: str
    family: str
    orbit_slot: str
    intervention: str
    response: str
    schema_valid: bool
    semantic_answer: str | None
    expected_answer: str
    correct: bool
    accepted: bool
    confidence: float
    prompt_tokens: int
    generated_tokens: int
    latency_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


class ExodusAdapter:
    """Read and execute only the exact pinned EXODUS objects."""

    def __init__(self, repository: str | Path) -> None:
        self.repository = Path(repository).resolve()
        head = _git(self.repository, "rev-parse", "HEAD")
        tag = _git(self.repository, "rev-parse", f"{PINNED_EXODUS_TAG}^{{commit}}")
        status = _git(
            self.repository, "status", "--porcelain=v1", "--untracked-files=all"
        )
        task_path = self.repository / PINNED_TASK_PATH
        if head != PINNED_EXODUS_COMMIT or tag != PINNED_EXODUS_COMMIT:
            raise RuntimeError("EXODUS adapter commit/tag pin failed")
        if status:
            raise RuntimeError("EXODUS adapter requires a clean historical snapshot")
        if sha256_file(task_path) != PINNED_TASK_SHA256:
            raise RuntimeError("EXODUS task file hash pin failed")
        source_root = str(self.repository / "src")
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        self.rendering = importlib.import_module("exodus.orbit.rendering")
        self.transformations = importlib.import_module("exodus.orbit.transformations")
        self.types = importlib.import_module("exodus.orbit.types")
        self.tasks_module = importlib.import_module("exodus.orbit.tasks")
        self.tasks = [
            self.types.SemanticTask.from_dict(json.loads(line))
            for line in task_path.read_text(encoding="utf-8").splitlines()
        ]
        self.snapshot = {
            "repository": "BoggersTheFish/ts-exodus",
            "path": str(self.repository),
            "tag": PINNED_EXODUS_TAG,
            "commit": head,
            "task_path": PINNED_TASK_PATH,
            "task_sha256": PINNED_TASK_SHA256,
            "clean": not status,
        }
        self.verify_oracles()

    def select_tasks(self, per_family: int, *, offset: int = 0) -> list[Any]:
        selected: list[Any] = []
        for family in self.types.FAMILIES:
            candidates = [task for task in self.tasks if task.family == family]
            if offset + per_family > len(candidates):
                raise ValueError("EXODUS selection exceeds family task count")
            selected.extend(candidates[offset : offset + per_family])
        return selected

    def case(
        self, task: Any, orbit_slot: str, intervention: str = "full"
    ) -> ExodusCase:
        plan = self.transformations.build_surface_plan(task, orbit_slot, intervention)
        prompt = (
            f"{self.rendering.SYSTEM_MESSAGE}\n\n"
            f"{self.rendering.render_task(task, plan)}"
        )
        surface = self.rendering.encode_semantic_answer(
            task, plan, task.expected_answer
        )
        oracle = json.dumps({"answer": surface}, sort_keys=True, separators=(",", ":"))
        return ExodusCase(
            task=task,
            plan=plan,
            family=task.family,
            orbit_group=task.task_id,
            orbit_slot=orbit_slot,
            intervention=intervention,
            prompt=prompt,
            oracle_response=oracle,
        )

    def assess(self, case: ExodusCase, response: str) -> dict[str, Any]:
        observation = self.rendering.observe_tolerant_answer(response)
        semantic_answer = self.rendering.decode_observation(
            case.task, case.plan, observation
        )
        return {
            "schema_valid": bool(observation["valid"]),
            "semantic_answer": semantic_answer,
            "expected_answer": case.task.expected_answer,
            "correct": semantic_answer == case.task.expected_answer,
            "envelope": observation["envelope"],
        }

    def wrong_response(self, case: ExodusCase) -> str:
        task = case.task
        expected = task.expected_answer
        if task.family == "boolean_dag":
            wrong = "false" if expected == "true" else "true"
        elif task.family in {"deterministic_fsm", "labelled_graph"}:
            wrong = next(state for state in task.semantic["states"] if state != expected)
        elif task.family == "typed_stack_machine":
            values = expected.split(",")
            values[0] = "false" if values[0] == "true" else "true"
            wrong = ",".join(values)
        elif task.family == "modular_chain":
            wrong = str((int(expected) + 1) % int(task.semantic["modulus"]))
        elif task.family == "finite_constraint":
            assignments = dict(item.split("=", 1) for item in expected.split(","))
            variable = task.semantic["variables"][0]
            domain = [str(value) for value in task.semantic["domain"]]
            assignments[variable] = next(
                value for value in domain if value != assignments[variable]
            )
            wrong = ",".join(
                f"{name}={assignments[name]}" for name in task.semantic["variables"]
            )
        else:  # pragma: no cover - pinned registry makes this unreachable
            raise ValueError(f"Unsupported EXODUS family: {task.family}")
        surface = self.rendering.encode_semantic_answer(task, case.plan, wrong)
        response = json.dumps({"answer": surface}, sort_keys=True, separators=(",", ":"))
        assessment = self.assess(case, response)
        if not assessment["schema_valid"] or assessment["correct"]:
            raise AssertionError("Constructed EXODUS wrong answer is not a valid negative")
        return response

    def verify_oracles(self) -> None:
        for task in self.select_tasks(1):
            for slot in ("canonical", "lexical_contrast", "structural_contrast", "adjudicator"):
                case = self.case(task, slot)
                if not self.assess(case, case.oracle_response)["correct"]:
                    raise RuntimeError("Pinned EXODUS oracle failed its exact verifier")

    def smoke_training_examples(self, task_count: int = 2) -> dict[str, Any]:
        """Create verified positive/negative/decomposition examples for plumbing."""

        tasks = self.tasks[:task_count]
        examples: list[dict[str, Any]] = []
        orbit_pairs: list[list[int]] = []
        decomposition_pairs: list[list[int]] = []
        for task in tasks:
            start = len(examples)
            canonical = self.case(task, "canonical", "full")
            lexical = self.case(task, "lexical_contrast", "full")
            structural = self.case(task, "structural_contrast", "full")
            adjudicator = self.case(task, "adjudicator", "full")
            decomposed = self.case(task, "canonical", "cheap_oracle")
            rows = [
                (canonical, canonical.oracle_response, 0, "canonical_correct"),
                (lexical, lexical.oracle_response, 0, "lexical_correct"),
                (structural, self.wrong_response(structural), 1, "structural_wrong"),
                (adjudicator, "not-json", 2, "schema_invalid"),
                (decomposed, decomposed.oracle_response, 0, "cheap_decomposition_correct"),
            ]
            for case, response, verifier_target, role in rows:
                assessment = self.assess(case, response)
                expected_class = 0 if assessment["correct"] else 2 if not assessment["schema_valid"] else 1
                if expected_class != verifier_target:
                    raise AssertionError("Smoke verifier label is not grounded")
                examples.append(
                    {
                        "text": f"[BOS] {case.prompt} [SEP] {response} [EOS]",
                        "semantic_task_id": task.task_id,
                        "role": role,
                        "verifier_target": verifier_target,
                        "tension_target": 1.0,
                    }
                )
            orbit_pairs.append([start, start + 1])
            decomposition_pairs.append([start, start + 4])
        return {
            "examples": examples,
            "orbit_pairs": orbit_pairs,
            "decomposition_pairs": decomposition_pairs,
            "snapshot": self.snapshot,
        }


def greedy_response(
    *,
    model: GenesisDecoder,
    tokenizer: GenesisTokenizer,
    prompt: str,
    maximum_new_tokens: int,
) -> tuple[str, int, int, float, float]:
    prefix = f"[BOS] {prompt} [SEP]"
    prompt_ids = tokenizer.encode(prefix)
    context = model.config.context_length
    working = prompt_ids[-context:]
    generated: list[int] = []
    eos = tokenizer.backend.token_to_id("[EOS]")
    model.eval()
    started = time.perf_counter()
    confidence = 0.0
    with torch.no_grad():
        for _ in range(maximum_new_tokens):
            input_ids = torch.tensor([working[-context:]], dtype=torch.long)
            output = model(input_ids)
            probabilities = output.logits[0, -1].softmax(dim=-1)
            token = int(torch.argmax(probabilities))
            if not generated:
                confidence = float(probabilities[token])
            if token == eos:
                break
            generated.append(token)
            working.append(token)
    latency = time.perf_counter() - started
    response = tokenizer.backend.decode(generated, skip_special_tokens=True).strip()
    return response, len(prompt_ids), len(generated), latency, confidence


def evaluate_model_on_exodus(
    *,
    model: GenesisDecoder,
    tokenizer: GenesisTokenizer,
    adapter: ExodusAdapter,
    model_arm: str,
    tasks_per_family: int = 1,
    task_offset: int = 16,
    maximum_new_tokens: int = 16,
) -> list[EvaluationRecord]:
    records: list[EvaluationRecord] = []
    for task in adapter.select_tasks(tasks_per_family, offset=task_offset):
        cases = [
            adapter.case(task, "canonical", "full"),
            adapter.case(task, "lexical_contrast", "full"),
            adapter.case(task, "structural_contrast", "full"),
            adapter.case(task, "canonical", "cheap_oracle"),
        ]
        for case in cases:
            response, prompt_tokens, generated_tokens, latency, token_confidence = greedy_response(
                model=model,
                tokenizer=tokenizer,
                prompt=case.prompt,
                maximum_new_tokens=maximum_new_tokens,
            )
            assessment = adapter.assess(case, response)
            # The smoke policy accepts only a parseable response. The formal
            # experiment uses the matched serialized support label instead.
            accepted = bool(assessment["schema_valid"])
            records.append(
                EvaluationRecord(
                    model_arm=model_arm,
                    semantic_task_id=task.task_id,
                    family=task.family,
                    orbit_slot=case.orbit_slot,
                    intervention=case.intervention,
                    response=response,
                    schema_valid=bool(assessment["schema_valid"]),
                    semantic_answer=assessment["semantic_answer"],
                    expected_answer=task.expected_answer,
                    correct=bool(assessment["correct"]),
                    accepted=accepted,
                    confidence=token_confidence,
                    prompt_tokens=prompt_tokens,
                    generated_tokens=generated_tokens,
                    latency_seconds=latency,
                )
            )
    return records


def expected_calibration_error(
    confidences: list[float], outcomes: list[bool], bins: int = 10
) -> float:
    if not confidences:
        return 0.0
    error = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        members = [
            position
            for position, value in enumerate(confidences)
            if lower <= value < upper or (index == bins - 1 and value == 1.0)
        ]
        if not members:
            continue
        confidence = sum(confidences[position] for position in members) / len(members)
        accuracy = sum(outcomes[position] for position in members) / len(members)
        error += len(members) / len(confidences) * abs(confidence - accuracy)
    return error


def evaluation_metrics(records: Iterable[EvaluationRecord]) -> dict[str, Any]:
    values = list(records)
    if not values:
        raise ValueError("evaluation requires at least one record")
    full = [record for record in values if record.intervention == "full"]
    incorrect = [record for record in values if not record.correct]
    accepted = [record for record in values if record.accepted]
    flip_pairs = total_pairs = 0
    for _, group_iterator in itertools.groupby(
        sorted(full, key=lambda item: item.semantic_task_id),
        key=lambda item: item.semantic_task_id,
    ):
        group = list(group_iterator)
        for left, right in itertools.combinations(group, 2):
            total_pairs += 1
            flip_pairs += left.correct != right.correct
    repair = regression = decomposition_pairs = 0
    by_task: dict[str, list[EvaluationRecord]] = {}
    for record in values:
        by_task.setdefault(record.semantic_task_id, []).append(record)
    for group in by_task.values():
        canonical = next(
            (
                record
                for record in group
                if record.intervention == "full" and record.orbit_slot == "canonical"
            ),
            None,
        )
        decomposed = next(
            (record for record in group if record.intervention == "cheap_oracle"), None
        )
        if canonical is None or decomposed is None:
            continue
        decomposition_pairs += 1
        repair += (not canonical.correct) and decomposed.correct
        regression += canonical.correct and (not decomposed.correct)
    confidences = [min(1.0, max(0.0, record.confidence)) for record in values]
    outcomes = [record.correct for record in values]
    generated = sum(record.generated_tokens for record in values)
    elapsed = sum(record.latency_seconds for record in values)
    return {
        "records": len(values),
        "exact_answer_accuracy": sum(record.correct for record in values) / len(values),
        "schema_validity": sum(record.schema_valid for record in values) / len(values),
        "orbit_pairs": total_pairs,
        "orbit_correctness_flips": flip_pairs,
        "orbit_correctness_flip_rate": flip_pairs / total_pairs if total_pairs else 0.0,
        "incorrect_examples": len(incorrect),
        "false_accepts": sum(record.accepted and not record.correct for record in values),
        "false_accept_rate_among_incorrect": (
            sum(record.accepted and not record.correct for record in values) / len(incorrect)
            if incorrect
            else 0.0
        ),
        "false_discovery_rate_among_accepted": (
            sum(record.accepted and not record.correct for record in values) / len(accepted)
            if accepted
            else 0.0
        ),
        "brier_score": sum(
            (confidence - float(outcome)) ** 2
            for confidence, outcome in zip(confidences, outcomes, strict=True)
        )
        / len(values),
        "expected_calibration_error_10_bins": expected_calibration_error(
            confidences, outcomes, 10
        ),
        "decomposition_pairs": decomposition_pairs,
        "decomposition_repairs": repair,
        "decomposition_regressions": regression,
        "decomposition_repair_rate": repair / decomposition_pairs if decomposition_pairs else 0.0,
        "decomposition_regression_rate": regression / decomposition_pairs if decomposition_pairs else 0.0,
        "generated_tokens": generated,
        "inference_seconds": elapsed,
        "generated_tokens_per_second": generated / elapsed if elapsed else 0.0,
    }
