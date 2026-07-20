"""Verifier-grounded objective components for the matched Genesis decoder."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch
from torch import Tensor
from torch.nn import functional as F

from .config import ObjectiveConfig
from .model import DecoderOutput


@dataclass(frozen=True)
class ObjectiveBatch:
    """Labels and verified relationships for one model batch.

    Pair tensors have shape ``[pairs, 4]`` and contain
    ``[left_batch, left_position, right_batch, right_position]``.
    """

    labels: Tensor
    answer_positions: Tensor
    verifier_targets: Tensor | None = None
    tension_targets: Tensor | None = None
    orbit_pairs: Tensor | None = None
    decomposition_pairs: Tensor | None = None

    def to(self, device: torch.device | str) -> "ObjectiveBatch":
        return ObjectiveBatch(
            labels=self.labels.to(device),
            answer_positions=self.answer_positions.to(device),
            verifier_targets=(
                self.verifier_targets.to(device)
                if self.verifier_targets is not None
                else None
            ),
            tension_targets=(
                self.tension_targets.to(device)
                if self.tension_targets is not None
                else None
            ),
            orbit_pairs=(self.orbit_pairs.to(device) if self.orbit_pairs is not None else None),
            decomposition_pairs=(
                self.decomposition_pairs.to(device)
                if self.decomposition_pairs is not None
                else None
            ),
        )


@dataclass
class ObjectiveResult:
    total: Tensor
    components: dict[str, Tensor]
    eligible: dict[str, int]

    def metrics(self) -> dict[str, float | int]:
        return {
            **{name: float(value.detach()) for name, value in self.components.items()},
            **{f"eligible_{name}": count for name, count in self.eligible.items()},
            "total": float(self.total.detach()),
        }


def objective_config(value: Mapping[str, object]) -> ObjectiveConfig:
    """Extract numerical weights from a richer preregistration mapping."""

    names = ObjectiveConfig.__dataclass_fields__
    return ObjectiveConfig.from_mapping({name: value[name] for name in names})


def _zero(reference: Tensor) -> Tensor:
    return reference.sum() * 0.0


def _selected(sequence: Tensor, positions: Tensor) -> Tensor:
    if positions.ndim != 1 or positions.shape[0] != sequence.shape[0]:
        raise ValueError("answer_positions must contain one position per batch row")
    if torch.any(positions < 0) or torch.any(positions >= sequence.shape[1]):
        raise ValueError("answer position is outside the model sequence")
    rows = torch.arange(sequence.shape[0], device=sequence.device)
    return sequence[rows, positions]


def _selected_eligible(
    sequence: Tensor, positions: Tensor, eligible: Tensor
) -> Tensor:
    if eligible.ndim != 1 or eligible.shape[0] != sequence.shape[0]:
        raise ValueError("eligible mask must contain one value per batch row")
    if eligible.dtype != torch.bool:
        raise ValueError("eligible mask must be Boolean")
    if not torch.any(eligible):
        return sequence[:0, 0]
    selected_positions = positions[eligible]
    if torch.any(selected_positions < 0) or torch.any(
        selected_positions >= sequence.shape[1]
    ):
        raise ValueError("eligible answer position is outside the model sequence")
    rows = torch.arange(sequence.shape[0], device=sequence.device)[eligible]
    return sequence[rows, selected_positions]


def symmetric_js_from_pairs(logits: Tensor, pairs: Tensor | None) -> tuple[Tensor, int]:
    if pairs is None or pairs.numel() == 0:
        return _zero(logits), 0
    if pairs.ndim != 2 or pairs.shape[1] != 4:
        raise ValueError("pair tensor must have shape [pairs, 4]")
    pairs = pairs.long()
    left = logits[pairs[:, 0], pairs[:, 1]].float()
    right = logits[pairs[:, 2], pairs[:, 3]].float()
    log_left = F.log_softmax(left, dim=-1)
    log_right = F.log_softmax(right, dim=-1)
    log_middle = torch.logaddexp(log_left, log_right) - math.log(2.0)
    left_probability = log_left.exp()
    right_probability = log_right.exp()
    divergence = 0.5 * (
        (left_probability * (log_left - log_middle)).sum(dim=-1)
        + (right_probability * (log_right - log_middle)).sum(dim=-1)
    )
    return divergence.mean(), int(pairs.shape[0])


def compute_objective(
    output: DecoderOutput,
    batch: ObjectiveBatch,
    config: ObjectiveConfig,
) -> ObjectiveResult:
    logits = output.logits
    labels = batch.labels
    if labels.shape != logits.shape[:2]:
        raise ValueError("labels must match logits batch/sequence dimensions")
    eligible_tokens = int((labels != -100).sum())
    if eligible_tokens == 0:
        raise ValueError("next-token loss needs at least one eligible label")
    next_token = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100
    )
    orbit, orbit_count = symmetric_js_from_pairs(logits, batch.orbit_pairs)
    decomposition, decomposition_count = symmetric_js_from_pairs(
        logits, batch.decomposition_pairs
    )

    verifier = _zero(logits)
    verifier_count = 0
    if config.verifier_weight:
        if output.verifier_logits is None or batch.verifier_targets is None:
            raise ValueError("verifier objective requires head and exact targets")
        eligible = batch.verifier_targets != -100
        selected = _selected_eligible(
            output.verifier_logits, batch.answer_positions, eligible
        )
        if torch.any(eligible):
            verifier = F.cross_entropy(
                selected, batch.verifier_targets[eligible].long()
            )
            verifier_count = int(eligible.sum())

    tension = _zero(logits)
    tension_count = 0
    if config.tension_weight:
        if output.tension_logits is None or batch.tension_targets is None:
            raise ValueError("tension objective requires head and exact targets")
        eligible = torch.isfinite(batch.tension_targets)
        selected = _selected_eligible(
            output.tension_logits, batch.answer_positions, eligible
        )
        if torch.any(eligible):
            tension = F.binary_cross_entropy_with_logits(
                selected.float(), batch.tension_targets[eligible].float()
            )
            tension_count = int(eligible.sum())

    components = {
        "next_token": next_token,
        "orbit": orbit,
        "verifier": verifier,
        "tension": tension,
        "decomposition": decomposition,
    }
    total = (
        config.next_token_weight * next_token
        + config.orbit_weight * orbit
        + config.verifier_weight * verifier
        + config.tension_weight * tension
        + config.decomposition_weight * decomposition
    )
    return ObjectiveResult(
        total=total,
        components=components,
        eligible={
            "next_token": eligible_tokens,
            "orbit": orbit_count,
            "verifier": verifier_count,
            "tension": tension_count,
            "decomposition": decomposition_count,
        },
    )
