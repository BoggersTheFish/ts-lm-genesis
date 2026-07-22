"""Hash-verified corpus scheduling and executable Genesis experiment primitives."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .config import read_json, sha256_file
from .corpus_units import DOMAIN_ORDER, load_units
from .objectives import ObjectiveBatch


DEFAULT_DOMAIN_CYCLE = (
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


def verify_release_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    lock_path = manifest_path.with_suffix(".sha256")
    fields = lock_path.read_text(encoding="utf-8").split()
    if not fields or fields[0] != sha256_file(manifest_path):
        raise RuntimeError("Corpus manifest SHA lock does not match")
    manifest = read_json(manifest_path)
    if (
        manifest.get("manifest_revision") != 1
        or manifest.get("release_state") != "audited_frozen"
        or not manifest.get("audit", {}).get("passed")
    ):
        raise RuntimeError("Corpus release is not audited/frozen")
    for artifact in manifest["artifacts"]:
        artifact_path = Path(artifact["path"])
        if (
            not artifact_path.is_file()
            or artifact_path.stat().st_size != artifact["bytes"]
            or sha256_file(artifact_path) != artifact["sha256"]
        ):
            raise RuntimeError(f"Corpus artifact hash mismatch: {artifact_path}")
    return manifest


class FrozenUnitDataset:
    """Memory-backed full-step units with a stateless paired-seed sampler."""

    def __init__(
        self,
        *,
        manifest_path: str | Path,
        expected_manifest_sha256: str,
        expected_units_sha256: str,
        expected_tokenizer_sha256: str,
        domain_cycle: Sequence[str] = DEFAULT_DOMAIN_CYCLE,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if sha256_file(self.manifest_path) != expected_manifest_sha256:
            raise RuntimeError("Experiment/corpus manifest hash mismatch")
        self.manifest = verify_release_manifest(self.manifest_path)
        units_record = self.manifest["tokenized_units"]
        tokenizer_record = self.manifest["tokenizer"]
        if units_record["sha256"] != expected_units_sha256:
            raise RuntimeError("Experiment/corpus unit hash mismatch")
        if tokenizer_record["sha256"] != expected_tokenizer_sha256:
            raise RuntimeError("Experiment/corpus tokenizer hash mismatch")
        self.units_path = Path(units_record["path"])
        if sha256_file(self.units_path) != expected_units_sha256:
            raise RuntimeError("Tokenized unit file hash mismatch")
        self.arrays = load_units(self.units_path)
        self.domain_cycle = tuple(domain_cycle)
        if len(self.domain_cycle) != 20 or set(self.domain_cycle) != set(DOMAIN_ORDER):
            raise ValueError("Experiment domain cycle must cover the frozen 20 slots")
        registered = self.manifest["tokenized_units"]["domain_unit_counts"]
        observed_cycle = Counter(self.domain_cycle)
        expected_cycle = {
            "general_english_natural": 8,
            "code": 3,
            "mathematics": 3,
            "tslc": 2,
            "exodus_orbit_worlds": 4,
        }
        if dict(observed_cycle) != expected_cycle:
            raise ValueError("Domain cycle differs from frozen mixture")
        self.domain_indices = {
            domain: np.flatnonzero(self.arrays["domain_ids"] == DOMAIN_ORDER.index(domain))
            for domain in DOMAIN_ORDER
        }
        for domain, indices in self.domain_indices.items():
            if len(indices) != int(registered[domain]):
                raise RuntimeError(f"Domain unit count differs for {domain}")
        self._permutation_cache: dict[tuple[int, str, int], np.ndarray] = {}

    @property
    def tokens_per_step(self) -> int:
        return int(np.prod(self.arrays["input_ids"].shape[1:]))

    def _occurrence(self, step: int, domain: str) -> int:
        cycles, slot = divmod(step, len(self.domain_cycle))
        return cycles * self.domain_cycle.count(domain) + sum(
            item == domain for item in self.domain_cycle[:slot]
        )

    def _permutation(self, seed: int, domain: str, epoch: int) -> np.ndarray:
        key = (seed, domain, epoch)
        cached = self._permutation_cache.get(key)
        if cached is None:
            material = (
                f"genesis-domain-permutation-v1:{seed}:{domain}:{epoch}:"
                f"{self.manifest['tokenized_units']['sha256']}"
            ).encode("utf-8")
            derived = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
            cached = self.domain_indices[domain].copy()
            np.random.default_rng(derived).shuffle(cached)
            self._permutation_cache[key] = cached
        return cached

    def unit_index(self, step: int, seed: int) -> int:
        if step < 0:
            raise ValueError("Step cannot be negative")
        domain = self.domain_cycle[step % len(self.domain_cycle)]
        occurrence = self._occurrence(step, domain)
        size = len(self.domain_indices[domain])
        epoch, offset = divmod(occurrence, size)
        return int(self._permutation(seed, domain, epoch)[offset])

    def order_sha256(self, *, seed: int, steps: int) -> str:
        values = np.asarray(
            [self.unit_index(step, seed) for step in range(steps)], dtype=np.int32
        )
        return hashlib.sha256(values.tobytes()).hexdigest()

    def batch(self, *, step: int, seed: int) -> tuple[torch.Tensor, ObjectiveBatch, dict[str, Any]]:
        index = self.unit_index(step, seed)
        inputs = torch.from_numpy(self.arrays["input_ids"][index].astype(np.int64))
        labels = torch.from_numpy(self.arrays["labels"][index].astype(np.int64))
        positions = torch.from_numpy(
            self.arrays["answer_positions"][index].astype(np.int64)
        )
        verifier = torch.from_numpy(
            self.arrays["verifier_targets"][index].astype(np.int64)
        )
        tension = torch.from_numpy(
            self.arrays["tension_targets"][index].astype(np.float32)
        )

        def pair(name: str) -> torch.Tensor | None:
            values = self.arrays[name][index]
            if np.any(values < 0):
                return None
            return torch.from_numpy(values.astype(np.int64))[None]

        batch = ObjectiveBatch(
            labels=labels,
            answer_positions=positions,
            verifier_targets=verifier,
            tension_targets=tension,
            orbit_pairs=pair("orbit_pairs"),
            decomposition_pairs=pair("decomposition_pairs"),
        )
        return inputs, batch, {
            "unit_index": index,
            "domain": DOMAIN_ORDER[int(self.arrays["domain_ids"][index])],
            "record_indices": [
                int(value) for value in self.arrays["record_indices"][index]
            ],
        }


def learning_rate_for_step(
    *,
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak: float,
    minimum: float,
) -> float:
    if not 0 <= step < total_steps:
        raise ValueError("Schedule step is outside the training run")
    if warmup_steps < 1 or warmup_steps >= total_steps:
        raise ValueError("Warmup must be within the training run")
    completed = step + 1
    if completed <= warmup_steps:
        return peak * completed / warmup_steps
    progress = (completed - warmup_steps) / (total_steps - warmup_steps)
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * progress))


def learning_rate_schedule_steps(
    training: Mapping[str, Any],
) -> int:
    """Return the frozen LR-schedule horizon."""

    run_steps = int(training["optimizer_steps"])
    schedule_steps = int(
        training.get("learning_rate_schedule_total_steps", run_steps)
    )

    if run_steps < 1:
        raise ValueError("Optimizer-step count must be positive")
    if schedule_steps < run_steps:
        raise ValueError(
            "Learning-rate schedule horizon cannot be shorter than the run"
        )

    return schedule_steps


def set_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def data_order_receipt(
    dataset: FrozenUnitDataset, *, seed: int, steps: int
) -> dict[str, Any]:
    domains = Counter(
        dataset.domain_cycle[step % len(dataset.domain_cycle)] for step in range(steps)
    )
    return {
        "schema_version": "tslm.data_order.v1",
        "seed": seed,
        "steps": steps,
        "tokens_per_step": dataset.tokens_per_step,
        "tokens": steps * dataset.tokens_per_step,
        "unit_index_sequence_sha256": dataset.order_sha256(seed=seed, steps=steps),
        "domain_steps": dict(sorted(domains.items())),
        "domain_cycle": list(dataset.domain_cycle),
        "sampler": "stateless_sha256_seeded_domain_epoch_permutation_v1",
    }


def checkpoint_manifest_path(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    return path.with_suffix(path.suffix + ".manifest.json")


def write_jsonl_line(handle: Any, value: Mapping[str, Any]) -> None:
    handle.write(json.dumps(dict(value), sort_keys=True, separators=(",", ":")) + "\n")
    handle.flush()
