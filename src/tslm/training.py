"""Deterministic training and exact checkpoint/resume primitives."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor

from .config import ObjectiveConfig, sha256_file
from .model import GenesisDecoder
from .objectives import ObjectiveBatch, compute_objective


def configure_determinism(
    *, seed: int, threads: int = 4, interop_threads: int = 1
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(interop_threads)
    except RuntimeError:
        if torch.get_num_interop_threads() != interop_threads:
            raise
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.deterministic = True
    return {
        "seed": seed,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def optimizer_from_mapping(
    model: GenesisDecoder, config: Mapping[str, Any]
) -> torch.optim.Optimizer:
    if config.get("name", "AdamW") != "AdamW":
        raise ValueError("Genesis currently supports AdamW only")
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        betas=tuple(float(value) for value in config.get("betas", (0.9, 0.95))),
        eps=float(config.get("epsilon", 1e-8)),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )


def training_step(
    *,
    model: GenesisDecoder,
    optimizer: torch.optim.Optimizer,
    input_ids: Tensor,
    objective_batch: ObjectiveBatch,
    objective_config: ObjectiveConfig,
    gradient_clip_norm: float | None,
) -> dict[str, float | int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    output = model(input_ids)
    result = compute_objective(output, objective_batch, objective_config)
    result.total.backward()
    auxiliary_gradient_norms: dict[str, float] = {}
    for scope, module in (
        ("verifier_head", model.verifier_head),
        ("tension_head", model.tension_head),
    ):
        if module is None:
            continue
        squared = sum(
            float(parameter.grad.detach().float().square().sum())
            for parameter in module.parameters()
            if parameter.grad is not None
        )
        metrics_name = f"gradient_norm_{scope}"
        auxiliary_gradient_norms[metrics_name] = squared**0.5
    gradient_norm = None
    if gradient_clip_norm is not None:
        gradient_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        )
    optimizer.step()
    metrics = result.metrics()
    metrics.update(auxiliary_gradient_norms)
    if gradient_norm is not None:
        metrics["gradient_norm_before_clip"] = gradient_norm
    metrics["learning_rate"] = float(optimizer.param_groups[0]["lr"])
    return metrics


@torch.no_grad()
def objective_metrics(
    *,
    model: GenesisDecoder,
    input_ids: Tensor,
    objective_batch: ObjectiveBatch,
    objective_config: ObjectiveConfig,
) -> dict[str, float | int]:
    model.eval()
    return compute_objective(
        model(input_ids), objective_batch, objective_config
    ).metrics()


def train_fixed_steps(
    *,
    model: GenesisDecoder,
    optimizer: torch.optim.Optimizer,
    input_ids: Tensor,
    objective_batch: ObjectiveBatch,
    objective_config: ObjectiveConfig,
    start_step: int,
    end_step: int,
    gradient_clip_norm: float | None,
) -> list[dict[str, Any]]:
    if end_step < start_step:
        raise ValueError("end_step precedes start_step")
    history: list[dict[str, Any]] = []
    for step in range(start_step, end_step):
        started = time.perf_counter()
        metrics = training_step(
            model=model,
            optimizer=optimizer,
            input_ids=input_ids,
            objective_batch=objective_batch,
            objective_config=objective_config,
            gradient_clip_norm=gradient_clip_norm,
        )
        history.append(
            {"step": step + 1, "wall_seconds": time.perf_counter() - started, **metrics}
        )
    return history


def _tensor_record(tensor: Tensor) -> dict[str, Any]:
    contiguous = tensor.detach().cpu().contiguous()
    raw = contiguous.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _canonical_state(value: Any) -> Any:
    if isinstance(value, Tensor):
        return {"tensor": _tensor_record(value)}
    if isinstance(value, dict):
        return {
            str(key): _canonical_state(child)
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_state(child) for child in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def state_hash(model: GenesisDecoder, optimizer: torch.optim.Optimizer | None = None) -> str:
    state: dict[str, Any] = {"model": _canonical_state(model.state_dict())}
    if optimizer is not None:
        state["optimizer"] = _canonical_state(optimizer.state_dict())
    payload = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def save_checkpoint(
    path: str | Path,
    *,
    model: GenesisDecoder,
    optimizer: torch.optim.Optimizer,
    step: int,
    seed: int,
    config_sha256: str,
    sampler_state: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "tslm.checkpoint.v1",
        "step": step,
        "seed": seed,
        "config_sha256": config_sha256,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": rng_state(),
        "sampler_state": dict(sampler_state),
        "extra": dict(extra or {}),
    }
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=destination.name, suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "step": step,
        "state_sha256": state_hash(model, optimizer),
    }


def load_checkpoint(
    path: str | Path,
    *,
    model: GenesisDecoder,
    optimizer: torch.optim.Optimizer,
    expected_config_sha256: str,
    restore_rng: bool = True,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != "tslm.checkpoint.v1":
        raise ValueError("Unexpected checkpoint schema")
    if payload.get("config_sha256") != expected_config_sha256:
        raise ValueError("Checkpoint/config hash mismatch")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    if restore_rng:
        restore_rng_state(payload["rng"])
    return {
        "step": int(payload["step"]),
        "seed": int(payload["seed"]),
        "sampler_state": dict(payload["sampler_state"]),
        "extra": dict(payload["extra"]),
        "sha256": sha256_file(path),
        "state_sha256": state_hash(model, optimizer),
    }


def assert_exact_training_state(
    first_model: GenesisDecoder,
    first_optimizer: torch.optim.Optimizer,
    second_model: GenesisDecoder,
    second_optimizer: torch.optim.Optimizer,
) -> str:
    first_hash = state_hash(first_model, first_optimizer)
    second_hash = state_hash(second_model, second_optimizer)
    if first_hash != second_hash:
        raise AssertionError(
            f"Training states differ: {first_hash} != {second_hash}"
        )
    return first_hash
