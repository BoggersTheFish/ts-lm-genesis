#!/usr/bin/env python3
"""Run the paired tiny overfit and exact checkpoint-resume plumbing smoke."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping

import torch

from tslm.config import ModelConfig, config_identity, load_frozen_config, sha256_file
from tslm.evaluation import ExodusAdapter
from tslm.model import GenesisDecoder
from tslm.objectives import ObjectiveBatch, objective_config
from tslm.receipts import build_receipt, file_records, write_json_atomic
from tslm.tokenizer import GenesisTokenizer
from tslm.training import (
    assert_exact_training_state,
    configure_determinism,
    load_checkpoint,
    objective_metrics,
    optimizer_from_mapping,
    save_checkpoint,
    state_hash,
    train_fixed_steps,
)


def tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def validate_matched_configs(
    baseline: Mapping[str, Any], objective: Mapping[str, Any]
) -> None:
    for field in ("backend", "tokenizer", "exodus", "data", "training", "evaluation"):
        if baseline[field] != objective[field]:
            raise ValueError(f"Smoke arms differ in controlled field: {field}")
    baseline_model = dict(baseline["model"])
    objective_model = dict(objective["model"])
    if baseline_model.pop("auxiliary_heads") is not False:
        raise ValueError("Baseline unexpectedly has auxiliary heads")
    if objective_model.pop("auxiliary_heads") is not True:
        raise ValueError("TS arm lacks auxiliary heads")
    if baseline_model != objective_model:
        raise ValueError("Smoke model trunks do not match")


def tensorize_examples(
    payload: Mapping[str, Any], tokenizer: GenesisTokenizer, context_length: int
) -> tuple[torch.Tensor, ObjectiveBatch, dict[str, Any]]:
    pad = tokenizer.backend.token_to_id("[PAD]")
    separator = tokenizer.backend.token_to_id("[SEP]")
    if pad is None or separator is None:
        raise ValueError("Smoke tokenizer lacks PAD/SEP special tokens")
    sequences: list[list[int]] = []
    positions: list[int] = []
    for example in payload["examples"]:
        ids = tokenizer.encode(example["text"])[-(context_length + 1) :]
        if separator not in ids[:-1]:
            raise ValueError("Answer separator was truncated from smoke example")
        position = len(ids) - 1 - list(reversed(ids[:-1])).index(separator) - 1
        ids = ids + [pad] * (context_length + 1 - len(ids))
        sequences.append(ids)
        positions.append(position)
    tokens = torch.tensor(sequences, dtype=torch.long)
    input_ids = tokens[:, :-1]
    labels = tokens[:, 1:].clone()
    labels[labels == pad] = -100

    def pairs(name: str) -> torch.Tensor:
        return torch.tensor(
            [
                [left, positions[left], right, positions[right]]
                for left, right in payload[name]
            ],
            dtype=torch.long,
        )

    batch = ObjectiveBatch(
        labels=labels,
        answer_positions=torch.tensor(positions, dtype=torch.long),
        verifier_targets=torch.tensor(
            [example["verifier_target"] for example in payload["examples"]],
            dtype=torch.long,
        ),
        tension_targets=torch.tensor(
            [example["tension_target"] for example in payload["examples"]],
            dtype=torch.float32,
        ),
        orbit_pairs=pairs("orbit_pairs"),
        decomposition_pairs=pairs("decomposition_pairs"),
    )
    provenance = {
        "input_ids_sha256": tensor_sha256(input_ids),
        "labels_sha256": tensor_sha256(labels),
        "answer_positions": positions,
        "semantic_task_ids": [
            example["semantic_task_id"] for example in payload["examples"]
        ],
        "roles": [example["role"] for example in payload["examples"]],
        "orbit_pairs": payload["orbit_pairs"],
        "decomposition_pairs": payload["decomposition_pairs"],
    }
    return input_ids, batch, provenance


def run_arm(
    *,
    experiment: Mapping[str, Any],
    config_path: Path,
    input_ids: torch.Tensor,
    batch: ObjectiveBatch,
    checkpoint_dir: Path,
) -> dict[str, Any]:
    training = experiment["training"]
    seed = int(training["seed"])
    steps = int(training["steps"])
    split_step = int(training["resume_split_step"])
    architecture = ModelConfig.from_mapping(experiment["model"])
    objectives = objective_config(experiment["objectives"])
    config_sha = sha256_file(config_path)

    configure_determinism(
        seed=seed,
        threads=int(experiment["backend"]["torch_threads"]),
        interop_threads=int(experiment["backend"]["torch_interop_threads"]),
    )
    continuous = GenesisDecoder(architecture)
    if continuous.parameter_counts() != experiment["parameter_accounting"]:
        raise RuntimeError("Smoke parameter accounting drifted")
    continuous_optimizer = optimizer_from_mapping(
        continuous, training["optimizer"]
    )
    initial = objective_metrics(
        model=continuous,
        input_ids=input_ids,
        objective_batch=batch,
        objective_config=objectives,
    )
    started = time.perf_counter()
    continuous_history = train_fixed_steps(
        model=continuous,
        optimizer=continuous_optimizer,
        input_ids=input_ids,
        objective_batch=batch,
        objective_config=objectives,
        start_step=0,
        end_step=steps,
        gradient_clip_norm=float(training["gradient_clip_norm"]),
    )
    continuous_seconds = time.perf_counter() - started
    final = objective_metrics(
        model=continuous,
        input_ids=input_ids,
        objective_batch=batch,
        objective_config=objectives,
    )

    configure_determinism(
        seed=seed,
        threads=int(experiment["backend"]["torch_threads"]),
        interop_threads=int(experiment["backend"]["torch_interop_threads"]),
    )
    split_model = GenesisDecoder(architecture)
    split_optimizer = optimizer_from_mapping(split_model, training["optimizer"])
    first_history = train_fixed_steps(
        model=split_model,
        optimizer=split_optimizer,
        input_ids=input_ids,
        objective_batch=batch,
        objective_config=objectives,
        start_step=0,
        end_step=split_step,
        gradient_clip_norm=float(training["gradient_clip_norm"]),
    )
    resume_path = checkpoint_dir / f"{experiment['arm']}_resume_step{split_step}.pt"
    resume_checkpoint = save_checkpoint(
        resume_path,
        model=split_model,
        optimizer=split_optimizer,
        step=split_step,
        seed=seed,
        config_sha256=config_sha,
        sampler_state={"kind": "fixed_full_batch", "batch_index": 0},
        extra={"arm": experiment["arm"]},
    )

    configure_determinism(
        seed=seed + 999,
        threads=int(experiment["backend"]["torch_threads"]),
        interop_threads=int(experiment["backend"]["torch_interop_threads"]),
    )
    resumed = GenesisDecoder(architecture)
    resumed_optimizer = optimizer_from_mapping(resumed, training["optimizer"])
    loaded = load_checkpoint(
        resume_path,
        model=resumed,
        optimizer=resumed_optimizer,
        expected_config_sha256=config_sha,
    )
    second_history = train_fixed_steps(
        model=resumed,
        optimizer=resumed_optimizer,
        input_ids=input_ids,
        objective_batch=batch,
        objective_config=objectives,
        start_step=loaded["step"],
        end_step=steps,
        gradient_clip_norm=float(training["gradient_clip_norm"]),
    )
    exact_state_sha = assert_exact_training_state(
        continuous, continuous_optimizer, resumed, resumed_optimizer
    )
    loss_ratio = float(final["next_token"]) / float(initial["next_token"])
    overfit_passed = loss_ratio <= float(
        training["overfit_next_token_loss_ratio_maximum"]
    )
    if not overfit_passed:
        raise RuntimeError(
            f"Deliberate overfit gate failed for {experiment['arm']}: {loss_ratio}"
        )
    final_path = checkpoint_dir / f"{experiment['arm']}_final.pt"
    final_checkpoint = save_checkpoint(
        final_path,
        model=continuous,
        optimizer=continuous_optimizer,
        step=steps,
        seed=seed,
        config_sha256=config_sha,
        sampler_state={"kind": "fixed_full_batch", "batch_index": 0},
        extra={"arm": experiment["arm"], "plumbing_only": True},
    )
    tokens_per_path = steps * input_ids.numel()
    return {
        "arm": experiment["arm"],
        "config_path": str(config_path),
        "config_sha256": config_sha,
        "parameters": continuous.parameter_counts(),
        "initial_metrics": initial,
        "final_metrics": final,
        "next_token_loss_ratio": loss_ratio,
        "overfit_gate_passed": overfit_passed,
        "continuous_training_seconds": continuous_seconds,
        "continuous_tokens": tokens_per_path,
        "continuous_tokens_per_second": tokens_per_path / continuous_seconds,
        "history": continuous_history,
        "resume_history": [*first_history, *second_history],
        "resume_checkpoint": resume_checkpoint,
        "loaded_checkpoint": loaded,
        "resume_exact_state_sha256": exact_state_sha,
        "resume_exact_passed": True,
        "final_checkpoint": final_checkpoint,
        "final_state_sha256": state_hash(continuous, continuous_optimizer),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/smoke_baseline.json"))
    parser.add_argument("--ts-config", type=Path, default=Path("configs/smoke_ts_objective.json"))
    parser.add_argument("--exodus-root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/smoke"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/smoke/training_results.json"))
    parser.add_argument("--receipt", type=Path, default=Path("artifacts/smoke/training_receipt.json"))
    arguments = parser.parse_args()
    baseline = load_frozen_config(arguments.baseline_config)
    objective = load_frozen_config(arguments.ts_config)
    validate_matched_configs(baseline, objective)
    adapter = ExodusAdapter(arguments.exodus_root)
    examples = adapter.smoke_training_examples(
        int(baseline["data"]["exodus_semantic_tasks"])
    )
    tokenizer = GenesisTokenizer(
        baseline["tokenizer"]["path"], baseline["tokenizer"]["sha256"]
    )
    input_ids, batch, data_provenance = tensorize_examples(
        examples, tokenizer, int(baseline["model"]["context_length"])
    )
    if input_ids.shape[0] != int(baseline["data"]["batch_size"]):
        raise RuntimeError("Frozen smoke batch size differs from verified examples")
    arguments.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    arms = [
        run_arm(
            experiment=experiment,
            config_path=config_path.resolve(),
            input_ids=input_ids,
            batch=batch,
            checkpoint_dir=arguments.checkpoint_dir,
        )
        for experiment, config_path in (
            (baseline, arguments.baseline_config),
            (objective, arguments.ts_config),
        )
    ]
    if arms[0]["resume_exact_state_sha256"] == arms[1]["resume_exact_state_sha256"]:
        raise RuntimeError("Different objective arms unexpectedly have identical final states")
    results = {
        "schema_version": "tslm.smoke_training_results.v1",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "plumbing_only_no_scientific_claim",
        "data": data_provenance,
        "exodus": adapter.snapshot,
        "tokenizer": {
            "path": str(tokenizer.path),
            "sha256": tokenizer.sha256,
            "vocab_size": tokenizer.vocab_size,
        },
        "arms": arms,
        "validation": {
            "same_input_tensor": True,
            "all_overfit_gates_passed": all(arm["overfit_gate_passed"] for arm in arms),
            "all_resume_checks_exact": all(arm["resume_exact_passed"] for arm in arms),
            "passed": True,
        },
        "claim_boundary": "The smoke proves only data/objective/checkpoint wiring.",
    }
    write_json_atomic(arguments.output, results)
    root = Path(__file__).resolve().parents[1]
    configs = []
    for path in (arguments.baseline_config, arguments.ts_config):
        identity = config_identity(path)
        configs.append(
            {
                "path": str(path),
                "sha256": identity["sha256"],
                "lock_path": str(Path(identity["lock_path"]).relative_to(root)),
                "lock_sha256": identity["lock_sha256"],
            }
        )
    receipt = build_receipt(
        receipt_type="paired_training_smoke",
        repo_root=root,
        command=" ".join(__import__("shlex").quote(item) for item in __import__("sys").argv),
        seed=int(baseline["training"]["seed"]),
        configs=configs,
        inputs=[data_provenance, adapter.snapshot],
        outputs=file_records(
            [
                arguments.output,
                *(Path(arm["final_checkpoint"]["path"]) for arm in arms),
                *(Path(arm["resume_checkpoint"]["path"]) for arm in arms),
            ],
            base=root,
        ),
        metrics={
            "arms": [
                {
                    "arm": arm["arm"],
                    "next_token_loss_ratio": arm["next_token_loss_ratio"],
                    "resume_exact": arm["resume_exact_passed"],
                }
                for arm in arms
            ]
        },
        caveats=["Plumbing smoke only; no capability inference is permitted."],
    )
    write_json_atomic(arguments.receipt, receipt)
    print(json.dumps(results["validation"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
