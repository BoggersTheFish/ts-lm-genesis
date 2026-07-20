from __future__ import annotations

import torch

from scripts.train_floor_pilot import (
    checkpoint_for_step,
    exact_resume_probe,
    optimizer_mapping,
)
from tslm.config import ModelConfig
from tslm.experiment import FrozenUnitDataset, learning_rate_for_step, set_learning_rate
from tslm.model import GenesisDecoder
from tslm.objectives import objective_config
from tslm.training import configure_determinism, optimizer_from_mapping, training_step
from tslm.config import read_json, sha256_file


def test_floor_runner_resume_probe_matches_next_dropout_step(tmp_path) -> None:
    manifest_path = "data/manifests/genesis_corpus_v1.json"
    manifest = read_json(manifest_path)
    dataset = FrozenUnitDataset(
        manifest_path=manifest_path,
        expected_manifest_sha256=sha256_file(manifest_path),
        expected_units_sha256=manifest["tokenized_units"]["sha256"],
        expected_tokenizer_sha256=manifest["tokenizer"]["sha256"],
    )
    architecture = ModelConfig(
        vocab_size=4096,
        context_length=256,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.1,
        auxiliary_heads=True,
        verifier_classes=3,
    )
    training = {
        "optimizer_steps": 3,
        "optimizer": {
            "learning_rate_peak": 3e-4,
            "learning_rate_minimum": 3e-5,
            "warmup_steps": 1,
            "betas": [0.9, 0.95],
            "epsilon": 1e-8,
            "weight_decay": 0.1,
            "gradient_clip_norm": 1.0,
        },
    }
    objectives = objective_config(
        {
            "next_token_weight": 1.0,
            "orbit_weight": 0.1,
            "verifier_weight": 0.2,
            "tension_weight": 0.1,
            "decomposition_weight": 0.1,
        }
    )
    seed = 101
    configure_determinism(seed=seed, threads=4, interop_threads=1)
    model = GenesisDecoder(architecture)
    optimizer = optimizer_from_mapping(model, optimizer_mapping(training))
    inputs, batch, _ = dataset.batch(step=0, seed=seed)
    set_learning_rate(
        optimizer,
        learning_rate_for_step(
            step=0,
            total_steps=3,
            warmup_steps=1,
            peak=3e-4,
            minimum=3e-5,
        ),
    )
    training_step(
        model=model,
        optimizer=optimizer,
        input_ids=inputs,
        objective_batch=batch,
        objective_config=objectives,
        gradient_clip_norm=1.0,
    )
    config_sha = "a" * 64
    checkpoint = tmp_path / "step_000001.pt"
    checkpoint_for_step(
        destination=checkpoint,
        model=model,
        optimizer=optimizer,
        step=1,
        seed=seed,
        config_sha256=config_sha,
        dataset=dataset,
        total_steps=3,
        reason="test",
    )
    probe, metrics, elapsed = exact_resume_probe(
        checkpoint=checkpoint,
        model=model,
        optimizer=optimizer,
        architecture=architecture,
        training=training,
        objectives=objectives,
        dataset=dataset,
        seed=seed,
        config_sha256=config_sha,
        step=1,
    )
    assert probe["passed"] is True
    assert metrics["gradient_norm_verifier_head"] >= 0.0
    assert metrics["gradient_norm_tension_head"] >= 0.0
    assert elapsed > 0.0
