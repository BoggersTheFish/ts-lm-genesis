from pathlib import Path

import torch

from tslm.config import ModelConfig, ObjectiveConfig
from tslm.model import GenesisDecoder
from tslm.objectives import ObjectiveBatch
from tslm.training import (
    assert_exact_training_state,
    configure_determinism,
    load_checkpoint,
    optimizer_from_mapping,
    save_checkpoint,
    train_fixed_steps,
)


def setup(seed: int):
    configure_determinism(seed=seed, threads=1, interop_threads=1)
    model = GenesisDecoder(
        ModelConfig(17, 8, 8, 1, 1, 16, auxiliary_heads=False)
    )
    optimizer = optimizer_from_mapping(
        model, {"name": "AdamW", "learning_rate": 0.01, "weight_decay": 0.0}
    )
    return model, optimizer


def test_checkpoint_resume_matches_continuous(tmp_path: Path) -> None:
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    input_ids = tokens[:, :-1]
    batch = ObjectiveBatch(
        labels=tokens[:, 1:],
        answer_positions=torch.tensor([3]),
    )
    objective = ObjectiveConfig()

    continuous, continuous_optimizer = setup(8)
    train_fixed_steps(
        model=continuous,
        optimizer=continuous_optimizer,
        input_ids=input_ids,
        objective_batch=batch,
        objective_config=objective,
        start_step=0,
        end_step=4,
        gradient_clip_norm=1.0,
    )

    split, split_optimizer = setup(8)
    train_fixed_steps(
        model=split,
        optimizer=split_optimizer,
        input_ids=input_ids,
        objective_batch=batch,
        objective_config=objective,
        start_step=0,
        end_step=2,
        gradient_clip_norm=1.0,
    )
    checkpoint = tmp_path / "state.pt"
    save_checkpoint(
        checkpoint,
        model=split,
        optimizer=split_optimizer,
        step=2,
        seed=8,
        config_sha256="a" * 64,
        sampler_state={"kind": "fixed"},
    )
    resumed, resumed_optimizer = setup(999)
    loaded = load_checkpoint(
        checkpoint,
        model=resumed,
        optimizer=resumed_optimizer,
        expected_config_sha256="a" * 64,
    )
    assert loaded["step"] == 2
    train_fixed_steps(
        model=resumed,
        optimizer=resumed_optimizer,
        input_ids=input_ids,
        objective_batch=batch,
        objective_config=objective,
        start_step=2,
        end_step=4,
        gradient_clip_norm=1.0,
    )
    assert_exact_training_state(
        continuous, continuous_optimizer, resumed, resumed_optimizer
    )
