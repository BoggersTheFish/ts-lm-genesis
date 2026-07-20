from __future__ import annotations

import numpy as np
import pytest
import torch

from tslm.config import ModelConfig
from tslm.genesis_eval import auxiliary_metrics_all_units
from tslm.model import GenesisDecoder


def tiny_model(*, auxiliary_heads: bool) -> GenesisDecoder:
    return GenesisDecoder(
        ModelConfig(
            vocab_size=17,
            context_length=4,
            d_model=8,
            n_layers=1,
            n_heads=1,
            d_ff=16,
            dropout=0.0,
            auxiliary_heads=auxiliary_heads,
            verifier_classes=3,
        )
    )


def test_auxiliary_metrics_all_units_enumerates_every_frozen_label() -> None:
    model = tiny_model(auxiliary_heads=True)
    assert model.verifier_head is not None
    assert model.tension_head is not None
    with torch.no_grad():
        model.verifier_head.weight.zero_()
        model.verifier_head.bias.copy_(torch.tensor([0.0, 1.0, 2.0]))
        model.tension_head.weight.zero_()
        model.tension_head.bias.zero_()
    arrays = {
        "input_ids": np.asarray(
            [
                [[1, 2, 3, 4], [4, 3, 2, 1]],
                [[5, 6, 7, 8], [8, 7, 6, 5]],
            ],
            dtype=np.int32,
        ),
        "answer_positions": np.asarray([[0, 1], [2, 3]], dtype=np.int16),
        "verifier_targets": np.asarray([[0, 1], [2, -100]], dtype=np.int16),
        "tension_targets": np.asarray(
            [[0.0, np.nan], [1.0, 0.0]], dtype=np.float32
        ),
    }

    metrics = auxiliary_metrics_all_units(model=model, arrays=arrays)

    assert metrics["units"] == 2
    assert metrics["verifier_head"]["eligible"] == 3
    assert metrics["verifier_head"]["target_counts"] == {"0": 1, "1": 1, "2": 1}
    assert metrics["verifier_head"]["prediction_counts"] == {"2": 3}
    assert metrics["verifier_head"][
        "confusion_matrix_rows_target_columns_prediction"
    ] == [[0, 0, 1], [0, 0, 1], [0, 0, 1]]
    assert metrics["tension_head"]["eligible"] == 3
    assert metrics["tension_head"]["target_counts"] == {"0.0": 2, "1.0": 1}
    assert metrics["tension_head"]["probability_mean"] == pytest.approx(0.5)


def test_auxiliary_metrics_all_units_rejects_baseline_model() -> None:
    with pytest.raises(ValueError, match="requires both frozen heads"):
        auxiliary_metrics_all_units(
            model=tiny_model(auxiliary_heads=False), arrays={"input_ids": np.empty(0)}
        )
