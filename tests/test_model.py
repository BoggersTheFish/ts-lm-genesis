import torch

from tslm.config import ModelConfig
from tslm.model import GenesisDecoder


def tiny_config(*, auxiliary: bool = False) -> ModelConfig:
    return ModelConfig(
        vocab_size=31,
        context_length=16,
        d_model=16,
        n_layers=2,
        n_heads=4,
        d_ff=48,
        auxiliary_heads=auxiliary,
    )


def test_decoder_shapes_and_causality() -> None:
    torch.manual_seed(4)
    model = GenesisDecoder(tiny_config()).eval()
    first = torch.tensor([[1, 2, 3, 4]])
    second = torch.tensor([[1, 2, 8, 9]])
    with torch.no_grad():
        first_output = model(first).logits
        second_output = model(second).logits
    assert first_output.shape == (1, 4, 31)
    torch.testing.assert_close(first_output[:, :2], second_output[:, :2])


def test_auxiliary_arm_has_identical_seeded_trunk() -> None:
    torch.manual_seed(91)
    baseline = GenesisDecoder(tiny_config(auxiliary=False))
    torch.manual_seed(91)
    objective = GenesisDecoder(tiny_config(auxiliary=True))
    for name, value in baseline.shared_state_dict().items():
        torch.testing.assert_close(value, objective.shared_state_dict()[name])
    assert baseline.parameter_counts()["auxiliary"] == 0
    assert objective.parameter_counts()["auxiliary"] == 68


def test_auxiliary_output_shapes() -> None:
    model = GenesisDecoder(tiny_config(auxiliary=True))
    output = model(torch.randint(0, 31, (2, 7)))
    assert output.verifier_logits is not None
    assert output.tension_logits is not None
    assert output.verifier_logits.shape == (2, 7, 3)
    assert output.tension_logits.shape == (2, 7)
