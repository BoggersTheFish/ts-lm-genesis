import torch

from tslm.config import ObjectiveConfig
from tslm.model import DecoderOutput
from tslm.objectives import ObjectiveBatch, compute_objective, symmetric_js_from_pairs


def test_symmetric_js_is_zero_for_identical_rows() -> None:
    logits = torch.tensor([[[1.0, 2.0]], [[1.0, 2.0]]])
    pairs = torch.tensor([[0, 0, 1, 0]])
    value, count = symmetric_js_from_pairs(logits, pairs)
    assert count == 1
    torch.testing.assert_close(value, torch.tensor(0.0), atol=1e-7, rtol=0)


def test_all_objective_components_backpropagate() -> None:
    logits = torch.randn(2, 3, 7, requires_grad=True)
    verifier = torch.randn(2, 3, 3, requires_grad=True)
    tension = torch.randn(2, 3, requires_grad=True)
    output = DecoderOutput(logits, torch.empty(2, 3, 4), verifier, tension)
    batch = ObjectiveBatch(
        labels=torch.tensor([[1, 2, 3], [2, 3, 4]]),
        answer_positions=torch.tensor([1, 1]),
        verifier_targets=torch.tensor([0, 2]),
        tension_targets=torch.tensor([0.0, 1.0]),
        orbit_pairs=torch.tensor([[0, 1, 1, 1]]),
        decomposition_pairs=torch.tensor([[0, 2, 1, 2]]),
    )
    config = ObjectiveConfig(1.0, 0.1, 0.2, 0.1, 0.1)
    result = compute_objective(output, batch, config)
    result.total.backward()
    assert logits.grad is not None
    assert verifier.grad is not None
    assert tension.grad is not None
    assert result.eligible == {
        "next_token": 6,
        "orbit": 1,
        "verifier": 2,
        "tension": 2,
        "decomposition": 1,
    }
