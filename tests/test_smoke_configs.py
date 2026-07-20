from pathlib import Path

from tslm.config import ModelConfig, load_frozen_config
from tslm.model import GenesisDecoder
from scripts.train_smoke import validate_matched_configs


ROOT = Path(__file__).resolve().parents[1]


def test_smoke_configs_are_matched_and_non_claiming() -> None:
    baseline = load_frozen_config(ROOT / "configs/smoke_baseline.json")
    objective = load_frozen_config(ROOT / "configs/smoke_ts_objective.json")
    validate_matched_configs(baseline, objective)
    assert baseline["scientific_claim_allowed"] is False
    assert objective["scientific_claim_allowed"] is False
    for experiment in (baseline, objective):
        observed = GenesisDecoder(
            ModelConfig.from_mapping(experiment["model"])
        ).parameter_counts()
        assert observed == experiment["parameter_accounting"]
