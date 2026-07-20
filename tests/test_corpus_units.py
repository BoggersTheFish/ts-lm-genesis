from __future__ import annotations

from copy import deepcopy

import numpy as np
from tokenizers import Tokenizer

from tslm.config import load_frozen_config, sha256_file
from tslm.corpus_units import (
    _repeat_row,
    load_units,
    train_formal_tokenizer,
    write_deterministic_npz,
)
from tslm.corpus_v1 import generated_mathematics_tasks


def test_formal_tokenizer_training_is_byte_deterministic(tmp_path) -> None:
    config = deepcopy(load_frozen_config("configs/genesis_corpus_v1.json"))
    config["tokenizer"]["vocab_size"] = 512
    records = [
        {
            "record_id": f"record-{index:03d}",
            "split": "train",
            "text": (
                f"[BOS] deterministic sample {index} token_{index:03d} "
                f"modular_{index * 17:04d} [SEP] result_{index * 31:04d} [EOS]"
            ),
        }
        for index in range(100)
    ]
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    first = train_formal_tokenizer(records, config, left)
    second = train_formal_tokenizer(reversed(records), config, right)
    assert first["sha256"] == second["sha256"]
    assert first["training_text_sha256"] == second["training_text_sha256"]
    tokenizer = Tokenizer.from_file(str(left))
    assert tokenizer.token_to_id("[UNK]") not in tokenizer.encode("ö ½").ids
    assert first["settings"]["initial_alphabet"] == "ByteLevel.alphabet"


def test_answer_prediction_position_survives_full_row_repetition() -> None:
    config = deepcopy(load_frozen_config("configs/genesis_corpus_v1.json"))
    config["generated_counts"]["mathematics_semantic_tasks"] = 20
    records, _ = generated_mathematics_tasks(config, "test-generator")
    record = next(item for item in records if item["split"] == "train")
    tokenizer = Tokenizer.from_file(
        "artifacts/tokenizer_study/tokenizers/bpe_4096.json"
    )
    row = _repeat_row(record, tokenizer, 256)
    assert row.input_ids.shape == (256,)
    assert row.labels.shape == (256,)
    assert 0 <= row.answer_position < 256
    assert row.verifier_target == 0
    assert row.tension_target == 0.0


def test_npz_writer_is_byte_deterministic(tmp_path) -> None:
    arrays = {
        "z": np.arange(12, dtype=np.int32).reshape(3, 4),
        "a": np.asarray([0.0, float("nan"), 1.0], dtype=np.float32),
    }
    left = tmp_path / "left.npz"
    right = tmp_path / "right.npz"
    write_deterministic_npz(left, arrays)
    write_deterministic_npz(right, dict(reversed(list(arrays.items()))))
    assert sha256_file(left) == sha256_file(right)
    loaded = load_units(left)
    np.testing.assert_array_equal(loaded["z"], arrays["z"])
    np.testing.assert_array_equal(loaded["a"], arrays["a"])
