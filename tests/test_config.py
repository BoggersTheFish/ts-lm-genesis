from __future__ import annotations

import hashlib
import json

import pytest

from tslm.config import ConfigError, canonical_json_bytes, load_frozen_config


def test_canonical_json_order_is_stable() -> None:
    left = canonical_json_bytes({"b": 2, "a": [3, 1]})
    right = canonical_json_bytes({"a": [3, 1], "b": 2})
    assert left == right == b'{"a":[3,1],"b":2}\n'


def test_frozen_config_requires_matching_lock(tmp_path) -> None:
    path = tmp_path / "example.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "test.v1",
                "config_name": "example",
                "frozen": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="utf-8"
    )
    assert load_frozen_config(path)["config_name"] == "example"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not frozen"):
        load_frozen_config(path)


def test_duplicate_json_keys_are_rejected(tmp_path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(
        '{"schema_version":"x","config_name":"a","config_name":"b","frozen":true}\n',
        encoding="utf-8",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="Duplicate JSON key"):
        load_frozen_config(path)

