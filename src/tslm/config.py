"""Strict, hash-locked configuration loading for Genesis experiments."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


class ConfigError(ValueError):
    """Raised when a configuration is ambiguous, invalid, or not frozen."""


def _reject_constant(value: str) -> None:
    raise ConfigError(f"Non-finite JSON number is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"Duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def canonical_json_bytes(value: Any) -> bytes:
    """Return stable UTF-8 JSON bytes, rejecting values JSON cannot audit."""

    def validate(item: Any, location: str = "$") -> None:
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ConfigError(f"Non-finite float at {location}")
            return
        if isinstance(item, list):
            for index, child in enumerate(item):
                validate(child, f"{location}[{index}]")
            return
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ConfigError(f"Non-string key at {location}")
                validate(child, f"{location}.{key}")
            return
        raise ConfigError(f"Unsupported value at {location}: {type(item).__name__}")

    validate(value)
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lock_path(config_path: str | Path) -> Path:
    path = Path(config_path)
    return path.with_suffix(".sha256")


def read_json(path: str | Path) -> Any:
    try:
        return json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except ConfigError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load JSON from {path}: {exc}") from exc


def _read_lock(config_path: Path) -> str:
    path = lock_path(config_path)
    try:
        fields = path.read_text(encoding="utf-8").strip().split()
    except OSError as exc:
        raise ConfigError(f"Frozen-config lock is missing: {path}") from exc
    if not fields or len(fields[0]) != 64:
        raise ConfigError(f"Malformed frozen-config lock: {path}")
    if any(character not in "0123456789abcdef" for character in fields[0].lower()):
        raise ConfigError(f"Malformed SHA-256 in lock: {path}")
    if len(fields) > 1 and fields[-1].lstrip("*") != config_path.name:
        raise ConfigError(
            f"Lock names {fields[-1]!r}, expected {config_path.name!r}: {path}"
        )
    return fields[0].lower()


def load_frozen_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON config only when its sibling SHA-256 lock matches exactly."""

    config_path = Path(path).resolve()
    expected = _read_lock(config_path)
    observed = sha256_file(config_path)
    if observed != expected:
        raise ConfigError(
            f"Config is not frozen at the registered hash: {config_path} "
            f"(expected {expected}, observed {observed})"
        )
    value = read_json(config_path)
    if not isinstance(value, dict):
        raise ConfigError("Top-level config must be a JSON object")
    if value.get("frozen") is not True:
        raise ConfigError("Frozen config must declare \"frozen\": true")
    if not isinstance(value.get("schema_version"), str):
        raise ConfigError("Frozen config requires a string schema_version")
    if not isinstance(value.get("config_name"), str):
        raise ConfigError("Frozen config requires a string config_name")
    return value


def config_identity(path: str | Path) -> dict[str, str]:
    config_path = Path(path).resolve()
    load_frozen_config(config_path)
    return {
        "path": str(config_path),
        "sha256": sha256_file(config_path),
        "lock_path": str(lock_path(config_path)),
        "lock_sha256": sha256_file(lock_path(config_path)),
    }


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context_length: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    dropout: float = 0.0
    bias: bool = False
    auxiliary_heads: bool = False
    verifier_classes: int = 3

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ModelConfig":
        allowed = {field.name for field in cls.__dataclass_fields__.values()}
        extra = sorted(set(value) - allowed)
        if extra:
            raise ConfigError(f"Unknown model config fields: {extra}")
        try:
            config = cls(**dict(value))
        except TypeError as exc:
            raise ConfigError(f"Invalid model config: {exc}") from exc
        config.validate()
        return config

    def validate(self) -> None:
        for name in (
            "vocab_size",
            "context_length",
            "d_model",
            "n_layers",
            "n_heads",
            "d_ff",
            "verifier_classes",
        ):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be positive")
        if self.d_model % self.n_heads:
            raise ConfigError("d_model must be divisible by n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class ObjectiveConfig:
    next_token_weight: float = 1.0
    orbit_weight: float = 0.0
    verifier_weight: float = 0.0
    tension_weight: float = 0.0
    decomposition_weight: float = 0.0

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ObjectiveConfig":
        try:
            config = cls(**dict(value))
        except TypeError as exc:
            raise ConfigError(f"Invalid objective config: {exc}") from exc
        for name, weight in config.__dict__.items():
            if not math.isfinite(weight) or weight < 0:
                raise ConfigError(f"{name} must be a finite non-negative weight")
        if config.next_token_weight <= 0:
            raise ConfigError("next_token_weight must be positive")
        return config

