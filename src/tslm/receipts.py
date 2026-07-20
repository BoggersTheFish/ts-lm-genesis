"""Canonical hashes and deterministic experiment receipt identifiers."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import socket
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from .config import canonical_json_bytes, sha256_bytes, sha256_file


def stable_hash(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def _git(repo_root: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *arguments],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_snapshot(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    lines = [] if status is None else [line for line in status.splitlines() if line]
    return {
        "root": str(root),
        "commit": _git(root, "rev-parse", "HEAD") or "UNBORN",
        "branch": _git(root, "branch", "--show-current") or "unknown",
        "origin": _git(root, "remote", "get-url", "origin"),
        "status_available": status is not None,
        "dirty": bool(lines) if status is not None else None,
        "status": lines,
    }


def dependency_snapshot() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
    }
    for name in ("numpy", "tokenizers", "torch"):
        try:
            module = __import__(name)
            result[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:  # optional evidence, never hides the failure
            result[name] = {"available": False, "error": type(exc).__name__}
    return result


def machine_snapshot() -> dict[str, Any]:
    hostname_hash = hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:16]
    return {
        "hostname_sha256_prefix": hostname_hash,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }


def command_string(arguments: Sequence[str] | None = None) -> str:
    values = list(sys.argv if arguments is None else arguments)
    return shlex.join(values)


def file_records(paths: Iterable[str | Path], base: str | Path | None = None) -> list[dict[str, Any]]:
    root = Path(base).resolve() if base is not None else None
    records: list[dict[str, Any]] = []
    for item in sorted({Path(path).resolve() for path in paths}, key=str):
        if not item.is_file():
            continue
        try:
            display = str(item.relative_to(root)) if root is not None else str(item)
        except ValueError:
            display = str(item)
        records.append(
            {"path": display, "bytes": item.stat().st_size, "sha256": sha256_file(item)}
        )
    return records


def build_receipt(
    *,
    receipt_type: str,
    repo_root: str | Path,
    command: str,
    seed: int | None,
    configs: Sequence[Mapping[str, Any]] = (),
    inputs: Sequence[Mapping[str, Any]] = (),
    outputs: Sequence[Mapping[str, Any]] = (),
    metrics: Mapping[str, Any] | None = None,
    caveats: Sequence[str] = (),
    observed_at: str | None = None,
) -> dict[str, Any]:
    """Build a receipt whose identifier excludes volatile wall-clock metadata."""

    deterministic = {
        "schema_version": "tslm.receipt.deterministic.v1",
        "receipt_type": receipt_type,
        "command": command,
        "seed": seed,
        "configs": list(configs),
        "inputs": list(inputs),
        "outputs": list(outputs),
        "metrics": dict(metrics or {}),
        "caveats": list(caveats),
    }
    receipt_id = stable_hash(deterministic)
    return {
        "schema_version": "tslm.receipt.v1",
        "receipt_id": receipt_id,
        "deterministic": deterministic,
        "observed": {
            "timestamp_utc": observed_at
            or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git": git_snapshot(repo_root),
            "machine": machine_snapshot(),
            "dependencies": dependency_snapshot(),
        },
    }


def verify_receipt(receipt: Mapping[str, Any]) -> bool:
    deterministic = receipt.get("deterministic")
    identifier = receipt.get("receipt_id")
    return isinstance(deterministic, dict) and identifier == stable_hash(deterministic)


def write_json_atomic(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)

