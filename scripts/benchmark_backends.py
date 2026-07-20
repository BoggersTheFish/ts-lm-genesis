#!/usr/bin/env python3
"""Benchmark complete deterministic language-model training steps on working backends."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping

import torch
from torch import Tensor
from torch.nn import functional as F

from tslm.config import ModelConfig, config_identity, load_frozen_config, sha256_file
from tslm.model import GenesisDecoder
from tslm.receipts import (
    build_receipt,
    dependency_snapshot,
    stable_hash,
    verify_receipt,
    write_json_atomic,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile needs at least one value")
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def proc_memory() -> dict[str, int | None]:
    fields: dict[str, int | None] = {"rss_bytes": None, "high_water_bytes": None}
    try:
        lines = Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
    except OSError:
        return fields
    mapping = {"VmRSS": "rss_bytes", "VmHWM": "high_water_bytes"}
    for line in lines:
        key, separator, value = line.partition(":")
        if separator and key in mapping:
            parts = value.split()
            if parts:
                fields[mapping[key]] = int(parts[0]) * 1024
    return fields


def optimizer_for(model: GenesisDecoder, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    optimizer = config["optimizer"]
    if optimizer["name"] != "AdamW":
        raise ValueError("Only AdamW is supported by the frozen benchmark schema")
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(optimizer["learning_rate"]),
        betas=tuple(float(item) for item in optimizer["betas"]),
        weight_decay=float(optimizer["weight_decay"]),
    )


def model_config(config: Mapping[str, Any], shape: Mapping[str, Any]) -> ModelConfig:
    return ModelConfig(
        vocab_size=int(config["vocab_size"]),
        context_length=int(config["context_length"]),
        d_model=int(shape["d_model"]),
        n_layers=int(shape["n_layers"]),
        n_heads=int(shape["n_heads"]),
        d_ff=int(shape["d_ff"]),
        dropout=0.0,
        bias=False,
        auxiliary_heads=False,
    )


def seeded_model(config: ModelConfig, seed: int) -> GenesisDecoder:
    torch.manual_seed(seed)
    return GenesisDecoder(config).train()


def seeded_batch(
    *, seed: int, batch_size: int, sequence_length: int, vocab_size: int
) -> Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randint(
        0,
        vocab_size,
        (batch_size, sequence_length + 1),
        generator=generator,
        dtype=torch.long,
    )


def compile_runner(
    model: GenesisDecoder, backend: Mapping[str, Any]
) -> tuple[Callable[[Tensor], Any], float]:
    if backend["kind"] == "eager":
        return model, 0.0
    if backend["kind"] != "compiled":
        raise ValueError(f"Unsupported backend kind: {backend['kind']}")
    started = time.perf_counter()
    runner = torch.compile(
        model,
        backend=str(backend["compiler"]),
        mode=str(backend["mode"]),
        dynamic=bool(backend["dynamic"]),
        fullgraph=bool(backend["fullgraph"]),
    )
    return runner, time.perf_counter() - started


def full_training_step(
    runner: Callable[[Tensor], Any],
    optimizer: torch.optim.Optimizer,
    source_batch: Tensor,
) -> float:
    # Cloning both tensors inside the timed region accounts for CPU batch
    # materialization/data movement rather than timing only resident matmuls.
    input_ids = source_batch[:, :-1].clone().to("cpu")
    labels = source_batch[:, 1:].clone().to("cpu")
    optimizer.zero_grad(set_to_none=True)
    output = runner(input_ids)
    loss = F.cross_entropy(output.logits.reshape(-1, output.logits.size(-1)), labels.reshape(-1))
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def parity_metrics(
    *,
    config: Mapping[str, Any],
    backend: Mapping[str, Any],
    shape: Mapping[str, Any],
    sequence_length: int,
) -> dict[str, Any]:
    architecture = model_config(config, shape)
    seed = int(config["seed"]) + 10_000
    batch = seeded_batch(
        seed=seed + 1,
        batch_size=1,
        sequence_length=sequence_length,
        vocab_size=architecture.vocab_size,
    )

    reference = seeded_model(architecture, seed)
    reference_optimizer = optimizer_for(reference, config)
    reference_loss = full_training_step(reference, reference_optimizer, batch)

    candidate = seeded_model(architecture, seed)
    candidate_optimizer = optimizer_for(candidate, config)
    candidate_runner, _ = compile_runner(candidate, backend)
    candidate_loss = full_training_step(candidate_runner, candidate_optimizer, batch)

    maximum_parameter_error = 0.0
    maximum_gradient_error = 0.0
    dot = reference_norm = candidate_norm = 0.0
    reference_parameters = dict(reference.named_parameters())
    candidate_parameters = dict(candidate.named_parameters())
    for name, reference_parameter in reference_parameters.items():
        candidate_parameter = candidate_parameters[name]
        maximum_parameter_error = max(
            maximum_parameter_error,
            float((reference_parameter - candidate_parameter).abs().max()),
        )
        if reference_parameter.grad is None or candidate_parameter.grad is None:
            continue
        reference_gradient = reference_parameter.grad.detach().double()
        candidate_gradient = candidate_parameter.grad.detach().double()
        maximum_gradient_error = max(
            maximum_gradient_error,
            float((reference_gradient - candidate_gradient).abs().max()),
        )
        dot += float((reference_gradient * candidate_gradient).sum())
        reference_norm += float((reference_gradient * reference_gradient).sum())
        candidate_norm += float((candidate_gradient * candidate_gradient).sum())
    cosine = dot / math.sqrt(reference_norm * candidate_norm)
    tolerances = config["numerical_parity"]
    passed = (
        abs(reference_loss - candidate_loss)
        <= float(tolerances["loss_absolute_tolerance"])
        and maximum_gradient_error
        <= float(tolerances["gradient_max_absolute_tolerance"])
        and maximum_parameter_error
        <= float(tolerances["parameter_max_absolute_tolerance"])
        and cosine >= float(tolerances["gradient_cosine_minimum"])
    )
    return {
        "reference_loss": reference_loss,
        "candidate_loss": candidate_loss,
        "loss_absolute_error": abs(reference_loss - candidate_loss),
        "gradient_max_absolute_error": maximum_gradient_error,
        "parameter_max_absolute_error": maximum_parameter_error,
        "gradient_cosine_similarity": cosine,
        "tolerances": dict(tolerances),
        "passed": passed,
    }


def checkpoint_metrics(
    *,
    model: GenesisDecoder,
    optimizer: torch.optim.Optimizer,
    directory: Path,
    verify_equality: bool,
) -> dict[str, Any]:
    path = directory / "checkpoint.pt"
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
    started = time.perf_counter()
    torch.save(payload, path)
    save_seconds = time.perf_counter() - started
    started = time.perf_counter()
    restored = torch.load(path, map_location="cpu", weights_only=False)
    load_seconds = time.perf_counter() - started
    equal = True
    if verify_equality:
        for name, tensor in payload["model"].items():
            if not torch.equal(tensor, restored["model"][name]):
                equal = False
                break
    result = {
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "save_seconds": save_seconds,
        "load_seconds": load_seconds,
        "tensor_equality_verified": verify_equality,
        "tensor_equality_passed": equal,
    }
    path.unlink()
    return result


def child_case(arguments: argparse.Namespace) -> int:
    config = load_frozen_config(arguments.config)
    shape = next(item for item in config["model_shapes"] if item["name"] == arguments.shape)
    backend = next(item for item in config["backends"] if item["name"] == arguments.backend)
    sequence_length = int(arguments.sequence_length)
    if sequence_length not in config["sequence_lengths"]:
        raise ValueError("Sequence length is not frozen in the benchmark config")

    torch.set_num_threads(int(config["torch_threads"]))
    torch.set_num_interop_threads(int(config["torch_interop_threads"]))
    torch.use_deterministic_algorithms(bool(config["deterministic_algorithms"]))
    torch.backends.mkldnn.deterministic = bool(config["deterministic_algorithms"])

    architecture = model_config(config, shape)
    model = seeded_model(architecture, int(config["seed"]))
    parameters = model.parameter_counts()["total"]
    if parameters != int(shape["expected_parameters"]):
        raise RuntimeError(
            f"Parameter count drift for {shape['name']}: {parameters} != "
            f"{shape['expected_parameters']}"
        )
    batch = seeded_batch(
        seed=int(config["seed"]) + sequence_length,
        batch_size=int(config["batch_size"]),
        sequence_length=sequence_length,
        vocab_size=architecture.vocab_size,
    )
    optimizer = optimizer_for(model, config)
    memory_before = proc_memory()
    runner, compile_setup_seconds = compile_runner(model, backend)

    started = time.perf_counter()
    cold_loss = full_training_step(runner, optimizer, batch)
    cold_step_seconds = time.perf_counter() - started
    warmup_latencies = [cold_step_seconds]
    warmup_losses = [cold_loss]
    for _ in range(int(config["warmup_steps"]) - 1):
        started = time.perf_counter()
        warmup_losses.append(full_training_step(runner, optimizer, batch))
        warmup_latencies.append(time.perf_counter() - started)

    latencies: list[float] = []
    losses: list[float] = []
    for _ in range(int(config["steady_state_repetitions"])):
        started = time.perf_counter()
        losses.append(full_training_step(runner, optimizer, batch))
        latencies.append(time.perf_counter() - started)

    with tempfile.TemporaryDirectory(prefix="tslm-checkpoint-") as temporary:
        checkpoint = checkpoint_metrics(
            model=model,
            optimizer=optimizer,
            directory=Path(temporary),
            verify_equality=bool(config["checkpoint"]["verify_tensor_equality"]),
        )
    parity = parity_metrics(
        config=config,
        backend=backend,
        shape=shape,
        sequence_length=sequence_length,
    )
    memory_after = proc_memory()
    median_latency = statistics.median(latencies)
    tokens_per_step = int(config["batch_size"]) * sequence_length
    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss_bytes = int(usage.ru_maxrss) * 1024

    result = {
        "schema_version": "tslm.backend_case.v1",
        "case_id": f"{backend['name']}:{shape['name']}:s{sequence_length}",
        "backend": dict(backend),
        "shape": dict(shape),
        "sequence_length": sequence_length,
        "batch_size": int(config["batch_size"]),
        "tokens_per_step": tokens_per_step,
        "parameter_count": parameters,
        "dtype": str(config["dtype"]),
        "device": str(config["device"]),
        "compile_setup_seconds": compile_setup_seconds,
        "cold_step_seconds": cold_step_seconds,
        "warmup": {"latencies_seconds": warmup_latencies, "losses": warmup_losses},
        "steady_state": {
            "repetitions": len(latencies),
            "latencies_seconds": latencies,
            "losses": losses,
            "latency_median_seconds": median_latency,
            "latency_mean_seconds": statistics.mean(latencies),
            "latency_p10_seconds": percentile(latencies, 0.1),
            "latency_p90_seconds": percentile(latencies, 0.9),
            "tokens_per_second_median": tokens_per_step / median_latency,
        },
        "memory": {
            "before": memory_before,
            "after": memory_after,
            "peak_host_rss_bytes": max(
                peak_rss_bytes, int(memory_after["high_water_bytes"] or 0)
            ),
            "peak_vram_bytes": None,
            "vram_measurement": "not applicable: CPU-only backend",
        },
        "checkpoint": checkpoint,
        "numerical_parity": parity,
        "torch_runtime": {
            "version": torch.__version__,
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "mkldnn_available": torch.backends.mkldnn.is_available(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
    }
    write_json_atomic(arguments.child_output, result)
    print(json.dumps({"case_id": result["case_id"], "passed": parity["passed"]}))
    return 0 if parity["passed"] and checkpoint["tensor_equality_passed"] else 2


def optional_candidates() -> list[dict[str, Any]]:
    tinygrad_available = importlib.util.find_spec("tinygrad") is not None
    return [
        {
            "name": "tinygrad_cpu",
            "included": False,
            "dependency_available": tinygrad_available,
            "reason": (
                "No frozen, validated Genesis full-decoder adapter is installed; optional "
                "dependency installation was not required for the shootout."
            ),
        },
        {
            "name": "tinygrad_rx480",
            "included": False,
            "dependency_available": tinygrad_available,
            "reason": (
                "No validated RX 480 complete forward/backward/AdamW/data-movement path."
            ),
        },
        {
            "name": "tensionforge_rx480",
            "included": False,
            "historical_source_available": True,
            "reason": (
                "The pinned historical runtime has Ten-SON and kernel paths, not a complete "
                "Genesis softmax decoder training adapter; isolated matmul is inadmissible."
            ),
        },
    ]


def command_record(command: list[str], result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    stdout = result.stdout.encode("utf-8")
    stderr = result.stderr.encode("utf-8")
    return {
        "command": command,
        "returncode": result.returncode,
        "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
        "stderr_sha256": hashlib.sha256(stderr).hexdigest(),
        "stdout_tail": result.stdout[-2000:],
        "stderr_tail": result.stderr[-4000:],
    }


def validate_results(results: Mapping[str, Any], config: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    expected = {
        f"{backend['name']}:{shape['name']}:s{sequence}"
        for backend in config["backends"]
        for shape in config["model_shapes"]
        for sequence in config["sequence_lengths"]
    }
    cases = results.get("cases", [])
    observed = {case.get("case_id") for case in cases}
    if observed != expected:
        errors.append(f"case set mismatch: missing={sorted(expected-observed)}, extra={sorted(observed-expected)}")
    for case in cases:
        if case["steady_state"]["repetitions"] != int(config["steady_state_repetitions"]):
            errors.append(f"wrong repetition count: {case['case_id']}")
        if not case["numerical_parity"]["passed"]:
            errors.append(f"numerical parity failed: {case['case_id']}")
        if not case["checkpoint"]["tensor_equality_passed"]:
            errors.append(f"checkpoint equality failed: {case['case_id']}")
        if case["parameter_count"] != case["shape"]["expected_parameters"]:
            errors.append(f"parameter count drift: {case['case_id']}")
    for receipt in results.get("receipts", []):
        if not verify_receipt(receipt):
            errors.append(f"invalid receipt: {receipt.get('receipt_id')}")
    return errors


def materialize_receipts(results: Mapping[str, Any], directory: Path) -> list[Path]:
    """Write embedded case receipts as individually addressable evidence."""

    cases = list(results.get("cases", []))
    receipts = list(results.get("receipts", []))
    if len(cases) != len(receipts):
        raise ValueError("Cannot pair cases and receipts")
    written: list[Path] = []
    for case, receipt in zip(cases, receipts, strict=True):
        name = str(case["case_id"]).replace(":", "_") + ".json"
        path = directory / name
        write_json_atomic(path, receipt)
        written.append(path)
    return written


def parent_run(arguments: argparse.Namespace) -> int:
    config = load_frozen_config(arguments.config)
    root = Path(__file__).resolve().parents[1]
    output = arguments.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="tslm-backend-shootout-") as temporary:
        temporary_root = Path(temporary)
        for backend in config["backends"]:
            for shape in config["model_shapes"]:
                for sequence_length in config["sequence_lengths"]:
                    case_name = f"{backend['name']}_{shape['name']}_s{sequence_length}"
                    child_output = temporary_root / f"{case_name}.json"
                    cache = temporary_root / f"cache_{case_name}"
                    command = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--config",
                        str(arguments.config.resolve()),
                        "--child",
                        "--backend",
                        str(backend["name"]),
                        "--shape",
                        str(shape["name"]),
                        "--sequence-length",
                        str(sequence_length),
                        "--child-output",
                        str(child_output),
                    ]
                    environment = os.environ.copy()
                    environment["TORCHINDUCTOR_CACHE_DIR"] = str(cache)
                    started = time.perf_counter()
                    completed = subprocess.run(
                        command,
                        cwd=root,
                        env=environment,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=int(arguments.case_timeout_seconds),
                    )
                    record = command_record(command, completed)
                    record["wall_seconds"] = time.perf_counter() - started
                    commands.append(record)
                    if completed.returncode != 0 or not child_output.is_file():
                        write_json_atomic(
                            output.parent / "failed_command_log.json",
                            {"schema_version": "tslm.command_log.v1", "commands": commands},
                        )
                        raise RuntimeError(
                            f"Backend case failed: {case_name}; stderr: {completed.stderr[-2000:]}"
                        )
                    case = json.loads(child_output.read_text(encoding="utf-8"))
                    cases.append(case)
                    print(
                        f"{case['case_id']}: "
                        f"{case['steady_state']['tokens_per_second_median']:.2f} tok/s"
                    )

    identity = config_identity(arguments.config)
    relative_identity = {
        "path": str(arguments.config.resolve().relative_to(root)),
        "sha256": identity["sha256"],
        "lock_path": str(Path(identity["lock_path"]).resolve().relative_to(root)),
        "lock_sha256": identity["lock_sha256"],
    }
    for case in cases:
        receipts.append(
            build_receipt(
                receipt_type="backend_benchmark_case",
                repo_root=root,
                command=" ".join(
                    [
                        "scripts/benchmark_backends.py",
                        "--config",
                        relative_identity["path"],
                        "--case-id",
                        case["case_id"],
                    ]
                ),
                seed=int(config["seed"]),
                configs=[relative_identity],
                inputs=[
                    {
                        "shape": case["shape"],
                        "sequence_length": case["sequence_length"],
                        "batch_size": case["batch_size"],
                    }
                ],
                metrics={
                    "tokens_per_second_median": case["steady_state"]["tokens_per_second_median"],
                    "latency_median_seconds": case["steady_state"]["latency_median_seconds"],
                    "cold_step_seconds": case["cold_step_seconds"],
                    "peak_host_rss_bytes": case["memory"]["peak_host_rss_bytes"],
                    "checkpoint_save_seconds": case["checkpoint"]["save_seconds"],
                    "checkpoint_load_seconds": case["checkpoint"]["load_seconds"],
                    "numerical_parity": case["numerical_parity"],
                },
                caveats=[
                    "Timing is local-machine evidence, not a portable backend claim.",
                    "CPU batch materialization is included; no GPU backend qualified for inclusion.",
                ],
            )
        )
    results = {
        "schema_version": "tslm.backend_benchmark_results.v1",
        "observed_at_utc": utc_now(),
        "config": relative_identity,
        "environment": dependency_snapshot(),
        "optional_candidates": optional_candidates(),
        "cases": cases,
        "command_log": commands,
        "receipts": receipts,
    }
    errors = validate_results(results, config)
    results["validation"] = {"passed": not errors, "errors": errors}
    write_json_atomic(output, results)
    materialize_receipts(results, output.parent / "receipts")
    return 0 if not errors else 2


def verify_existing(arguments: argparse.Namespace) -> int:
    config = load_frozen_config(arguments.config)
    results = json.loads(arguments.output.read_text(encoding="utf-8"))
    errors = validate_results(results, config)
    written = (
        materialize_receipts(results, arguments.output.parent / "receipts")
        if arguments.export_receipts
        else []
    )
    print(
        json.dumps(
            {
                "passed": not errors,
                "errors": errors,
                "receipts_written": [str(path) for path in written],
            },
            indent=2,
        )
    )
    return 0 if not errors else 2


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--config", type=Path, default=Path("benchmarks/backend_shootout_v1.json")
    )
    result.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/backend_benchmark/results.json"),
    )
    result.add_argument("--verify-only", action="store_true")
    result.add_argument("--export-receipts", action="store_true")
    result.add_argument("--case-timeout-seconds", type=int, default=1200)
    result.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    result.add_argument("--backend", help=argparse.SUPPRESS)
    result.add_argument("--shape", help=argparse.SUPPRESS)
    result.add_argument("--sequence-length", type=int, help=argparse.SUPPRESS)
    result.add_argument("--child-output", type=Path, help=argparse.SUPPRESS)
    # Receipt-only pseudo-argument; accepted so recorded commands remain parseable.
    result.add_argument("--case-id", help=argparse.SUPPRESS)
    return result


def main() -> int:
    arguments = parser().parse_args()
    if arguments.child:
        return child_case(arguments)
    if arguments.verify_only:
        return verify_existing(arguments)
    return parent_run(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
