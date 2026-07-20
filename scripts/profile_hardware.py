#!/usr/bin/env python3
"""Capture an auditable local hardware profile without assuming ROCm."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from tslm.receipts import stable_hash, write_json_atomic


REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_EVIDENCE_CHARS = 65_536


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def run_command(
    arguments: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout: int = 45,
) -> dict[str, Any]:
    command = [str(value) for value in arguments]
    if shutil.which(command[0]) is None:
        return {
            "command": command,
            "available": False,
            "returncode": None,
            "stdout": "",
            "stderr": f"{command[0]} not found",
            "stdout_sha256": _digest(""),
            "stderr_sha256": _digest(f"{command[0]} not found"),
            "truncated": False,
        }
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    started = time.perf_counter()
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            env=merged_env,
        )
        stdout = result.stdout
        stderr = result.stderr
        returncode: int | None = result.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        stderr += f"\nTimed out after {timeout}s"
        returncode = None
    elapsed = time.perf_counter() - started
    combined_size = len(stdout) + len(stderr)
    truncated = combined_size > MAX_EVIDENCE_CHARS
    if truncated:
        stdout_saved = stdout[: MAX_EVIDENCE_CHARS // 2]
        stderr_saved = stderr[: MAX_EVIDENCE_CHARS // 2]
    else:
        stdout_saved = stdout
        stderr_saved = stderr
    return {
        "command": command,
        "available": True,
        "returncode": returncode,
        "elapsed_seconds": elapsed,
        "stdout": stdout_saved,
        "stderr": stderr_saved,
        "stdout_sha256": _digest(stdout),
        "stderr_sha256": _digest(stderr),
        "truncated": truncated,
    }


def command_output(evidence: Mapping[str, Any]) -> str:
    return str(evidence.get("stdout", ""))


def parse_lscpu(evidence: Mapping[str, Any]) -> dict[str, str]:
    try:
        rows = json.loads(command_output(evidence))["lscpu"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return {}
    return {
        str(row.get("field", "")).rstrip(":"): str(row.get("data", ""))
        for row in rows
    }


def parse_meminfo(path: Path = Path("/proc/meminfo")) -> dict[str, int]:
    result: dict[str, int] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return result
    for line in lines:
        key, separator, remainder = line.partition(":")
        if not separator:
            continue
        fields = remainder.strip().split()
        if not fields or not fields[0].isdigit():
            continue
        multiplier = 1024 if len(fields) > 1 and fields[1].lower() == "kb" else 1
        result[key] = int(fields[0]) * multiplier
    return result


def read_text(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def glob_read(pattern: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(Path("/").glob(pattern.lstrip("/"))):
        value = read_text(path)
        if value is not None:
            result[str(path)] = value
    return result


def parse_clinfo(output: str) -> dict[str, Any]:
    patterns = {
        "platform_name": r"Platform Name\s+(.+)",
        "platform_vendor": r"Platform Vendor\s+(.+)",
        "platform_version": r"Platform Version\s+(.+)",
        "device_name": r"Device Name\s+(.+)",
        "device_version": r"Device Version\s+(.+)",
        "driver_version": r"Driver Version\s+(.+)",
        "opencl_c_version": r"Device OpenCL C Version\s+(.+)",
        "compute_units": r"Max compute units\s+(\d+)",
        "clock_mhz": r"Max clock frequency\s+(\d+)MHz",
        "global_memory": r"Global memory size\s+(\d+)",
        "max_allocation": r"Max memory allocation\s+(\d+)",
        "local_memory": r"Local memory size\s+(\d+)",
        "max_work_group": r"Max work group size\s+(\d+)",
    }
    result: dict[str, Any] = {}
    # clinfo prints every platform first, then devices. Select the Rusticl GPU
    # block explicitly before applying first-match parsing.
    marker = "Platform Name                                   rusticl"
    # clinfo first prints a platform catalogue and later a platform+device
    # section. The final Rusticl occurrence is the device-bearing section.
    start = output.rfind(marker)
    rusticl = output[start:] if start >= 0 else output
    cpu_marker = "Platform Name                                   Portable Computing Language"
    end = rusticl.find(cpu_marker, len(marker))
    if end >= 0:
        rusticl = rusticl[:end]
    for key, pattern in patterns.items():
        match = re.search(pattern, rusticl)
        if match:
            value: Any = match.group(1).strip()
            if key in {
                "compute_units",
                "clock_mhz",
                "global_memory",
                "max_allocation",
                "local_memory",
                "max_work_group",
            }:
                value = int(value)
            result[key] = value
    result["fp16_extension"] = "cl_khr_fp16" in rusticl
    result["fp64_extension"] = "cl_khr_fp64" in rusticl
    result["rusticl_block_sha256"] = _digest(rusticl)
    return result


def parse_gpu_pci(output: str) -> list[str]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in output.splitlines():
        if line and not line[0].isspace():
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append(current)
    for block in blocks:
        if "VGA compatible controller" in block[0]:
            return [line for line in block if line == block[0] or "Kernel driver" in line]
    return []


def torch_profile() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    backends = {
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_build": torch.version.cuda,
        "hip_build": torch.version.hip,
        "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
        "mkl_available": bool(torch.backends.mkl.is_available()),
        "openmp_available": bool(torch.backends.openmp.is_available()),
    }
    return {
        "available": True,
        "version": torch.__version__,
        "config": torch.__config__.show(),
        "parallel_info": torch.__config__.parallel_info(),
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "backends": backends,
    }


def thread_probe() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    original = torch.get_num_threads()
    torch.manual_seed(42)
    left = torch.randn(1024, 1024)
    right = torch.randn(1024, 1024)
    counts = sorted({1, 2, 4, min(8, os.cpu_count() or 1)})
    rows: list[dict[str, Any]] = []
    try:
        for count in counts:
            torch.set_num_threads(count)
            _ = left @ right
            repetitions: list[float] = []
            for _ in range(5):
                started = time.perf_counter()
                output = left @ right
                repetitions.append(time.perf_counter() - started)
            rows.append(
                {
                    "threads": count,
                    "seconds": repetitions,
                    "median_seconds": statistics.median(repetitions),
                    "checksum": float(output[0, 0]),
                }
            )
    finally:
        torch.set_num_threads(original)
    return {
        "available": True,
        "kind": "diagnostic_fp32_matmul_1024_not_backend_primary_result",
        "rows": rows,
    }


def storage_probe(repo_root: Path, size_mib: int) -> dict[str, Any]:
    if size_mib <= 0:
        return {"attempted": False, "reason": "disabled"}
    block_mib = 8
    count = max(1, size_mib // block_mib)
    byte_count = count * block_mib * 1024 * 1024
    path = repo_root / f".hardware_profile_storage_probe.{os.getpid()}"
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite storage probe path: {path}")
    write_args = [
        "dd",
        "if=/dev/zero",
        f"of={path}",
        f"bs={block_mib}M",
        f"count={count}",
        "oflag=direct",
        "conv=fdatasync",
        "status=none",
    ]
    read_args = [
        "dd",
        f"if={path}",
        "of=/dev/null",
        f"bs={block_mib}M",
        "iflag=direct",
        "status=none",
    ]
    try:
        write = run_command(write_args, timeout=120)
        read = run_command(read_args, timeout=120) if write.get("returncode") == 0 else None
    finally:
        if path.exists():
            path.unlink()
    def rate(item: Mapping[str, Any] | None) -> float | None:
        if not item or item.get("returncode") != 0:
            return None
        elapsed = float(item.get("elapsed_seconds", 0.0))
        return byte_count / elapsed if elapsed > 0 else None
    return {
        "attempted": True,
        "temporary_path": str(path),
        "temporary_path_removed": not path.exists(),
        "bytes": byte_count,
        "direct_io": True,
        "write": write,
        "read": read,
        "write_bytes_per_second": rate(write),
        "read_bytes_per_second": rate(read),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "artifacts" / "hardware_profile.json",
    )
    parser.add_argument("--storage-probe-mib", type=int, default=256)
    parser.add_argument("--skip-storage-probe", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    evidence: dict[str, dict[str, Any]] = {}
    evidence["lscpu"] = run_command(["lscpu", "--json"])
    evidence["lsblk"] = run_command(
        [
            "lsblk",
            "--json",
            "--bytes",
            "-o",
            "NAME,KNAME,PATH,TYPE,SIZE,ROTA,MODEL,SERIAL,FSTYPE,MOUNTPOINTS",
        ]
    )
    evidence["df"] = run_command(
        ["df", "-B1", "--output=source,fstype,size,used,avail,pcent,target", str(REPO_ROOT)]
    )
    evidence["findmnt"] = run_command(["findmnt", "-J", "-T", str(REPO_ROOT)])
    evidence["lspci"] = run_command(["lspci", "-nnk"])
    evidence["clinfo_list"] = run_command(
        ["clinfo", "-l"], env={"RUSTICL_ENABLE": "radeonsi"}
    )
    evidence["clinfo"] = run_command(
        ["clinfo"], env={"RUSTICL_ENABLE": "radeonsi"}
    )
    evidence["vulkan"] = run_command(["vulkaninfo", "--summary"])
    evidence["opengl"] = run_command(["glxinfo", "-B"])
    evidence["sensors"] = run_command(["sensors", "-j"])
    evidence["swapon"] = run_command(
        [
            "swapon",
            "--show=NAME,TYPE,SIZE,USED,PRIO",
            "--bytes",
            "--noheadings",
        ]
    )
    evidence["gcc"] = run_command(["gcc", "--version"])
    evidence["gxx"] = run_command(["g++", "--version"])
    evidence["clang"] = run_command(["clang", "--version"])
    evidence["rustc"] = run_command(["rustc", "--version"])
    evidence["cmake"] = run_command(["cmake", "--version"])
    evidence["system_python"] = run_command(["/usr/bin/python3", "--version"])
    evidence["system_torch"] = run_command(
        [
            "/usr/bin/python3",
            "-c",
            "import torch; print(torch.__version__); print(torch.__config__.show())",
        ]
    )
    evidence["rocminfo"] = run_command(["rocminfo"])
    evidence["blas_alternative"] = run_command(
        ["update-alternatives", "--display", "libblas.so.3-x86_64-linux-gnu"]
    )
    evidence["mesa_packages"] = run_command(
        [
            "dpkg-query",
            "-W",
            "-f=${Package}\\t${Version}\\n",
            "mesa-opencl-icd",
            "mesa-vulkan-drivers",
            "libglx-mesa0",
            "clinfo",
            "vulkan-tools",
            "ocl-icd-libopencl1",
            "libopenblas0-pthread",
        ]
    )

    lscpu = parse_lscpu(evidence["lscpu"])
    meminfo = parse_meminfo()
    try:
        block_devices = json.loads(command_output(evidence["lsblk"]))
    except json.JSONDecodeError:
        block_devices = None
    try:
        sensors = json.loads(command_output(evidence["sensors"]))
    except json.JSONDecodeError:
        sensors = None

    gpu_sysfs = {}
    for name, pattern in {
        "vram_total_bytes": "/sys/class/drm/card*/device/mem_info_vram_total",
        "vram_used_bytes": "/sys/class/drm/card*/device/mem_info_vram_used",
        "busy_percent": "/sys/class/drm/card*/device/gpu_busy_percent",
        "performance_level": "/sys/class/drm/card*/device/power_dpm_force_performance_level",
        "sclk_states": "/sys/class/drm/card*/device/pp_dpm_sclk",
        "mclk_states": "/sys/class/drm/card*/device/pp_dpm_mclk",
    }.items():
        gpu_sysfs[name] = glob_read(pattern)

    profile: dict[str, Any] = {
        "schema_version": "tslm.hardware-profile.v1",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo_root": str(REPO_ROOT),
        "kernel": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "cpu": {
            "model": lscpu.get("Model name"),
            "architecture": lscpu.get("Architecture"),
            "logical_cpus": int(lscpu.get("CPU(s)", 0) or 0),
            "cores_per_socket": int(lscpu.get("Core(s) per socket", 0) or 0),
            "threads_per_core": int(lscpu.get("Thread(s) per core", 0) or 0),
            "sockets": int(lscpu.get("Socket(s)", 0) or 0),
            "numa_nodes": int(lscpu.get("NUMA node(s)", 0) or 0),
            "min_mhz": lscpu.get("CPU min MHz"),
            "max_mhz": lscpu.get("CPU max MHz"),
            "flags": (lscpu.get("Flags") or "").split(),
            "caches": {
                "l1d": lscpu.get("L1d cache"),
                "l1i": lscpu.get("L1i cache"),
                "l2": lscpu.get("L2 cache"),
                "l3": lscpu.get("L3 cache"),
            },
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "thread_probe": thread_probe(),
        },
        "memory": {
            "total_bytes": meminfo.get("MemTotal"),
            "available_bytes": meminfo.get("MemAvailable"),
            "swap_total_bytes": meminfo.get("SwapTotal"),
            "swap_free_bytes": meminfo.get("SwapFree"),
            "swapon": evidence["swapon"],
        },
        "gpu": {
            "pci": parse_gpu_pci(command_output(evidence["lspci"])),
            "rusticl_opencl": parse_clinfo(command_output(evidence["clinfo"])),
            "clinfo_platforms": command_output(evidence["clinfo_list"]).splitlines(),
            "sysfs": gpu_sysfs,
            "rocm_assumed": False,
            "rocminfo_available": bool(
                evidence["rocminfo"].get("available")
                and evidence["rocminfo"].get("returncode") == 0
            ),
        },
        "graphics_compute_stack": {
            "mesa_packages": command_output(evidence["mesa_packages"]).splitlines(),
            "vulkan_summary": command_output(evidence["vulkan"]),
            "opengl_summary": command_output(evidence["opengl"]),
        },
        "storage": {
            "block_devices": block_devices,
            "filesystem": command_output(evidence["df"]),
            "mount": command_output(evidence["findmnt"]),
            "sequential_probe": storage_probe(
                REPO_ROOT, 0 if args.skip_storage_probe else args.storage_probe_mib
            ),
        },
        "toolchain": {
            "python": {
                "version": sys.version,
                "executable": sys.executable,
            },
            "system_python": {
                "version": command_output(evidence["system_python"]).strip(),
                "torch_available": evidence["system_torch"].get("returncode") == 0,
                "torch_probe": evidence["system_torch"],
            },
            "gcc": command_output(evidence["gcc"]).splitlines()[:1],
            "gxx": command_output(evidence["gxx"]).splitlines()[:1],
            "clang": command_output(evidence["clang"]).splitlines()[:1],
            "rustc": command_output(evidence["rustc"]).splitlines()[:1],
            "cmake": command_output(evidence["cmake"]).splitlines()[:1],
            "torch": torch_profile(),
            "blas_alternative": command_output(evidence["blas_alternative"]),
        },
        "power_thermal": {
            "sensors": sensors,
            "thermal_zones": glob_read("/sys/class/thermal/thermal_zone*/temp"),
            "powercap": glob_read("/sys/class/powercap/**/energy_uj"),
        },
        "command_evidence": evidence,
    }
    profile["profile_id"] = stable_hash(profile)
    write_json_atomic(args.output, profile)
    print(json.dumps({"output": str(args.output), "profile_id": profile["profile_id"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
