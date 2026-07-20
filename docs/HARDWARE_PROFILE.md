# Hardware profile

Status: measured locally on 2026-07-20 20:37:06 UTC. The machine-readable
source is `artifacts/hardware_profile.json` (profile ID
`34e2a7d328005f07fe27835fb52443718762aff34c70c690dd98029e6e796710`, file
SHA-256 `410d94e412b3ecde5c6bc8e01ed516642c95967983d3157b6c1a0f4d4c7dee6a`).
Readings are observations of this machine at capture time, not vendor-spec
substitutes.

## CPU and memory

| Item | Measured value |
| --- | --- |
| CPU | Intel Core i7-7700K at 4.20 GHz; one socket, four physical cores, eight SMT threads |
| Frequency interface | 800–4,500 MHz; Intel P-state, boost exposed |
| ISA relevant to training | SSE through SSE4.2, FMA, AVX, AVX2, BMI1/2, AES; no AVX-512 |
| L1 data / instruction | 32 KiB per core / 32 KiB per core (128 KiB each aggregate) |
| L2 | 256 KiB per core (1 MiB aggregate) |
| L3 | 8 MiB shared |
| NUMA | One node, CPUs 0–7 |
| RAM | 33,605,263,360 bytes (31.29 GiB); 29,606,662,144 bytes available at capture |
| Swap | 2,147,479,552-byte `/swapfile`; 10,399,744 bytes used at capture |

The process affinity covered all eight logical CPUs. PyTorch defaulted to four
intra-op and four inter-op threads. A diagnostic 1024×1024 FP32 matrix multiply
(not the backend-selection result) had median latencies of 18.21 ms at one
thread, 9.27 ms at two, 5.12 ms at four, and 6.03 ms at eight. Four threads are
therefore the initial benchmark setting; the full-step shootout must confirm it
for transformer work.

## RX 480 and graphics/compute stack

| Item | Measured value |
| --- | --- |
| PCI device | AMD Ellesmere `1002:67df`, MSI Radeon RX 480 Gaming X 8 GB |
| Kernel driver | `amdgpu` |
| VRAM | 8,589,934,592 bytes (8 GiB); discrete, not unified |
| Compute units / maximum clock | 36 CUs / 1,303 MHz |
| OpenCL | Mesa Rusticl platform, OpenCL 3.0 device, OpenCL C 1.2 compiler |
| OpenCL limits | 2 GiB maximum single allocation, 64 KiB local memory, work-group maximum 1,024 |
| Floating point exposure | `cl_khr_fp16` exposed; no `cl_khr_fp64` on the Rusticl GPU device |
| Mesa/Rusticl driver | Mesa `25.2.8-0ubuntu0.24.04.2` |
| Vulkan | Loader 1.3.275; RADV Polaris10 device API 1.4.318, Mesa 25.2.8 |
| OpenGL | Direct rendering, OpenGL 4.6, radeonsi/ACO, Mesa 25.2.8 |

`clinfo` also exposes PoCL 5.0 for the CPU and an AMD APP 3581 platform, but the
Rusticl device is the identified RX 480 path. `rocminfo` is absent, the installed
PyTorch build has neither HIP nor CUDA, and this audit makes no ROCm-support
assumption. OpenCL/Vulkan visibility alone does not qualify the GPU for Genesis
training.

## Storage

| Device | Layout and role |
| --- | --- |
| SanDisk Ultra II 480 GB SSD | 480,103,981,056 bytes; non-rotational; root is ext4 on `/dev/sda2` |
| Seagate ST1000DM010 1 TB HDD | 1,000,204,886,016 bytes; rotational; NTFS partition mounted at `/mnt/ts-data` |

The Genesis worktree is on the SSD. At capture, the root filesystem had
133,780,254,720 bytes free. A 256 MiB direct-I/O sequential probe in the Genesis
worktree measured 338,024,062 B/s write and 344,618,842 B/s read. The temporary
probe file was removed. This is a single short receipt intended for capacity
planning, not a storage-product benchmark; long-run and random-I/O performance
remain unmeasured.

## Software and numerical libraries

| Component | Measured value |
| --- | --- |
| Kernel | Linux 6.17.0-35-generic, x86-64 |
| Project Python | CPython 3.12.3 in `.venv` |
| System Python | CPython 3.12.3; PyTorch not installed there |
| GCC / G++ | 13.3.0 |
| Clang / Rust | Not installed |
| CMake | 3.28.3 |
| Genesis PyTorch | 2.11.0+cpu, commit `70d99e998b4955e0049d13a98d77ae1b14db1f45` |
| PyTorch BLAS | Intel oneMKL 2024.2 |
| PyTorch oneDNN | MKL-DNN/oneDNN 3.10.2 |
| PyTorch CPU dispatch | AVX2; OpenMP enabled; MKL, oneDNN and LAPACK enabled |
| System BLAS alternative | OpenBLAS pthread 0.3.26 |

The project environment is isolated from the system interpreter. The exact CPU
wheel was installed from the PyTorch CPU wheel index; it reports `USE_ROCM=OFF`,
`USE_CUDA=0`, and no GPU runtime.

## Power and thermal snapshot

Safe sensor reads at the final capture showed CPU package 37 °C, RX 480 edge
58 °C, RX 480 board power about 29.0 W, fan 831 RPM, GPU power cap 180 W, and
GPU performance policy `auto`. No readable RAPL/powercap energy counter was
exposed. These are idle/post-probe snapshots; benchmark receipts must capture
their own before/after readings if thermal drift matters.

## Backend eligibility boundary

No backend is selected by this profile. PyTorch CPU eager and compiled are
available for the required full-step shootout. The RX 480 is visible through
Rusticl and RADV, but it is accepted only if an end-to-end, numerically checked
training step—including movement and optimizer update—beats the matched CPU
reference. Historical TensionForge parity and performance remain historical
until separately reproduced or explicitly labelled.

## Reproduction command

```bash
.venv/bin/python scripts/profile_hardware.py \
  --storage-probe-mib 256 \
  --output artifacts/hardware_profile.json
```

The JSON retains the command, return code, elapsed time, output or bounded
output excerpt, and SHA-256 of complete stdout/stderr for each external probe.
