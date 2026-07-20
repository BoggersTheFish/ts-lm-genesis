# Backend benchmark report

Status: measured 2026-07-20 on the machine in `docs/HARDWARE_PROFILE.md`.
Configuration `benchmarks/backend_shootout_v1.json` was hash-locked and committed
at `0d1ef40` before execution. Config SHA-256 is
`5a54ac968b78f70299fcb334f2d7d25f4950870987f1f590bbe84f5eaca34ac9`;
the complete result JSON SHA-256 is
`8032ca66f20e92681c82aaf0b0a6f85401177cda4dc8c3a1411dbfae2cb1cef2`.

## Decision

**Genesis v0 selects PyTorch 2.11 CPU eager with four intra-op threads and one
inter-op thread.** Compiled CPU is numerically acceptable, but it lost six of
eight steady-state comparisons and added 11.2–16.1 seconds to the cold step.
At the most relevant measured shape (~20M parameters, context 256), eager
delivered 1,849.75 tokens/s versus compiled's 1,764.73 tokens/s while using less
peak host memory. No RX 480 backend qualified for this comparison, so no GPU
backend is accepted.

This is a backend decision for the measured model family and local environment,
not a claim that eager execution is universally faster.

## Method

Each case used the same conventional full-causal-softmax decoder in
`src/tslm/model.py`, tied token/LM-head weights, vocabulary 4,096, learned
positions, FP32, batch two, AdamW (`lr=3e-4`, betas 0.9/0.95, weight decay
0.01), seed 20260720, and deterministic PyTorch algorithms. Four shapes were
instantiated and checked against frozen parameter counts: 1,214,720;
5,052,928; 9,595,520; and 20,030,080 parameters.

The timed unit was a complete step:

1. materialize/clone input and target batches on CPU;
2. full decoder forward pass;
3. next-token cross-entropy;
4. complete backward pass;
5. AdamW parameter update.

It was not an isolated matrix multiplication. Every case had two warm-up steps
and five steady-state repetitions. The first compiled step includes graph
capture/code generation. Each case ran in a fresh process and a fresh Inductor
cache. Peak process RSS therefore does not leak across shapes. Save/load timing
used a model-plus-optimizer checkpoint, followed by exact tensor equality.

## Throughput results

Median of five steady-state repetitions; ratio is compiled/eager.

| Shape | Context | Eager tok/s | Compiled tok/s | Ratio | Eager latency | Compiled latency | Compiled cold step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ~1M | 128 | 13,101.48 | 14,463.02 | 1.104× | 19.54 ms | 17.70 ms | 14.704 s |
| ~1M | 256 | 15,983.97 | 15,714.73 | 0.983× | 32.03 ms | 32.58 ms | 11.220 s |
| ~5M | 128 | 5,017.76 | 5,196.59 | 1.036× | 51.02 ms | 49.26 ms | 12.974 s |
| ~5M | 256 | 5,919.69 | 5,708.07 | 0.964× | 86.49 ms | 89.70 ms | 13.167 s |
| ~10M | 128 | 2,899.40 | 2,820.82 | 0.973× | 88.29 ms | 90.75 ms | 14.837 s |
| ~10M | 256 | 3,379.78 | 3,286.13 | 0.972× | 151.49 ms | 155.81 ms | 15.012 s |
| ~20M | 128 | 1,519.50 | 1,512.17 | 0.995× | 168.48 ms | 169.29 ms | 15.994 s |
| ~20M | 256 | 1,849.75 | 1,764.73 | 0.954× | 276.79 ms | 290.13 ms | 16.138 s |

Context 256 has higher tokens/s despite higher step latency because it amortizes
fixed overhead across twice as many tokens. The benchmark does not imply that
longer context is cheaper per step.

## Memory and checkpoint I/O

| Shape/context | Eager peak host RSS | Compiled peak host RSS | Eager save/load | Compiled save/load |
| --- | ---: | ---: | ---: | ---: |
| ~1M / 128 | 0.369 GiB | 0.474 GiB | 10.76 / 7.41 ms | 10.70 / 7.61 ms |
| ~1M / 256 | 0.370 GiB | 0.475 GiB | 11.22 / 7.65 ms | 10.82 / 7.07 ms |
| ~5M / 128 | 0.567 GiB | 0.675 GiB | 32.21 / 25.53 ms | 30.89 / 23.68 ms |
| ~5M / 256 | 0.577 GiB | 0.686 GiB | 30.47 / 18.55 ms | 30.68 / 15.30 ms |
| ~10M / 128 | 0.778 GiB | 0.897 GiB | 55.37 / 39.57 ms | 56.37 / 39.98 ms |
| ~10M / 256 | 0.790 GiB | 0.909 GiB | 55.40 / 39.64 ms | 62.60 / 31.70 ms |
| ~20M / 128 | 1.271 GiB | 1.413 GiB | 110.01 / 78.00 ms | 110.44 / 87.64 ms |
| ~20M / 256 | 1.293 GiB | 1.406 GiB | 111.32 / 82.13 ms | 109.97 / 74.77 ms |

Checkpoint sizes and hashes are in the result artifact for every case. Peak
VRAM is recorded as null/not applicable because both accepted candidates were
CPU-only; it was not inferred as zero.

## Numerical parity

Every compiled case was compared with an eager one-step reference from the same
initial weights and batch. Across all cases:

- maximum loss absolute error: `9.5367431640625e-7`;
- maximum gradient absolute error: `7.078051567077637e-8`;
- minimum aggregate gradient cosine: `0.9999999999997407`;
- maximum post-AdamW parameter absolute error: `8.863024413585663e-5`.

All passed the frozen tolerances. The larger post-update maximum despite very
small gradient error is consistent with Adam's scale sensitivity near tiny
second moments; it remains below the preregistered `1e-4` bound. All checkpoint
round trips passed exact tensor equality.

## Candidate disposition

| Candidate | Disposition | Reason |
| --- | --- | --- |
| PyTorch CPU eager | **Selected** | Available, deterministic, parity reference, and best representative steady-state throughput |
| PyTorch CPU compiled/Inductor | Working, not selected | Passed parity; six of eight steady cases slower, substantial cold compile cost, higher peak RAM |
| tinygrad CPU | Not included | Optional dependency and a frozen/validated Genesis decoder adapter were not installed; the sprint did not mutate the environment to force an optional arm |
| tinygrad RX 480 | Not included | No validated complete forward/backward/AdamW/data-movement path on this machine |
| TensionForge RX 480 | Not included | Historical repository has kernel and Ten-SON paths, not a complete conventional decoder training adapter; isolated matmul is inadmissible |

The RX 480's OpenCL and Vulkan visibility is not backend acceptance. A future
adapter must reproduce the same complete work, pass numerical bounds, include
movement, and exceed the eager CPU tokens/s under matched shape/batch/context.

## Receipts and reproduction

The aggregate file `artifacts/backend_benchmark/results.json` contains all raw
latencies, losses, memory values, checkpoint hashes/times, subprocess command
records, environment data, and 16 verified receipts. The same receipts are
materialized under `artifacts/backend_benchmark/receipts/`.

```bash
.venv/bin/python scripts/benchmark_backends.py \
  --config benchmarks/backend_shootout_v1.json \
  --output artifacts/backend_benchmark/results.json

.venv/bin/python scripts/benchmark_backends.py \
  --config benchmarks/backend_shootout_v1.json \
  --output artifacts/backend_benchmark/results.json \
  --verify-only
```

Rerunning changes timing evidence and therefore produces new receipt IDs; the
frozen work, seeds, model shapes, and validation rules remain the same.
