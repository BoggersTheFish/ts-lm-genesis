# TS-LM Genesis sprint report

Date: 2026-07-20 (Europe/London). Scope: first auditable,
hardware-aware, from-scratch research platform; no large corpus/model download
and no large training run.

## Outcome

All requested sprint milestones are implemented and locally verified.

| Milestone | Result |
| --- | --- |
| A — historical audit | Seven clean, non-writable snapshots pinned by commit/blob/SHA-256; required EXODUS tag/commit verified |
| B — hardware audit | CPU/RAM/RX 480/Mesa/OpenCL/Vulkan/storage/toolchain/BLAS/thermal receipt and report |
| C — backend shootout | 16 complete-step cases; CPU eager selected; no GPU accepted |
| D — tokenizer/data | 1,920-record leakage-aware sample; 4,096 BPE selected over 8,192/16,384 |
| E — v0 design | Model A/B, held-outs, metrics, thresholds, and primary kill condition preregistered |
| F — smoke | Paired overfit, exact step-20 resume, receipts, and pinned EXODUS evaluation adapter passed |
| G — future branches | Tension-attention, Ten-SON workspace, and hybrid designs written; none trained |

Formal `genesis_v0_*` configs remain `executable: false` until a licensed
natural-data manifest is acquired, hashed, and benchmarked. This is an
intentional scientific gate, not missing sprint work.

## Repository and historical-source checks

Genesis began as an unborn empty `main` repository with origin
`https://github.com/BoggersTheFish/ts-lm-genesis.git`; the remote had no refs.
No `AGENTS.md` governed the worktree. Historical repositories were cloned with
LFS smudging disabled into `/tmp/tslm-genesis-audit.oZxSiC`, then made
non-writable. Their final clean heads are recorded in
`artifacts/historical_audit/source_manifest.json`.

The pinned EXODUS reference was independently checked both at audit and every
adapter invocation:

```text
tag:    exodus-phase3-orbit-observer-v1
commit: 8c8770dfedab4767fc3145ccf37d212ba969d0ac
tasks:  c4da89c5e0c79d7ebad3e398f3cea1257d409a89a3c4d73dadf55497d29f7c89
```

No historical worktree was modified. The source manifest records every cited
Git blob plus SHA-256, including the older TensionLM README revision. The later
matched-attention pilot is explicitly marked weaker local provenance because
its directory is not a valid Git repository.

## Historical conclusions

- The reported 1.1M sigmoid-tension result (57.7 versus 57.8 WikiText-2 PPL)
  established approximate parity, not superiority, and changed receptive field
  and oscillation as well as normalization.
- The cleanest later three-seed match instantiated 13,573,894 parameters per
  arm despite a “22M” label. Mean validation PPL was 537.847747 tension versus
  538.130084 softmax; its own verdict was no capability edge.
- Logic → language → mathematics training catastrophically forgot earlier
  domains. Ten-percent logic replay retained narrow transitivity (2/3) but only
  4/23 overall and no broad mathematics.
- CPU top-layer repair improved TAC-style results, but shuffled controls
  recovered much of the gain, showing format/domain adaptation. Arithmetic
  remained 1/40 in the larger repair evaluation.
- Ten-SON strongly solved delayed recall (0.9896) but failed its 98% copy gate
  (0.2305). Shuffling slot tensions left recall at 100%, so slot-specific causal
  assignment was not established.
- TensionForge reached small FP32 parity errors, but complete recurrent steps
  achieved only 0.047–0.060× CPU throughput because of thousands of launches.
- TSLC is a bounded deterministic compiler and valuable verifier fixture, not a
  general language model.
- EXODUS documented 156 correctness-flip pairs, 615 schema-instability tasks,
  repairs and regressions, plus major parser/backend confounds. It supplies the
  strongest basis for Genesis supervision and splitting.

The full architecture, parameter, tokenizer, sequence, dataset, loss, hardware,
benchmark, checkpoint, repair/control, ablation, confound, and reusable-code
audit is in `docs/HISTORICAL_LLM_AUDIT.md`.

## Measured hardware and backend throughput

The local reference is an Intel i7-7700K (4 cores/8 threads, AVX2/FMA, 8 MiB
L3), 31.29 GiB RAM plus 2 GiB swap, and an 8 GiB RX 480. Mesa 25.2.8 exposes
Rusticl OpenCL 3.0/OpenCL C 1.2 and RADV Vulkan; PyTorch 2.11.0+cpu exposes
oneMKL 2024.2 and oneDNN 3.10.2, with neither HIP nor CUDA. The project SSD
measured 338.0 MB/s sequential write and 344.6 MB/s read in a 256 MiB direct-I/O
probe. Four PyTorch threads beat eight in the diagnostic CPU matrix multiply.

Complete forward/backward/AdamW/data-materialization throughput (median of five):

| Parameters/context | CPU eager | CPU compiled | Compiled/eager |
| --- | ---: | ---: | ---: |
| 1.21M / 128 | 13,101.48 tok/s | 14,463.02 | 1.104× |
| 1.21M / 256 | 15,983.97 | 15,714.73 | 0.983× |
| 5.05M / 128 | 5,017.76 | 5,196.59 | 1.036× |
| 5.05M / 256 | **5,919.69** | 5,708.07 | 0.964× |
| 9.60M / 128 | 2,899.40 | 2,820.82 | 0.973× |
| 9.60M / 256 | 3,379.78 | 3,286.13 | 0.972× |
| 20.03M / 128 | 1,519.50 | 1,512.17 | 0.995× |
| 20.03M / 256 | 1,849.75 | 1,764.73 | 0.954× |

Compiled cold steps cost 11.2–16.1 seconds and used more peak RAM. All parity
gates passed (maximum loss error `9.54e-7`, gradient error `7.08e-8`, minimum
cosine `0.9999999999997407`, post-AdamW parameter error `8.87e-5`). CPU eager,
four/one threads, is selected. tinygrad lacked a frozen full-decoder adapter;
TensionForge lacked a conventional decoder path. No RX 480 path was benchmarked
on inadmissible isolated matmul evidence, and no GPU was accepted.

## Tokenizer and data decision

The versioned 2.46 MB sample contains generated English, parse-checked Python,
verified mathematics, TSLC-interface text, and all six EXODUS families. All
representations of one task share a leakage group and split. The 4,096/8,192/
16,384 eval tokens per character were 0.39867/0.39285/0.39056; matched tiny
full-step throughput was 16,728.24/12,180.44/6,637.31 tok/s. The 4,096 BPE is
selected, exact SHA-256
`baf2443361c1904e6b9f5212385d6fec1f5f46a9ef7175b17b52b58f2aa7b1f7`.

The first tokenizer attempt stopped because the original compact fixture could
form only 2,413 entries; no padded/fake 4,096 result was accepted. A bounded
opaque identifier ledger fixed capacity. A later validation found the initial
hash sample omitted finite-constraint eval coverage; results were discarded,
EXODUS selection was stratified without crossing leakage groups, and the final
study was rerun. Both incidents and the licensing `NOASSERTION` on EXODUS-derived
text are reported in `docs/TOKENIZER_DATA_STUDY.md`.

## Exact Genesis v0 recommendation and budget

Use the two frozen v0 configs as the design source:

```text
backend:       PyTorch CPU eager, FP32, 4 intra-op / 1 inter-op thread
tokenizer:     4,096 ByteLevel BPE (hash above)
trunk:         6 layers, d_model 256, 8 heads, d_ff 768, context 256
attention:     conventional full causal softmax; no sigmoid tension
parameters:    A 5,052,928; B 5,053,956 (1,028 reported aux params)
batch/seed:    batch 2; seeds 11, 23, 37
tokens:        25,165,824 per arm/seed (49,152 steps)
optimizer:     AdamW, peak 3e-4, min 3e-5, 1,024 warm-up, cosine,
               betas 0.9/0.95, weight decay 0.1, clip 1.0
checkpoint:    final step 49,152 is primary
```

Model B weights next/orbit/verifier/tension/decomposition losses
1.0/0.1/0.2/0.1/0.1. Success requires the upper paired 95% CI for B-minus-A
held-out flip rate below zero and at least a two-point absolute reduction, with
one-point non-inferiority margins for verifier accuracy and false accepts.
Finite constraint, structural/adjudicator transformations, symbol palettes, and
semantic IDs are held out as preregistered.

At the measured matched-shape 5,919.69 tok/s, raw steps take 70.9 minutes.
Including conservative evaluation/checkpoint and Model-B overhead gives about
85 minutes per A run and 98 minutes per B run, approximately 9.2 CPU hours for
all six runs. A final-manifest throughput confirmation is mandatory; no formal
run was started.

## Smoke result and boundary

Both 40-step smoke arms reduced next-token loss to 13.5–14.0% of initial and
resumed from step 20 to the exact uninterrupted model+optimizer hash. The pinned
adapter evaluated the same 24 cases per arm and passed its oracle self-check.
Both models were 0/24 exact; zero flip/repair values are therefore trivial
consistent-wrong outputs. The smoke supports only plumbing.

## Primary executed command ledger

Environment:

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
.venv/bin/pip install -e '.[dev]'
```

Historical snapshots and evidence:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none https://github.com/BoggersTheFish/TensionLM.git /tmp/tslm-genesis-audit.oZxSiC/TensionLM
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none https://github.com/BoggersTheFish/Ten-SON-LM.git /tmp/tslm-genesis-audit.oZxSiC/Ten-SON-LM
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none https://github.com/BoggersTheFish/TensionForge.git /tmp/tslm-genesis-audit.oZxSiC/TensionForge
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none https://github.com/BoggersTheFish/ts-chat-language.git /tmp/tslm-genesis-audit.oZxSiC/ts-chat-language
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none https://github.com/BoggersTheFish/BoggersTheAI.git /tmp/tslm-genesis-audit.oZxSiC/BoggersTheAI
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none https://github.com/BoggersTheFish/TS-Benchmarks.git /tmp/tslm-genesis-audit.oZxSiC/TS-Benchmarks
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none https://github.com/BoggersTheFish/ts-exodus.git /tmp/tslm-genesis-audit.oZxSiC/ts-exodus
chmod -R a-w /tmp/tslm-genesis-audit.oZxSiC

.venv/bin/python scripts/audit_historical.py \
  --snapshot-root /tmp/tslm-genesis-audit.oZxSiC \
  --supplemental-root /home/boggersthefish/Desktop/ts-proof-ranker \
  --output artifacts/historical_audit/source_manifest.json
```

Measurements and study:

```bash
.venv/bin/python scripts/profile_hardware.py --storage-probe-mib 256 --output artifacts/hardware_profile.json

.venv/bin/python scripts/benchmark_backends.py \
  --config benchmarks/backend_shootout_v1.json \
  --output artifacts/backend_benchmark/results.json
.venv/bin/python scripts/benchmark_backends.py \
  --config benchmarks/backend_shootout_v1.json \
  --output artifacts/backend_benchmark/results.json \
  --verify-only --export-receipts

.venv/bin/python scripts/build_tokenizer_sample.py \
  --config configs/tokenizer_study_v1.json \
  --exodus-root /tmp/tslm-genesis-audit.oZxSiC/ts-exodus \
  --sample-output data/tokenizer_sample/tokenizer_sample_v1.jsonl \
  --manifest-output data/manifests/tokenizer_sample_v1.json \
  --artifacts-dir artifacts/tokenizer_study
```

The tokenizer command was invoked three times: the 2,413-entry failure, a
successful but later invalidated unstratified study, and the final stratified
study. Only the final hashes are tracked.

Smoke:

```bash
.venv/bin/python scripts/train_smoke.py \
  --baseline-config configs/smoke_baseline.json \
  --ts-config configs/smoke_ts_objective.json \
  --exodus-root /tmp/tslm-genesis-audit.oZxSiC/ts-exodus \
  --checkpoint-dir checkpoints/smoke \
  --output artifacts/smoke/training_results.json \
  --receipt artifacts/smoke/training_receipt.json

.venv/bin/python scripts/evaluate_smoke.py \
  --baseline-config configs/smoke_baseline.json \
  --ts-config configs/smoke_ts_objective.json \
  --exodus-root /tmp/tslm-genesis-audit.oZxSiC/ts-exodus \
  --checkpoint-dir checkpoints/smoke \
  --training-results artifacts/smoke/training_results.json \
  --output artifacts/smoke/evaluation_results.json \
  --receipt artifacts/smoke/evaluation_receipt.json
```

Final checks and publication:

```bash
.venv/bin/pytest -q
.venv/bin/python scripts/benchmark_backends.py --config benchmarks/backend_shootout_v1.json --output artifacts/backend_benchmark/results.json --verify-only
git diff --check
git fsck --no-dangling
git status --short --branch
git push -u origin main
```

Hardware JSON contains every underlying probe command, return code, duration,
and output hash. Backend JSON contains all 16 child commands and output hashes.
Each acquisition/training/evaluation action has its own exact receipt command.

## File and commit ledger

`artifacts/sprint_manifest.json` is generated after this report. It records
every tracked file's path, byte count, Git blob, and SHA-256; every frozen config
and lock; every standalone and embedded receipt verification; and the complete
reverse commit log. Major pre-seal commits are:

| Commit | Purpose |
| --- | --- |
| `d69f5e6a343d82797b7f2d69895725627bd214f0` | Historical audit and hardware profile |
| `0d1ef40341eb799989dcbd99574bd5d011d4d2cd` | Freeze backend benchmark |
| `c67c4a80191ca7f040c527a2d19b271db5b0e3f9` | Backend evidence and CPU selection |
| `bfe27fff0a8928a6763eeb20153a47c2276fd4ef` | Freeze tokenizer/data study |
| `a19fb66ed0b2b0532908ec14716af900f50c98bf` | Real-capacity tokenizer fixture correction |
| `972fc6dea1dc6f253605dcbbda62ce093ebd4825` | EXODUS eval stratification correction |
| `38434836d51b91445c41e89db26eb28b8d195985` | Tokenizer/data results |
| `b6cac35debb4689c93151a4a96b16f3ebbbfa6a9` | Genesis v0 preregistration |
| `cd6e9d092fcd472b12436e6eb39c8e87d3dac68b` | Objective/training/evaluation smoke implementation |
| `8210429a84fb43d1ae35b807ada1f06bd3eee30d` | Smoke evidence |

The final documentation and manifest seal commits follow these and are reported
by Git/push at handoff. All staging used explicit paths; `git add .` was never
used.

## Required stop

The sprint stops here. No large acquisition, no formal v0 run, no tension
attention training, no Ten-SON language run, and no hybrid run has begun.
