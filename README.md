# TS-LM Genesis

TS-LM Genesis is an audit-first, hardware-aware platform for testing whether
verifier-grounded semantic-orbit objectives reduce correctness flips across
lawful representations. Genesis v0 isolates the objective: both arms use the
same conventional decoder transformer; only Model B receives the preregistered
auxiliary objectives and small reported heads.

This repository begins from scratch. Historical TS repositories are evidence
sources, not dependencies to mutate, and historical results remain explicitly
labelled until reproduced here.

The current sprint builds and smokes the platform only. It does not run or claim
results from a large training campaign.

## Sprint outcome

- Historical evidence is locked by commit/blob/hash in
  `docs/HISTORICAL_LLM_AUDIT.md`.
- The local i7-7700K/RX 480 machine is measured in
  `docs/HARDWARE_PROFILE.md`.
- Full forward/backward/AdamW benchmarking selected PyTorch CPU eager; see
  `docs/BACKEND_BENCHMARK_REPORT.md`.
- A leakage-aware 4,096/8,192/16,384 tokenizer study selected the 4,096 BPE;
  see `docs/TOKENIZER_DATA_STUDY.md`.
- Model A/B, objectives, held-outs, metrics, and kill conditions are frozen in
  `docs/GENESIS_V0_DESIGN.md` and `configs/genesis_v0_*.json`.
- A tiny paired overfit/resume/EXODUS adapter smoke passed; it carries no
  scientific claim. See `docs/SMOKE_REPORT.md`.

The formal v0 configs deliberately declare `executable: false` until a licensed
natural-data manifest is acquired and hash-locked. No large corpus or model was
downloaded and no large training run was started.

## Environment

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.11.0
.venv/bin/pip install -e '.[dev]'
```

Python 3.12 and PyTorch 2.11 CPU are the frozen sprint environment. All
experiment/config JSON files require a sibling SHA-256 lock and are rejected if
the bytes drift.

## Auditable commands

```bash
# Hardware receipt
.venv/bin/python scripts/profile_hardware.py \
  --storage-probe-mib 256 \
  --output artifacts/hardware_profile.json

# Full-step backend evidence
.venv/bin/python scripts/benchmark_backends.py \
  --config benchmarks/backend_shootout_v1.json \
  --output artifacts/backend_benchmark/results.json \
  --verify-only

# Test suite
.venv/bin/pytest -q
git diff --check
git fsck --no-dangling
```

Historical-audit, tokenizer-study, and smoke commands require the clean
read-only EXODUS snapshot. Their exact invocations are in
`docs/SPRINT_REPORT.md`; the snapshot must resolve tag
`exodus-phase3-orbit-observer-v1` to commit
`8c8770dfedab4767fc3145ccf37d212ba969d0ac`.

## Package layout

```text
src/tslm/
  config.py       strict JSON and hash locks
  model.py        matched conventional decoder
  objectives.py   next-token/orbit/verifier/tension/decomposition losses
  data.py         record manifests and leakage validation
  tokenizer.py    hash-checked tokenizer wrapper
  training.py     deterministic steps and exact resume
  evaluation.py   metrics and pinned EXODUS adapter
  receipts.py     canonical experiment receipts
```

Generated training/checkpoint binaries are ignored. Compact result JSON,
receipts, frozen configs, tokenizer artifacts, and source/data hashes are
tracked. Never use smoke metrics as a capability result.
