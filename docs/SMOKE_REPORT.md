# Minimal end-to-end smoke report

Status: completed 2026-07-20. This run proves plumbing only. It is not a pilot,
an effect estimate, or evidence for/against the Genesis claim.

## Frozen scope

The smoke harness was committed at `cd6e9d0` before execution. Baseline config
SHA-256 was `1f56b0c934adfc0e885f534911876e718f3ed0101fa9549f9e5768ed418d4353`;
TS-objective config SHA-256 was
`ff8a9064a3e3491b536a8cb2ff343f0c808690e65a722db36e94e04ae46ab2cb`.
Both explicitly set `scientific_claim_allowed: false`.

Both arms used seed 424242, the same 4,096 tokenizer, the same ten-row ×
64-token tensor, two decoder layers of width 64, two semantic tasks, 40 steps,
AdamW LR 0.003, and no dropout. Shared trunk size was 348,800 parameters. The TS
arm added 260 parameters for its verifier/tension heads.

The read-only EXODUS adapter constructed five cases for each of two Boolean-DAG
semantic tasks:

- canonical correct and lexical correct representations;
- a type-valid but verifier-wrong structural response;
- a schema-invalid adjudicator response;
- a correct, reverified cheap decomposition.

Targets were assigned only after the pinned observer/evaluator checked each
response. Orbit pairs and full/decomposition pairs retained their semantic task
IDs. Input tensor SHA-256 was
`655604d86c21fb4241a9493e1cb99a93c0f32848694425e469098d6413e29847`;
shifted-label tensor SHA-256 was
`6010b299cc5b1cb2bf5262c1aeae6e7c077e2a5e4bf5832b85b90bd159456c6f`.

## Training plumbing result

| Arm | Initial next-token loss | Final next-token loss | Ratio | Continuous wall time | Exact resume state |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline | 8.33418 | 1.12603 | 0.1351 | 1.233 s | `b544184f…ad0472` |
| TS objective | 8.33418 | 1.16365 | 0.1396 | 1.192 s | `10e40ec…25b18` |

Both passed the preregistered deliberate-overfit gate (ratio ≤ 0.8). For each
arm, a separate run stopped after step 20, saved model, optimizer, RNG, config
hash, step, and fixed-sampler state, loaded into a fresh process state, and
continued to step 40. Its final model-and-optimizer hash exactly equalled the
uninterrupted path. This is the resume check; the displayed loss difference
between arms is not a comparison result.

Local ignored checkpoints and their receipts were:

| Checkpoint | SHA-256 | Bytes |
| --- | --- | ---: |
| Baseline step 20 | `2871b090…545f66` | 4,225,798 |
| Baseline final | `c9e38b26…260073` | 4,225,102 |
| TS step 20 | `331ad1f3…6b2bf` | 4,234,130 |
| TS final | `6df1601c…01c17` | 4,233,306 |

The binaries remain under ignored `checkpoints/smoke/`; the tracked receipts
retain their exact hashes, sizes, commands, configs, and state hashes.

## EXODUS evaluation-adapter result

The evaluator loaded both final checkpoints and presented the exact same 24
cases per arm: one held-away task from each of six EXODUS families, three full
orbit slots, and one cheap decomposition. Before model evaluation, oracle
self-checks passed on one task per family across canonical, lexical, structural,
and adjudicator slots.

Both tiny overfit models produced **0/24 exact answers**. Baseline produced 17/24
schema-valid but wrong responses; the TS arm produced 3/24 schema-valid but
wrong responses. Consequently both report zero correctness flips and zero
repair/regression events because every answer was wrong. Those zeroes are not
stability or safety evidence: a consistently wrong model trivially has no
correctness flip. No accuracy gate was applied by design.

The adapter smoke establishes only that generation, tolerant schema observation,
surface-answer decoding, exact semantic verification, orbit grouping,
false-accept accounting, calibration code, and decomposition repair/regression
accounting execute end to end.

## Receipts and commands

- Training result SHA-256:
  `05ed9ee16f2ab3b635ab1f84727296867c6437685a222f1fdfedef0ae1d6e3b7`.
- Training receipt ID:
  `02a79c3f52c318ade39f4e571aa1a0a2cbb404ffec3ad4a1a543cc09caa5bf23`.
- Evaluation result SHA-256:
  `79a50c02142a035471ec861fddb75948a5fecbcb62d61d703bdd5a246c704837`.
- Evaluation receipt ID:
  `e786e1ea7cb4bb8be3e4cb563c778dd4ef6f859f6ed6e39dc21df76c4469f1ac`.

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

## Claim boundary

No capability claim, objective benefit claim, natural-language claim,
calibration claim, or architecture claim follows from this smoke. Its only
successful outcomes are deterministic wiring, deliberate local overfit, exact
checkpoint resume, and execution of the pinned verifier adapter.
