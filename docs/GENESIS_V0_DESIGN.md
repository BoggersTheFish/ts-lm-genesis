# Genesis v0 design and preregistration

## Claim under test

The first Genesis experiment tests one claim:

> A transformer trained with verifier-grounded semantic-orbit objectives has
> fewer correctness flips on unseen lawful representations than a
> parameter-matched next-token-only transformer trained on the same tokens.

It does not test sigmoid tension attention, recurrent workspaces, broad natural
language reasoning, or attention-based explanations. Architecture is held
conventional so the training objective is the isolated variable.

## Exact recommended configuration

Both arms use the selected PyTorch 2.11 CPU eager backend (four intra-op/one
inter-op threads), FP32, the measured 4,096 ByteLevel BPE, context 256, batch
two, and a six-layer decoder of width 256, eight heads, FFN width 768, full
causal softmax attention, learned positions, GELU, pre-LayerNorm, dropout 0.1,
and tied token/LM-head weights. The shared trunk has exactly 5,052,928 trainable
parameters.

Model A uses next-token cross-entropy only. Model B uses the identical trunk and
adds a three-class verifier head (771 parameters) and a scalar tension/fragility
head (257), for 1,028 explicitly reported auxiliary parameters (0.02034% of its
5,053,956 total). Creating the auxiliary heads cannot perturb seeded trunk
initialization; this is enforced by tests.

Each arm/seed receives exactly 25,165,824 tokens (49,152 optimizer steps × 512
tokens/step), with seeds 11, 23, and 37. AdamW uses peak LR `3e-4`, final LR
`3e-5`, 1,024 linear warm-up steps then cosine decay, betas 0.9/0.95, epsilon
`1e-8`, weight decay 0.1, and gradient clipping at 1.0. Final step 49,152 is the
primary checkpoint; no post-hoc best checkpoint can replace it.

The executable details are frozen separately in
`configs/genesis_v0_baseline.json` and
`configs/genesis_v0_ts_objective.json`. Both intentionally declare
`executable: false`: a future natural-data acquisition manifest does not exist
in this sprint and may not be replaced by a placeholder hash. Acquisition must
produce a new exact manifest and throughput confirmation before either config
is unlocked through a derived, hash-locked run config.

## Matched-data contract

The intended token mixture is 40% licensed natural general English, 15% code,
15% mathematics, 10% TSLC, and 20% EXODUS orbit worlds. Fractions are by tokens,
not documents. Both models consume the same serialized sequence IDs in the
same order for a paired seed. Verifier/support labels are serialized into both
arms' token stream, allowing the baseline to predict them through next-token
learning; only Model B receives verifier-grounded auxiliary gradients.

Every document must use the v1 data-manifest fields: source, licence, exact
hash, semantic family, split, generated/natural status, verifier, orbit group,
and leakage group. The leakage unit is the semantic task ID (or an equally
strict source-defined group), never a rendered prompt. Generated and natural
metrics are always reported separately. No large acquisition is part of this
sprint.

## Model B objectives

The total loss is:

```text
L = 1.0 L_next
  + 0.1 L_orbit
  + 0.2 L_verifier
  + 0.1 L_tension
  + 0.1 L_decomposition
```

Each component is averaged over its eligible examples before weighting, so
data prevalence cannot silently rescale a term.

- `L_next`: ordinary causal next-token cross-entropy over all non-pad labels.
- `L_orbit`: symmetric Jensen–Shannon divergence between answer-position token
  distributions for two exact-verifier-confirmed equivalent surfaces.
- `L_verifier`: three-class cross-entropy for `supported_correct`,
  `unsupported_or_incorrect`, and `schema_invalid`, labelled only by the exact
  verifier/parser.
- `L_tension`: binary cross-entropy predicting whether any observed training
  surface in the available semantic orbit flips correctness. This is a
  calibrated outcome prediction, not an attention weight.
- `L_decomposition`: symmetric Jensen–Shannon divergence between full-task and
  verified-decomposition answer distributions. Only decompositions whose
  witness re-evaluates to the exact answer are eligible.

Model A sets all but `L_next` to zero and instantiates no auxiliary heads. Both
arms still receive identical text and labels.

## Leakage-resistant evaluation

Semantic IDs are assigned by SHA-256 residue modulo ten: residues 0–1 test, 2
validation, and 3–9 train. The whole `finite_constraint` family is additionally
held out from training as a family-transfer test. Canonical and lexical-contrast
slots may train; structural-contrast and adjudicator transformations are held
out. Identity/palette-a symbols may train; palette-b and a separately frozen
generated palette are held out.

These axes are reported independently:

- unseen transformation on known task family;
- unseen symbol family;
- unseen semantic task ID;
- unseen finite-constraint family;
- generated versus natural subset.

Any source collision, semantic duplicate, or group crossing a split invalidates
the affected comparison.

## Metrics and decision rule

The primary metric is held-out orbit correctness-flip rate: the proportion of
lawfully equivalent representation pairs for which exact correctness differs.
The bootstrap unit is semantic task ID, paired by task and seed, with 10,000
replicates and a 95% interval.

Primary success requires both:

1. the upper 95% confidence bound for `(Model B flip rate − Model A flip rate)`
   is below zero; and
2. the absolute reduction is at least two percentage points.

Model B fails if primary success is absent. It also fails if verifier-outcome
accuracy is more than one percentage point below A or false-accept rate is more
than one point above A. Acceptance is derived from the serialized support label
for both arms; exact correctness comes from the external verifier, avoiding an
unfair head-only policy for B.

Required secondary metrics are exact answer accuracy, schema validity,
verifier macro-F1, Brier score, ten-bin equal-width ECE, decomposition repair
rate, decomposition regression rate, training/inference throughput, peak host
RAM, and checkpoint size. Repair and regression are counted together; a repair
claim cannot omit regressions. Loss/perplexity is diagnostic only.

## Cost estimate and run gate

The frozen backend shootout measured 5,052,928 parameters, context 256, batch
two at 5,919.69 tokens/s in eager mode. At that rate, 25,165,824 tokens take
4,251 seconds (70.9 minutes) of raw steps. A conservative budget adds 20% for
evaluation/checkpointing to Model A (about 85 minutes) and then 15% auxiliary
overhead for Model B (about 98 minutes). Three paired seeds total about 9.2 CPU
hours. A model-plus-AdamW checkpoint was 60,698,337 bytes at the matched shape;
retaining all twelve periodic checkpoints plus final states for six runs would
require roughly 4.7 GB before logs.

This is an estimate, not permission to run. The final tokenized manifest must
receive a short matched throughput benchmark. Any arm projected above two
hours needs a new written estimate and explicit run review. No formal Genesis
v0 run begins in this sprint.

## Reporting boundary

A positive result would support only reduced representation sensitivity on the
registered held-out distributions. It would not establish general reasoning,
natural-language competence, a useful tension-attention mechanism, or a
production acceptance system. A negative result kills this objective package
at this scale; changing weights, checkpoints, split definitions, or task
families after seeing test results creates a new experiment rather than a
reinterpretation.
