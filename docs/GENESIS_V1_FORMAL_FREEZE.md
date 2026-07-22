# Genesis v1 Formal Freeze: Orbit Isolation

## Status

**DESIGN FROZEN — NOT YET EXECUTABLE**

No Genesis v1 training run is authorised until:

1. the formal runner supports a configurable primary horizon;
2. the learning-rate schedule can preserve the Genesis v0 schedule horizon;
3. v1 configs and manifests are generated and SHA-256 locked;
4. all tests, lint checks, and preflight integrity checks pass;
5. the repository is clean and committed.

## Relationship to Genesis v0

Genesis v0 remains sealed as a negative primary result.

At the preregistered final checkpoint of 49,152 optimizer steps:

- Model A flip rate: 0.135208;
- Model B flip rate: 0.152708;
- B-minus-A: +0.017500;
- paired 95% interval: [0.006875, 0.027917];
- verifier accuracy B-minus-A: -0.041875;
- false-accept rate B-minus-A: +0.168260;
- sealed classification: **TS objective harm**.

The Genesis v0 diagnostic trajectory nevertheless showed lower TS-arm flip
rates at steps 4,096, 12,288, 24,576, and 36,864.

At step 36,864:

- exact accuracy B-minus-A: +0.013958;
- flip rate B-minus-A: -0.021250;
- paired 95% interval: [-0.038333, -0.004375];
- verifier accuracy B-minus-A: -0.001875;
- false-accept rate B-minus-A: +0.014499.

The intermediate result was post hoc and did not satisfy every protected gate.
In particular, its false-accept difference exceeded the registered +0.01
noninferiority margin.

## Observed failure localisation

Genesis v0's bundled objective contained:

- next-token loss;
- semantic-orbit loss;
- verifier loss;
- tension loss;
- decomposition loss;
- auxiliary verifier and tension heads.

The bundled intervention therefore does not identify which component produced
the intermediate flip reduction or which component contributed to the later
acceptance collapse.

## Genesis v1 research question

Does semantic-orbit consistency alone reduce held-out representation-dependent
correctness flips without degrading exact correctness, verifier-outcome
accuracy, or false-accept behaviour?

## Registered hypothesis

An isolated semantic-orbit objective will retain the representation-stability
signal observed during Genesis v0 while avoiding the protected-metric damage
produced by the bundled objective.

This is a hypothesis, not an established mechanism.

## Experimental arms

### Arm A — next-token baseline

- next-token weight: 1.0;
- orbit weight: 0.0;
- verifier weight: 0.0;
- tension weight: 0.0;
- decomposition weight: 0.0;
- auxiliary heads: disabled.

### Arm B — semantic-orbit isolation

- next-token weight: 1.0;
- orbit weight: 0.1;
- verifier weight: 0.0;
- tension weight: 0.0;
- decomposition weight: 0.0;
- auxiliary heads: disabled.

The two arms must have identical parameter counts and transformer
architectures. The only scientific intervention is the nonzero orbit loss.

## Frozen controls

The following remain identical across arms:

- corpus and serialized token units;
- tokenizer;
- shared-trunk initialization for each paired seed;
- data order for each paired seed;
- model architecture;
- optimizer;
- batch size;
- token count;
- checkpoint policy;
- evaluation cases;
- parser;
- verifier;
- bootstrap procedure;
- generation settings.

## Seeds

The paired seeds are frozen before training:

- 41;
- 53;
- 67.

These differ from the Genesis v0 seeds.

## Training horizon

- tokens per optimizer step: 512;
- primary optimizer step: 36,864;
- tokens per seed per arm: 18,874,368;
- trajectory checkpoints: 0, 4,096, 12,288, 24,576, 36,864.

The primary result uses step 36,864 only. Earlier checkpoints are diagnostic.

## Learning-rate schedule control

The optimizer run stops at step 36,864, but the cosine schedule must use the
original Genesis v0 schedule horizon of 49,152 steps.

This preserves the Genesis v0 per-step learning-rate trajectory through step
36,864 rather than compressing the schedule into a shorter run.

## Primary estimator

The primary estimator remains the mean correctness-disagreement rate over the
five unordered within-task representation pairs containing a held-out
structural or adjudicator surface.

The paired bootstrap resamples semantic task IDs and retains all paired seeds
for each sampled task.

- bootstrap seed: 20260720;
- replicates: 10,000;
- confidence: 95%.

## Registered success gates

Genesis v1 is classified as an orbit-objective advantage only if all of the
following pass at the frozen final checkpoint:

1. A-minus-B flip-rate reduction is at least 0.02;
2. the upper paired 95% interval for B-minus-A flip rate is below zero;
3. verifier-outcome accuracy B-minus-A is at least -0.01;
4. false-accept rate B-minus-A is at most +0.01;
5. exact-answer accuracy B-minus-A is at least -0.01.

## Classification

### Orbit-objective advantage

All five success and noninferiority gates pass and evaluation is above floor.

### Neutral

The advantage rule fails without a registered harm, floor, or integrity
condition.

### Orbit-objective harm

Any of the following occurs:

- B-minus-A flip rate is at least +0.02;
- verifier accuracy B-minus-A is below -0.01;
- false-accept rate B-minus-A exceeds +0.01;
- exact accuracy B-minus-A is below -0.01.

### Evaluation floor

- maximum final exact accuracy across arms is below 0.10; or
- any final arm/seed semantic-response validity is below 0.10.

### Invalid experiment

Any frozen hash, paired control, seed, token count, data order, parser,
verifier, checkpoint, receipt, or repository-integrity requirement fails.

## Prohibited changes after freeze

After executable configs are sealed, do not alter:

- seeds;
- loss weights;
- model architecture;
- data;
- tokenizer;
- primary checkpoint;
- schedule horizon;
- evaluation cases;
- decision thresholds;
- bootstrap settings.

No trajectory checkpoint may replace the primary result.

## Claim boundary

A positive result would establish only a registered effect on synthetic
held-out representation stability under this model, corpus, scale, and
evaluation.

It would not establish broad language competence, general reasoning, AGI, or a
general mechanism inside larger language models.
