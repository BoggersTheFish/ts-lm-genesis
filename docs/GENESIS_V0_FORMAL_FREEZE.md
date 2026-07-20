# Genesis v0 formal experiment freeze

Status: executable and frozen before the first formal optimizer step.

## Authorization and runtime review

The preserved v1 floor pilot remains failed. The one allowed corrective audit
passed every unchanged gate check by replacing only the defective auxiliary
sampling slice with all 692 frozen validation units. No retraining or threshold
change occurred. Its gate is locked at
`7b7593010c95dc233cb5ac3b681f44d984134fb2d403456370d0c2b805a7f9ba`.

The post-gate full-step benchmark measured 2,893.8 tokens/s for Model A and
2,948.2 tokens/s for Model B. Including monitoring, checkpointing, six
trajectory evaluations, and 10% contingency, the written budget is 2.92 and
2.90 hours per run respectively, or 17.46 CPU hours for six runs. This review
precedes all formal training. Approximately 2.55 GB of checkpoints is expected
outside Git.

## Frozen scientific comparison

The executable configs derive from the sealed non-executable sprint configs.
The architecture, context, batch, 25,165,824 tokens, three seeds, optimizer,
schedule, and five Model B loss weights are unchanged. Both arms use the same
formal corpus tokenizer and serialized units. The tokenizer changed from the
sprint study tokenizer only because corpus v1 was subsequently constructed;
its frozen hash is
`dad54e1748fc8e13ed6b76ea3dc17c62f6f746d75ce2369ac0c3212f737b682e`
for both arms.

Six checkpoints are retained: initialization; the 2,097,152-token
floor-equivalent point; 25%, 50%, 75%; and final. Final step 49,152 is primary.
Seed 11 Model A must stop at step 4,096 and resume from the exact checkpoint.
An exact next-step state/metric probe is also fixed at its durable step-12,288
checkpoint.

## Frozen evaluation

All 320 test-split ORBIT tasks are evaluated: 31 Boolean DAG, 31 FSM, 30 stack,
33 modular-chain, 35 labelled-graph, and all 160 held-out finite-constraint
tasks. Each has canonical, lexical, structural, adjudicator, and verified
decomposition cases. Structural/adjudicator transformations and their palettes
are held out.

The primary flip rate is the mean correctness disagreement across the five of
six unordered direct representation pairs that touch a held-out structural or
adjudicator surface. The all-six-pair rate and task-any-flip rate are diagnostic.
This resolves the sprint design's pairwise language in favor of the explicitly
unseen-representation question before any formal output exists. The bootstrap
resamples semantic task IDs with all three paired seeds together, uses seed
20260720, 10,000 replicates, and a 95% interval.

Success requires at least 0.02 absolute A-minus-B flip reduction, a paired 95%
upper bound for B-minus-A below zero, verifier-outcome accuracy no more than
0.01 worse, and false-accept rate no more than 0.01 worse. No substitute metric
can win if this rule fails.

## Ablation rule

Ablations occur only if the sealed primary classification is TS objective
advantage. Then two small seed-11, 2,097,152-token diagnostics remove the orbit
loss and the verifier head/loss respectively. Neutral, harm, evaluation-floor,
or invalid results trigger no ablations because an ablation cannot rescue or
replace the primary comparison. No architecture or data change is permitted.

The run matrix and all external paths are frozen in
`data/manifests/genesis_v0_formal_run_v1.json`. This document authorizes no
sigmoid-tension attention experiment.
