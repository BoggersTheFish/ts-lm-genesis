# Genesis v0 sealed primary result

Classification: **TS objective harm**.

This report applies the frozen decision rule to final step-49,152 checkpoints only. No ablation result or trajectory checkpoint contributed to the classification.

## Primary comparison

Model A held-out pair flip rate: 0.135208.
Model B held-out pair flip rate: 0.152708.
B minus A: 0.017500; absolute A-minus-B reduction: -0.017500.
Paired 95% bootstrap interval for B minus A: [0.006875, 0.027917].

## Frozen success checks

- FAIL — `absolute_flip_reduction_at_least_0_02`.
- FAIL — `upper_paired_95pct_bound_below_zero`.
- FAIL — `verifier_accuracy_no_worse_than_0_01`.
- FAIL — `false_accept_no_worse_than_0_01`.

Verifier-outcome accuracy B-minus-A: -0.041875 (noninferiority margin -0.01).
False-accept rate B-minus-A: 0.168260 (noninferiority margin +0.01).

The primary estimator is the correctness-disagreement rate over the five unordered within-task representation pairs that include a held-out structural or adjudicator surface. The bootstrap resamples semantic task IDs and keeps all three paired seeds together.

This synthetic held-out result does not establish general language competence or broad reasoning. Next-token loss is diagnostic only. The final checkpoint was fixed in advance and was not selected from the trajectory.
