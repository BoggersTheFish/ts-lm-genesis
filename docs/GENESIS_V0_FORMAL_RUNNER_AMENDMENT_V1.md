# Genesis v0 formal runner amendment v1

Model A seed 11 reached step 1,024 and atomically wrote its metric row, frozen
validation, optimizer checkpoint, sampler state, and progress record. The
subsequent human-readable progress print requested a nonexistent
`loss_total` field; the frozen objective metric is named `total`. Python raised
`KeyError` after the evidence boundary, so no later step ran.

The checkpoint is preserved at SHA-256
`ba9235dee704aab700a98ee80e3c0e263244f9cbf34dbeb7daac1e27bf3f1f18`
with exact model-plus-optimizer state
`7888cbe14277fe22a0370ba48cd878d04cc4a6c6c9b19452a72298623aad520c`.
The raw log contains exactly steps 1 through 1,024 once.

Commit `640ede4d58775c6676a5e1f464f954c4f3ddb222` changes only progress
display and final objective-name aggregation. It does not change model
execution, gradients, data, schedule, RNG, checkpointing, evaluation, or the
decision rule. The original frozen configs and run manifest are not rewritten.

Training resumes from the step-1,024 checkpoint. The runner verifies checkpoint
and state hashes, restores RNG and sampler position, trims any rows beyond the
checkpoint (none are present), records the resume event, and begins with step
1,025. This is an interruption/resume event, not a new initialization.
