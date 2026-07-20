# Genesis v0 formal-run throughput estimate

Measured after the floor gate passed and before freezing or executing formal run configs. The benchmark uses the exact corpus-v1 serialized units, model shape, batch, backend, objectives, backward pass, gradient clipping, and AdamW update.

| Arm | Full-step tok/s | Mean step (s) | Raw 49,152-step training (h) | Training + monitoring/checkpoints (h) | Six-checkpoint evaluation (h) | Conservative per-run budget (h) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A_next_token_only | 2893.8 | 0.176928 | 2.42 | 2.44 | 0.22 | 2.92 |
| B_verifier_grounded_semantic_orbit | 2948.2 | 0.173667 | 2.37 | 2.39 | 0.24 | 2.90 |

All six formal runs are estimated at **17.46 CPU hours**. Each run exceeds two hours; this document is the required written review and estimate before execution.

Estimated external checkpoint storage is 2.55 GB for six trajectory checkpoints plus one rolling recovery checkpoint per run. Checkpoints stay outside Git; only manifests and hashes are committed.

The 10% contingency is applied after measured training, periodic frozen validation, checkpoint saves, and six trajectory evaluations. The estimate is operational evidence only and makes no capability or reasoning claim.
