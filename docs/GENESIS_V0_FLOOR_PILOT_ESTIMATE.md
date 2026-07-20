# Genesis v0 floor-pilot throughput estimate

Measured before pilot training on the exact final corpus units and frozen executable configs.

| Arm | Full-step tok/s | Mean step (s) | Median step (s) | Checkpoint save (s) | Estimated training + checkpoints (min) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A_next_token_only | 2930.1 | 0.174739 | 0.170931 | 0.497 | 11.97 |
| B_verifier_grounded_semantic_orbit | 2974.6 | 0.172125 | 0.168881 | 0.405 | 11.78 |

Paired pilot estimate including a conservative 15-minute validation/generation allowance: **38.75 minutes**.

Under two hours: `true`. Under the requested 30-minute pilot target: `false`.

The benchmark includes final-corpus selection, host conversion, forward pass, every registered objective, backward pass, gradient clipping, and AdamW update. It is not an isolated matrix multiplication result and conveys no capability evidence.
