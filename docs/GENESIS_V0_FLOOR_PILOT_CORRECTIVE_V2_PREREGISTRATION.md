# Genesis v0 corrective floor-pilot preregistration

Status: frozen before executing the corrective audit. This is the one and only
corrective pilot allowed after the preserved v1 failure. It performs no
training and cannot establish an objective advantage.

## Why correction is permitted

Pilot v1 failed exactly two checks. Its 40-step mixed-domain validation slice
contained verifier targets only from class 0, despite all three target classes
being present in the frozen validation split. The same restricted slice made
the verifier correct-class probability standard deviation
0.0000509667, below the unchanged 0.0001 threshold. Every other gate check
passed, including both arms' learning, response validity, meaningful semantic
verification, auxiliary gradients, tension-label diversity, finite metrics,
and exact resume.

The versioned diagnosis classifies the primary cause as auxiliary-validation
sampling, compounded by verifier-class imbalance. It does not support model
capacity, output contract, tokenizer, divergence, resume, or inactive-gradient
failure as the cause.

## Frozen corrective action

The correction evaluates the existing Model B final checkpoint at step 4,096
on every deterministic validation unit from corpus v1. The selection has 692
units, 982 eligible verifier labels (827/93/62 across classes 0/1/2), and 982
eligible tension labels (672/310 across 0/1). The unit archive hash is
`dc9874ffe85e5116a921823b21b50124a5c8518787aa7b03b3e4dee097764d2b`.

The following remain unchanged:

- corpus, tokenizer, architecture, parameters, and seed;
- training tokens, unit order, optimizer, and all checkpoints;
- the 200 frozen generation cases and their outputs;
- exact and diagnostic parsers;
- every v1 threshold and every non-auxiliary gate observation;
- final-checkpoint primacy.

There are zero optimization steps. Selection is exhaustive, deterministic,
and independent of model output. Pilot v1 remains a failed pilot and its
original verdicts are not revised.

## Gate rule

The complete v1 gate is reapplied. Only Model B's auxiliary validation metrics
are replaced by exhaustive all-unit metrics. Formal-run freezing is authorized
only if every original check then passes. A failure ends the programme's
formal-training path because no second corrective pilot is allowed.

The v1 diagnosis already observed post-hoc full-validation auxiliary
aggregates. This means the corrective floor audit is an integrity reproduction,
not a blinded replication. That limitation is explicit and does not affect the
still-unseen formal test-set objective comparison.

The executable configuration is
`configs/genesis_v0_floor_pilot_corrective_v2.json`; its evaluator is pinned to
commit `4cc104ae0bf072803f1b9b793e40d4a3cc5dda8b`.
