# Genesis v0 floor-pilot failure diagnosis

The original `genesis-v0-floor-pilot-v1` gate is **FAIL** and remains so. Two
checks failed: its 40-unit auxiliary slice contained only verifier class 0, and
the resulting correct-class probability standard deviation was 0.00005097,
below the frozen 0.0001 threshold.

## Evidence-based cause

This is an auxiliary-evaluation sampling defect amplified by target imbalance,
not evidence that the verifier head failed to learn. The corpus-wide training
unit labels are dominated by class 0. The fixed 40-step validation loss cycle
touches only eight ORBIT units and happened to yield 36 eligible verifier rows,
all class 0.

After sealing the failure, a read-only diagnostic evaluated the unchanged TS
final checkpoint over every frozen validation unit. Across 982 labelled rows,
targets were 827/93/62 for classes 0/1/2. Predictions were exactly 827/93/62,
accuracy and per-class recall were 1.0, and correct-class probability standard
deviation was 0.00030926. Tension labels were 672/310 with probability standard
deviation 0.33593. These post-hoc values diagnose the failure; they do not
retroactively change the v1 verdict.

Other candidate causes are contradicted by the evidence: both arms reduced
fixed validation loss by about 69%; both produced 99% strict-valid responses;
the exact tiers were above the frozen floor; the formal tokenizer emitted no
unknown tokens; both exact resume probes passed; and both auxiliary heads had
1,843 positive-gradient steps. There was no NaN or divergence.

## Single allowed correction

The only corrective pilot will be
`genesis-v0-floor-pilot-v2-auxiliary-audit`. It will not retrain or select a
checkpoint. It reuses both exact v1 final checkpoints and all original
training/generation evidence, and audits auxiliary predictions on every frozen
validation unit rather than the 40-step next-token-loss slice. Corpus,
tokenizer, architecture, objectives, seed/order, token count, output cases,
parsers, final-checkpoint policy, and all numerical gate thresholds remain
unchanged.

This correction is limited to the failed sampling mechanism. It cannot support
an objective-advantage claim; it can only decide whether the platform clears
the capability floor required to start the untouched six-run experiment.
