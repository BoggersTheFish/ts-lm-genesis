# Genesis corpus v1 dataset card

Release state: **audited and frozen for Genesis v0**.

## Intended use

Paired training of the parameter-matched Genesis v0 baseline and verifier-grounded objective arm, plus frozen capability-floor and representation-orbit evaluation. It is not a general-purpose pretraining corpus.

## Provenance and licence

Natural English is commit-pinned Standard Ebooks prose from four public-domain works with CC0 contributor material. Generated Python, exact mathematics, TSLC-style structured text, semantic worlds, transformations, decompositions, interventions, labels, and verifiers are fresh Genesis fixtures dedicated under CC0 1.0. Sources with NOASSERTION, unknown, conflicting, or unverifiable terms were rejected; historical EXODUS records are not included.

## Measured release

- 12887 records: 2055 natural and 10832 generated.
- 4160 verifier-replayable semantic tasks.
- Split counts: `{"test": 3783, "train": 7706, "validation": 1398}`.
- Formal tokenizer SHA-256: `dad54e1748fc8e13ed6b76ea3dc17c62f6f746d75ce2369ac0c3212f737b682e` (4,096 ByteLevel BPE).
- Tokenized training units: 4327 full 2×256 steps.

The persistent 20-step schedule supplies exactly 40% natural English, 15% code, 15% mathematics, 10% TSLC, and 20% fresh ORBIT processed tokens. No foundational stream disappears.

## Splits and held-outs

Leakage groups are hash partitioned; every representation and intervention of one semantic object stays together. Structural/adjudicator transformations, palette-b, generated_palette_holdout_v1, held-out semantic IDs/orbits, and the entire finite-constraint family are absent from training.

## Verification and exclusions

All 4160 semantic tasks and 10832 verifier-labelled records replayed exactly. 0 natural chunks were excluded as exact or near duplicates; the complete ledger preserves their hashes and reasons.

## Limitations

Natural text is literary and historically narrow. Code, mathematics, TSLC, and semantic worlds are synthetic fixtures. The packed training schedule repeats a bounded release. Scientific conclusions must therefore remain restricted to the preregistered held-out representation test; perplexity and synthetic-task scores do not establish reasoning or broad language competence.
