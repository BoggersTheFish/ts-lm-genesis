# Genesis corpus v1 dataset card

Release state: **planned, not yet constructed**. This card is committed before
acquisition and will be updated with measured release statistics and hashes in
the final-corpus freeze commit.

## Intended use

Paired training of the Genesis v0 baseline and verifier-grounded objective arm,
plus frozen capability-floor and representation-orbit evaluation. It is not a
general-purpose pretraining corpus and must not support a natural-language
competence claim by itself.

## Planned composition

| Stream | Training-token share | Status/licence |
| --- | ---: | --- |
| Natural English | 40% | Four pinned Standard Ebooks; public-domain source text plus CC0 contributions |
| Generated verified Python | 15% | New Genesis CC0 fixtures, syntax and assertion checked |
| Generated exact mathematics | 15% | New Genesis CC0 integer/modular fixtures |
| Generated TSLC-style structured text | 10% | New Genesis CC0 deterministic entailments |
| Fresh semantic ORBIT worlds | 20% | New Genesis CC0 tasks, transformations, decompositions, controls, and exact labels |

Percentages are enforced by a periodic tokenized-unit schedule rather than raw
record count. All streams persist for the whole run.

## Splits and held-outs

Leakage groups are SHA-256 partitioned. All representations/interventions of a
semantic object remain together. Formal held-outs are semantic IDs,
structural/adjudicator transformations, palette-b and a generated holdout
palette, orbit groups, and the entire finite-constraint family. Natural
validation chapters are never used to train the tokenizer.

## Known limitations before construction

- Natural English is public-domain literary prose, not contemporary dialogue
  or a representative web distribution.
- Generated code/mathematics/structured tasks are narrow and cannot establish
  broad language or reasoning competence.
- The small model and repeated deterministic unit schedule may expose
  memorization; held-out semantic IDs/transformations are required.
- Standard Ebooks licence files state a US public-domain belief and require
  users elsewhere to check local law; the selected authors' works are also
  public domain in the UK, the construction jurisdiction.
- Final counts, exclusions, balance, fragmentation, and hashes are pending the
  audited build and may not be inferred from this planned card.
