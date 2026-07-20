# Genesis corpus v1 audit

Generator commit: `b4fd313e3649245e7b107204c1bf92d2fc2182ce`.

## Release gate

PASS. UTF-8/NFC, schema, deterministic verifiers, leakage groups, semantic IDs, orbit groups, held-out families/transformations/palettes, licence allow-list, tokenizer replay, and deterministic tokenized-unit replay all passed before training.

Historical EXODUS records remain excluded because their formal-data licence was `NOASSERTION`; all semantic worlds here are fresh Genesis CC0 fixtures.

## Composition

- Records: 12887 (2055 natural; 10832 generated).
- Semantic tasks: 4160.
- Records by split: `{"test": 3783, "train": 7706, "validation": 1398}`.
- Records by family: `{"boolean_dag": 899, "code": 1200, "deterministic_fsm": 899, "finite_constraint": 1123, "general_english": 2055, "labelled_graph": 901, "mathematics": 2400, "modular_chain": 903, "tslc": 1600, "typed_stack_machine": 907}`.
- Tokenized units: 4327 full 2×256 units; no LM token is padding or masked.

The training sampler uses the frozen 20-step cycle (8 English, 3 code, 3 mathematics, 2 TSLC, 4 ORBIT), so the processed-token mixture is exactly 40/15/15/10/20 percent throughout rather than a sequential curriculum.

## Duplication and exclusions

0 natural chunks were excluded before release. Reasons: `{}`. The pre-exclusion natural duplicate rate was 0.000%. Generated exact duplicates: zero.

Every exclusion is retained with raw content hash and retained-record link in `artifacts/dataset_v1/exclusion_ledger.jsonl`.

## Tokenizer

Formal tokenizer: 4,096 ByteLevel BPE, SHA-256 `dad54e1748fc8e13ed6b76ea3dc17c62f6f746d75ce2369ac0c3212f737b682e`. Sprint tokenizer: `baf2443361c1904e6b9f5212385d6fec1f5f46a9ef7175b17b52b58f2aa7b1f7`. Changed: `true`. The formal tokenizer was trained only on allowed training records and reproduced byte-for-byte in an independent second build.

| Domain | Formal tokens/character | Sprint tokens/character | Unknown formal tokens |
| --- | ---: | ---: | ---: |
| general_english_natural | 0.263171 | 0.515190 | 0 |
| code | 0.253381 | 0.308658 | 0 |
| mathematics | 0.245863 | 0.391643 | 0 |
| tslc | 0.283348 | 0.411074 | 0 |
| exodus_orbit_worlds | 0.362331 | 0.493537 | 0 |

## Balance

- Train verifier classes: `{"0": 4838, "1": 362, "2": 362}`.
- Train tension labels: `{"0.0": 4114, "1.0": 1448}`.
- Train interventions: `{"cheap_decomposition": 553, "direct": 4744, "none": 1314, "regression": 362, "repair": 371, "schema_control": 362}`.
- Train response schemas: `{"bare_json": 5200, "invalid_candidate": 362, "natural_text": 2144}`.

The auxiliary targets are nonconstant. Exact evaluation remains mandatory; component and token tiers are diagnostics rather than replacements.

## Contamination controls

All representations, decompositions, and interventions for a semantic task share one leakage group and one split. No finite-constraint task, structural/adjudicator transformation, palette-b surface, or generated holdout palette appears in training. Natural chapters are split as indivisible leakage groups. Training semantic IDs do not occur in validation/test.

## Limitations

The natural stream is public-domain literary prose; generated streams are deliberately narrow. Repetition inside deterministic 257-token row packing is a controlled small-corpus mechanism, not additional independent data. This release can support the registered objective comparison but cannot establish broad language or reasoning competence.
