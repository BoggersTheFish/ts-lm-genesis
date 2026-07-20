# Tokenizer and data study

Status: measured 2026-07-20 from frozen config
`configs/tokenizer_study_v1.json` (SHA-256
`cbe49512e09ca53afaeee877dda2f4b4adfc7afd0e17739cd13f6057584c66a7`).
The final build used committed generator revision `972fc6d`. Complete values are
in `artifacts/tokenizer_study/results.json` (SHA-256
`07b8e35c9669db926a6a1dd45ce6503989cc724c04642ba286f01b0da7631270`).

## Decision

**Genesis v0 uses the 4,096-token BPE**, SHA-256
`baf2443361c1904e6b9f5212385d6fec1f5f46a9ef7175b17b52b58f2aa7b1f7`.
On this deliberately small sample, 8,192 tokens reduced eval fragmentation by
only 1.46% relative to 4,096, while a matched full training-step probe fell to
72.8% of the 4,096 throughput. The 16,384 candidate reduced fragmentation by
only 2.03% and fell to 39.7% throughput. The smaller vocabulary also saves
1.57M/4.72M tied embedding-head parameters relative to 8,192/16,384 at the
proposed width 384.

This selection applies to Genesis v0 and its current data hypothesis. A future
natural-corpus sample can reopen the choice; old GPT-2 or TensionLM vocabulary
sizes are not inherited.

## Sample and provenance

The versioned sample is `data/tokenizer_sample/tokenizer_sample_v1.jsonl`:

- 1,920 records, 2,463,818 bytes;
- SHA-256 `cb5da16d709a59604af525dabfbb60095af77b51f8a2ca10e50cec7a7e3012ba`;
- 1,538 train records and 382 eval records;
- 1,248 semantic leakage groups, each confined to exactly one split;
- 512 generated general-English fixtures, 256 parse-checked Python fixtures,
  512 exact modular-mathematics forms, 256 TSLC-interface forms, and 384
  EXODUS renderings;
- EXODUS contributes 16 semantic tasks × four lawful orbit slots for each of
  six families. Three tasks (12 renderings) per family are in eval.

The train/eval assignment is a frozen SHA-256 partition of the leakage group,
not a rendered-record split. Paired mathematics/TSLC forms and all four EXODUS
surfaces for one semantic task therefore cannot cross the boundary. Tokenizers
train only on the training records; all fragmentation numbers below use eval.

No corpus or model was downloaded. The EXODUS adapter read the clean,
non-writable snapshot at tag `exodus-phase3-orbit-observer-v1`, commit
`8c8770dfedab4767fc3145ccf37d212ba969d0ac`, and verified task-file SHA-256
`c4da89c5e0c79d7ebad3e398f3cea1257d409a89a3c4d73dadf55497d29f7c89`.

All study text is generated. The general-English fixtures contain a bounded
opaque identifier ledger so that the compact sample can train actual 16,384
BPE entries without deceptive filler tokens. That long tail makes this a
capacity/fragmentation study, not a natural-language distribution estimate.
The new fixtures are declared CC0. The pinned EXODUS repository has no licence
file at this commit, so those records are marked `NOASSERTION`; licensing must
be resolved before distributing or scaling that material.

## Data manifest format

`schemas/data_manifest.schema.json` defines the summary manifest, and
`src/tslm/data.py` validates the record-level JSONL. Every record carries:

| Required field | Meaning |
| --- | --- |
| `source` | Generator or exact repository/commit/path |
| `licence` | SPDX-like declaration or explicit `NOASSERTION` |
| `hash` | SHA-256 of the exact UTF-8 text |
| `semantic_family` | English, code, mathematics, TSLC, or EXODUS family |
| `split` | `train`, `eval`, or `test` |
| `generated_or_natural` | Explicit status; all current records are `generated` |
| `verifier` | Exact verifier/parser name or null |
| `orbit_group` | Shared semantic orbit ID or null |
| `leakage_group` | Atomic unit that may occur in only one split |

The produced manifest is `data/manifests/tokenizer_sample_v1.json`, manifest ID
`b5cae7af5731dde26bb885e2483f4616b7b2642e25b797384373344a0ae23a4e`, file
SHA-256 `9af5a30dbcb1f9efca16b20ac5c898f37d58ef771ba314546f85fbb35d5af62a`.

## Exact tokenizer provenance

All candidates used Hugging Face `tokenizers` 0.22.2, BPE, minimum frequency
one, Unicode NFC, ByteLevel pre-tokenization with `add_prefix_space=false` and
regex enabled, the complete ByteLevel initial alphabet, and ByteLevel decoding.
Special tokens were `[PAD]`, `[UNK]`, `[BOS]`, `[EOS]`, and `[SEP]`.

| Requested/observed vocabulary | Tokenizer SHA-256 | JSON bytes |
| ---: | --- | ---: |
| 4,096 / 4,096 | `baf24433…aa7b1f7` | 250,571 |
| 8,192 / 8,192 | `0fdaa22e…9f8e9bf` | 515,137 |
| 16,384 / 16,384 | `a1de8245…bd745e` | 1,064,545 |

The first build attempt correctly stopped when the pre-ledger fixture set could
form only 2,413 entries rather than silently padding a 4,096 label. The final
sample and hashes above supersede that failed attempt.

## Fragmentation

Tokens per Unicode character on the 382-record eval split (lower is better):

| Domain | 4,096 | 8,192 | 16,384 |
| --- | ---: | ---: | ---: |
| General English fixture | 0.44868 | 0.44056 | 0.43728 |
| Python code | 0.25330 | 0.25172 | 0.25172 |
| Mathematics | 0.29048 | 0.28933 | 0.28933 |
| TSLC text | 0.26461 | 0.26461 | 0.26461 |
| EXODUS Boolean DAG | 0.25330 | 0.25285 | 0.25285 |
| EXODUS deterministic FSM | 0.30721 | 0.30721 | 0.30721 |
| EXODUS finite constraint | 0.31088 | 0.31088 | 0.31088 |
| EXODUS labelled graph | 0.30967 | 0.30967 | 0.30967 |
| EXODUS modular chain | 0.35352 | 0.35352 | 0.35352 |
| EXODUS typed stack | 0.24557 | 0.24557 | 0.24557 |
| **All records** | **0.39867** | **0.39285** | **0.39056** |

Overall characters/token were 2.5084, 2.5455, and 2.5604 respectively. No
candidate emitted an unknown token. Nearly all benefit above 4,096 came from
the generated identifier-heavy English fixture; most semantic domains had
already saturated. That is evidence against paying for a larger v0 head, not a
claim about broad web text.

## LM-head and embedding cost

Genesis ties the token embedding and LM-head weights. The table is therefore
the shared matrix cost; an untied head would add the same amount again.

| Vocabulary | Width 128 | Width 256 | Width 384 |
| ---: | ---: | ---: | ---: |
| 4,096 | 524,288 params / 2 MiB | 1,048,576 / 4 MiB | 1,572,864 / 6 MiB |
| 8,192 | 1,048,576 / 4 MiB | 2,097,152 / 8 MiB | 3,145,728 / 12 MiB |
| 16,384 | 2,097,152 / 8 MiB | 4,194,304 / 16 MiB | 6,291,456 / 24 MiB |

Values are FP32 parameter bytes only. AdamW training state and gradients add
further multiples, so the vocabulary decision matters more during training
than the raw table suggests.

## Throughput effect

The probe used the selected eager CPU backend, four/one PyTorch threads, FP32,
batch two, context 128, a two-layer width-128 transformer, two warm-ups, and
five complete forward/backward/AdamW repetitions over encoded sample tokens.

| Vocabulary | Model parameters | Median step | Median tok/s | Ratio to 4,096 | Approx. eval chars/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 869,632 | 15.30 ms | 16,728.24 | 1.000 | 41,961 |
| 8,192 | 1,393,920 | 21.02 ms | 12,180.44 | 0.728 | 31,006 |
| 16,384 | 2,442,496 | 38.57 ms | 6,637.31 | 0.397 | 16,994 |

The output projection dominates this small probe, as intended. These five-step
numbers inform the tokenizer tradeoff but do not replace the backend report or
estimate large-run throughput.

## Reproduction

```bash
.venv/bin/python scripts/build_tokenizer_sample.py \
  --config configs/tokenizer_study_v1.json \
  --exodus-root /tmp/tslm-genesis-audit.oZxSiC/ts-exodus \
  --sample-output data/tokenizer_sample/tokenizer_sample_v1.jsonl \
  --manifest-output data/manifests/tokenizer_sample_v1.json \
  --artifacts-dir artifacts/tokenizer_study
```

The compact receipt is `artifacts/tokenizer_study/receipt.json`; its deterministic
section hashes every sample, manifest, tokenizer, result, config, and pinned
EXODUS input.
