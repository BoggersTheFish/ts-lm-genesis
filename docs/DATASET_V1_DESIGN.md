# Genesis corpus v1 design

Status: preconstruction design freeze. Parent evidence commit:
`23109afa51e3fbd2b59ad316680d7cd528d8cda6`.

## Purpose and non-negotiable boundary

Genesis corpus v1 supports a controlled objective comparison, not a claim that
5.05M parameters constitute a broadly capable language model. Both arms consume
the same token IDs in the same order. Model B alone receives auxiliary
gradients. The corpus is a persistent mixture; there is no sequential
logic→language→mathematics curriculum and no foundational stream disappears.

No source with `NOASSERTION`, an unknown/conflicting licence, or unverifiable
training/redistribution permission is admitted. In particular, the historical
EXODUS task file used by the sprint smoke is excluded from formal training.
Fresh task worlds and verifiers are implemented in Genesis and their generated
records are CC0.

## Source substrate

Natural English comes from four commit-pinned Standard Ebooks repositories:
Jane Austen's *Pride and Prejudice*, Lewis Carroll's *Alice's Adventures in
Wonderland*, Charles Dickens's *A Christmas Carol*, and Arthur Conan Doyle's
*The Adventures of Sherlock Holmes*. Each repository's `LICENSE.md` has SHA-256
`d43a48ec63e94be9703699b5725bf301d8890c72f3b2038142a55b834837fb19`.
The source works are public domain in the UK and contributor work is dedicated
through CC0 1.0. Only prose XHTML is used; artwork and excluded front/back
matter are not acquired into records.

Code, mathematics, TSLC-style structured text, and semantic task worlds are
new deterministic Genesis fixtures under CC0 1.0. Code is parsed and executed
against generated assertions in a constrained subprocess. Mathematics and
structured entailments use exact integer/symbolic evaluators. ORBIT worlds use
fresh typed semantic objects and exact family verifiers; historical outputs or
claimed labels are not copied.

Exact upstream repositories, commits, licence hashes, generator counts, and
processing rules are frozen in `configs/genesis_corpus_v1.json` and planned
manifest revision 0 at `data/manifests/genesis_corpus_v1.json`.

## Record and response contract

Every JSONL record follows `schemas/corpus_record_v1.schema.json` and carries
source, source revision, licence, UTF-8 content hash, natural/generated status,
semantic family, split, leakage group, semantic task ID, orbit ID,
transformation, symbol palette, verifier identity/result, intervention type,
target labels, and explicit pair links.

Supervised task targets use strict, bare, no-Markdown JSON:

```json
{"answer":"<surface answer>","support":"accept|reject"}
```

The parser/verifier is versioned `genesis_bare_json_v1` before model output is
observed. Schema validity, decoded semantic correctness, and support correctness
are separate. Natural text remains ordinary causal text and has null auxiliary
labels.

## Generated semantic families

Fresh worlds cover Boolean DAGs, deterministic FSMs, typed stack machines,
modular chains, labelled graphs, and finite constraints. Each semantic object
has a stable SHA-256 task ID and orbit ID. Full, verified-decomposition,
candidate-repair, candidate-regression, and schema-control records provide
nonconstant verifier/tension targets without changing the exact answer.

Training representations are canonical/identity and lexical/palette-a only.
Structural/adjudicator transformations, palette-b, and
`generated_palette_holdout_v1` occur only in held-out records. The whole
finite-constraint family is forced to test. All records for one semantic object
share one leakage group even when their surface or intervention differs.

## Splits and contamination controls

For every non-held-out semantic/leakage group, SHA-256 residue modulo ten maps
0–1 to test, 2 to validation, and 3–9 to train. Natural chapters—not individual
chunks—are leakage groups. Generated paired forms, orbit members, direct and
decomposed records, repair/regression controls, and schema controls never cross
the assigned split.

Before release, construction must reject invalid UTF-8/schema, exact duplicate
text, natural near-duplicates at five-word-shingle Jaccard ≥0.90, failed code,
failed verifiers, leaked semantic IDs, crossed orbit/leakage groups, disallowed
licences, and any train use of held-out transformation/palette/family. Every
exclusion receives a reason and raw hash in the ledger.

## Persistent token mixture and units

The fixed 20-step domain cycle contains eight English, three code, three
mathematics, two TSLC, and four ORBIT steps: exactly 40/15/15/10/20 percent of
non-pad training positions because every unit has two 256-token rows. Within a
domain, deterministic seed-specific permutations cycle through available
units. Earlier streams are therefore never removed.

ORBIT units deliberately co-locate either two lawful surfaces or a direct and
verified-decomposition pair, allowing the registered JS losses at matched
answer positions. Verifier and tension labels are masked for ineligible natural
records rather than fabricated.

## Tokenizer

A new 4,096 ByteLevel BPE is trained only on allowed training records after the
corpus audit. Its settings match the sprint tokenizer study. A changed hash is
expected because the training corpus changes; it becomes
`genesis-tokenizer-v1`, is compared by domain against the sprint tokenizer, and
is used identically by both arms. Test/validation text never trains the BPE.

## Construction/freeze sequence

1. Commit this design, planned manifest revision 0, and frozen build config.
2. Acquire only pinned, licence-verified natural sources into external storage.
3. Construct records/tasks, exclusions, tokenizer, and tokenized units.
4. Replay verifiers and complete contamination/quality audit.
5. Replace the manifest with revision 1 in a separate commit, preserving
   revision 0 in history; revision 1 contains every exact artifact hash.
6. No pilot or formal training starts until revision 1 and its SHA lock are
   committed.
