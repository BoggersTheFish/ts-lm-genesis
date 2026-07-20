# Historical language-model audit

Status: audit completed 2026-07-20. Everything in this document is
**historical evidence**, not a Genesis reproduction or a new capability claim.
The machine-readable source ledger is
`artifacts/historical_audit/source_manifest.json`. It records the exact commit,
Git blob, byte count, and SHA-256 for each cited file.

## Scope, method, and evidence boundary

Seven repositories were cloned into a temporary directory, made non-writable,
and inspected through Git object reads. No historical repository was changed.
All worktrees were clean. The required EXODUS tag and commit resolve to the same
object.

| Repository | Audited commit | Exact tag at commit |
| --- | --- | --- |
| `BoggersTheFish/TensionLM` | `502937e1ad592e047381218b8dbe0828108e43dc` | — |
| `BoggersTheFish/Ten-SON-LM` | `b4976f6e5846d0df498f6ee82c919b3215914415` | — |
| `BoggersTheFish/TensionForge` | `d1ef0c58e56f753a06b4836bb067cfe16f472652` | — |
| `BoggersTheFish/ts-chat-language` | `a67c78885a29f11aafe4a219ca3797f1fa00803f` | `vertical-slice-v1` |
| `BoggersTheFish/BoggersTheAI` | `73fd3e8ee9053e77a56367126ca64713004c5a59` | — |
| `BoggersTheFish/TS-Benchmarks` | `7c0611f7ef4dc2d150b12dc4197a8d48a462207f` | `v0.4.0` |
| `BoggersTheFish/ts-exodus` | `8c8770dfedab4767fc3145ccf37d212ba969d0ac` | `exodus-phase3-orbit-observer-v1` |

A local `ts-proof-ranker` directory supplied the later matched-attention pilot.
Its report and configs are hashed in the manifest, but the directory is not a
valid Git worktree. That evidence therefore has weaker provenance than the
commit-addressed repositories. Where a document reports a result but the raw
log/checkpoint is absent, this audit says “reported” rather than “reproduced.”

## Architecture inventory

### TensionLM decoder family

The core attempted architecture was a decoder-only transformer whose attention
replaced row-normalized softmax with independent sigmoid “tensions” over a
local causal window. The implementations added learned per-layer oscillation,
SwiGLU feed-forward blocks, pre-normalization, and in later versions RoPE,
periodic global attention, and a tau-mass normalization option. Those changes
mean most old tension/softmax comparisons did not isolate one mechanism.

| Historical scale | Instantiated form | Parameters | Tokenizer and context | Attention/objective | Evidence status |
| --- | --- | ---: | --- | --- | --- |
| Toy | 4 layers, width 64, 4 heads, FFN 256 | 227,652 | 131-word vocabulary; training sequence 16, maximum 64 | Local sigmoid window 8; next-token CE plus closure/diversity terms | Source and toy procedure present; not evidence of broad language ability |
| “1.1M” | 4 layers, width 128, 4 heads | 1,149,572 tension; 1,148,544 softmax when reconstructed from audited source | 2,048 ByteLevel BPE; maximum sequence 256 | Tension used window 8 and oscillation; control used full softmax and no oscillation | README reports WikiText-2 validation PPL 57.7 versus 57.8; raw result logs are absent at audited HEAD |
| Medium preset | 6 layers, width 256, 4 heads | 5,775,110 tension; 5,772,032 softmax from source | 2,048 vocabulary; maximum sequence 256 | Same early local-tension/control distinction | Architecture exposed in source; no sufficiently preserved matched result found |
| TS-objective run | 6 layers, width 256, vocabulary 32,768 | 13,639,430 reported | 32,768 tokenizer; context 256 in the programme configs | CE plus manifold closure, diversity, constraint consistency, and entropy terms | Reported CE-only validation PPL 85.19 versus auxiliary-objective PPL 86.50; no capability edge |
| Curriculum model | 12 layers, width 768, 12 heads, FFN 3× | 117,206,784 tension; historical learned-position baseline source instantiates 117,993,216 | 32,768 tokenizer; context up to 1,024 | Local window 64, RoPE, global layer every 4, tau-mass normalization, Triton path | Completed staged curriculum reported; not an exact architecture/parameter control |
| Matched pilot labelled “22M” | 6 layers, width 256, 4 heads, FFN 3× | **13,573,894 in each arm** | 32,768 tokenizer; context 256 | Local window-8 tension versus softmax, with oscillation enabled in both and exactly matched count | Three-seed, 1,000-step local report; neutral perplexity result. The label overstates measured scale |
| Proposed 350M preset | 24 layers, width 1,024, 16 heads, FFN 3× | Roughly 338M, vocabulary-dependent | Planned 16,384/32,768 vocabulary; context 2,048 | Planned local tension window 256 | Plan only; no completed run found and no result may be attributed to it |

The 1.1M report says tension validation perplexity 57.7 and softmax 57.8, which
is a match within the resolution of the report, not superiority. Its controls
also differ in receptive field and oscillation. An older README reports a much
larger final *training* perplexity split (56.9 versus 266.6); without preserved
matched logs and validation behaviour, that inconsistency is a warning rather
than evidence.

The later matched pilot is the cleanest tension-versus-softmax comparison found.
Both arms used width 256, six layers, four heads, vocabulary 32,768, context
256, dropout 0.1, no RoPE, oscillation enabled, and exactly 13,573,894
parameters. Seeds 11, 23, and 37 each ran 1,000 steps with batch 32, peak LR
`3e-4`, 100 warm-up steps, and the same 196,000/4,000 sequence split. Mean final
validation PPL was 537.847747 for tension and 538.130084 for softmax (difference
−0.282337). The report's own verdict is `outcome_iii_no_capability_edge`.

### Ten-SON recurrent workspace

Ten-SON is not a decoder transformer. Its main architecture is a fixed-size
recurrent workspace with 32 slots of width 32, key width 16, top-k 6 routing,
two microsteps (maximum four), and a 64-wide controller. Token tasks instantiate
44,341 parameters and the bracket task 43,175. The “fixed update” ablation kept
the same scale; the GRU controls were only 7,376/6,658 parameters and therefore
were not parameter-matched.

The campaign used CPU FP32, seeds 0/1/2, batch 32, 200 AdamW steps, LR `3e-4`,
and weight decay 0.01. Task lengths were copy 17, delayed recall 20 with delay
10, brackets 24, and next-token 24; vocabularies were 16 or 8. Mean accuracies
for tension/fixed/GRU were:

| Task | Tension | Fixed update | GRU | Audit reading |
| --- | ---: | ---: | ---: | --- |
| Copy | 0.2305 | 0.2161 | 0.0820 | Failed the preregistered 98% acceptance threshold |
| Delayed recall | 0.9896 | 0.4583 | 0.0729 | Strong narrow positive result |
| Brackets | 0.9544 | 0.9714 | 0.7938 | Fixed update slightly stronger |
| Next token | 0.8303 | 0.8056 | 0.5838 | Modest advantage over fixed, unmatched GRU |

The causal ablations weaken the interpretation. Random/detached/dense/constant
tensions reduced delayed recall, but shuffling slot tensions at evaluation left
recall at 100%, brackets at 98.18%, and copy at 24.48%. Slot-specific tension
assignment therefore was not shown to be the cause; gate magnitude or another
correlated mechanism remains sufficient. Lowering fractions were copy 0.2782,
recall 0.0656, brackets 0.5243, and next-token 1.0, so a general relaxation
dynamics claim also failed. These synthetic tasks support no natural-language
claim.

### TensionForge runtime

TensionForge is a Rusticl/OpenCL FP32 runtime for the RX 480, not a complete
Genesis decoder backend. Historical receipts report about 196 GB/s SAXPY and
921 GFLOP/s 1024-square matrix multiplication, plus approximately 0.597 seconds
for 200 steps of a small linear training example. Those isolated kernels are
not backend-selection evidence.

The useful result is numerical parity on the recurrent Ten-SON path: forward
maximum errors were on the order of `6.6e-7`; the one-step gradient maximum was
about `1.14e-5` with cosine similarity near one; AdamW update error was
`1.49e-7`; and the 20-step trajectory loss error was `2.72e-7`. The same receipt
shows why parity is not enough:

| Recurrent training shape | CPU steady step | RX 480 steady step | GPU/CPU speedup | Kernel launches/step |
| --- | ---: | ---: | ---: | ---: |
| Development | 37.406 ms | 621.676 ms | 0.060× | 2,859 |
| Validation | 129.457 ms | 2,756.832 ms | 0.047× | 5,883 |

Even with zero timed host/device transfers, the recurrent GPU path was roughly
17–21 times slower than CPU. Genesis must not accept it based on matmul results,
and cannot benchmark it as a transformer backend until a complete decoder
training adapter exists.

### TSLC, BoggersTheAI, and TS-Benchmarks

TSLC (`ts-chat-language`) is a deterministic, bounded language compiler. It
uses a narrow grammar, templates, local memory, exact symbolic evaluation, and
explicit clarification/rejection. It is neither pretrained nor generative in
the language-model sense. The vertical-slice report records 30/30 expected
cases and zero unsupported accepts; the adversarial campaign records zero
unsupported accepts and zero contamination over 165 cases after a mitigation,
versus nine unsupported negation accepts and nine contamination cases before
it. That is useful compiler safety evidence, not general language competence.

`BoggersTheAI` contains copies/integrations of TSLC, TensionLM, TensionForge,
generic learned-model hooks, and receipt adapters. The audit found no stronger
controlled language-model result there. Its copied TensionLM should not be the
canonical implementation because it can lag the dedicated archive.

`TS-Benchmarks` is a falsification and receipt harness, not a model. Its durable
assets are explicit commands and seeds, artifact/config/model/data hashes,
dirty-tree visibility, schema validation, and kill-condition-oriented reports.
Those patterns should be preserved, with Genesis-specific schemas.

### EXODUS subject and evaluator architecture

EXODUS phase 0–3 evaluated Qwen2.5-1.5B-Instruct Q4_K_M through llama.cpp and
Vulkan on the RX 480, normally with temperature 0 and seed 42. A later backend
comparison included an unquantized subject, but failed its agreement gate. The
scientific asset is not the subject architecture: it is the typed task-world,
exact-verifier, transformation, decomposition, observer, and receipt system.

The six ORBIT semantic families are Boolean DAG, deterministic FSM, typed
stack, modular chain, labelled graph, and finite constraint. Each has typed
objects, exact evaluation, canonical/lexical/structural/adjudicator
representations, and cheap/expensive decompositions.

## Data, tokenizers, and curriculum

| Programme | Data/curriculum order | Tokenizer | Audit conclusion |
| --- | --- | --- | --- |
| Toy TensionLM | Tiny in-repository sentences | 131 learned words | Plumbing only |
| 1.1M | WikiText-2, ten reported epochs | 2,048 ByteLevel BPE | Perplexity parity reported; confounded attention/control |
| 13.6M objective comparison | Open-web-math sample, roughly 1B tokens reported | 32,768 custom tokenizer | Auxiliary loss worsened perplexity and capability was not established |
| 117M curriculum | Logic 200M → WikiText-103 100M → open-web-math 200M in the archived run | 32,768 custom tokenizer | Severe cross-domain forgetting |
| Logic replay variant | Logic stage then abbreviated math stage to 1.1B, 10% logic replay; language stage skipped | 32,768 tokenizer, not the once-planned GPT-2 tokenizer | Narrow transitivity retained, broad mathematics absent |
| Matched pilot | FineWeb-Edu sample shard, 200,000 blocks (196k train/4k validation) | 32,768 tokenizer, SHA-256 `20bfc844…cd840` | Best matched attention control; neutral result |
| EXODUS | Generated typed semantic worlds and lawful surface orbits | Subject model's existing tokenizer | Exact semantic grouping matters more than token-level similarity |

The matched pilot records its FineWeb-Edu shard hash
`b1ba7b2c…d78e871` and tokenizer hash, but its local report is not backed by a
valid Git commit. Historical plans mention GPT-2's 50,257 vocabulary,
Proof-Pile-style data, larger open-web-math mixtures, and code data. A plan is
not an acquisition receipt or a completed curriculum. Genesis must study small
vocabularies instead of inheriting 50,257 or 32,768 by habit.

The 117M curriculum reported end-of-stage perplexities around 5.10 (logic), 339
(language), and 359.99 (math). First-contact math perplexity reportedly improved
from about 2,293 cold to 1,076 after logic and 582 after logic plus language,
but these are cross-run curriculum observations, not randomized capability
evidence. On a 23-item formal evaluation, the selected step-14k checkpoint
scored 10/23 while a later/final checkpoint was worse. The selection effect and
small hand-built evaluation forbid a broad claim.

Logic replay preserved 2/3 transitivity items but only 4/23 overall, with no
broad mathematics success. It demonstrates narrow rehearsal, not reasoning
transfer. Sequential logic → language → mathematics suffered catastrophic
forgetting; stage loss alone hid that failure.

## Losses and auxiliary objectives

Historical TensionLM used next-token cross-entropy throughout. Different runs
added closure/manifold agreement, head-diversity, constraint-consistency, and
entropy regularizers. The terms were mostly internal-state proxies without an
external exact verifier. Attention/tension visualizations and coherence scores
therefore cannot establish reasoning.

Ten-SON trained task cross-entropy while routing/updating a recurrent workspace;
its tensions are internal assignment weights rather than a calibrated prediction
of verifier outcomes. EXODUS did not train the subject model. It supplied exact
outcomes and decomposition/orbit labels, which are the missing supervision that
Genesis v0 should use while keeping conventional softmax attention.

## Training hardware and implementation effects

Early and medium TensionLM runs were CPU-oriented PyTorch. The 117M programme
used PyTorch with Triton/local-attention optimizations where available; archived
reports do not supply one single sufficiently complete hardware receipt for
every claimed number. The matched pilot ran on CPU under PyTorch 2.11.0+cu130
with CUDA unavailable and reported aggregate arm wall times of approximately
17,278 seconds for softmax and 17,039 seconds for tension.

Ten-SON's scientific validation reports 1,934.12 seconds on CPU FP32. The
TensionForge RX 480 path reached parity but was dominated by thousands of small
kernel launches. EXODUS used an RX 480 Vulkan inference path. None of these facts
qualifies a Genesis GPU training backend; current-machine full-step throughput
must decide.

## Benchmark design, positive evidence, and failures

The strongest positive historical evidence is deliberately narrow:

- Ten-SON reliably solved delayed recall at its tested length and training
  distribution.
- TensionForge reproduced Ten-SON forward, gradient, optimizer, and short
  trajectory numerics within small FP32 error.
- TSLC rejected unsupported constructions after an explicit mitigation on its
  bounded grammar.
- EXODUS exact verifiers exposed representation flips, repair, regression, and
  schema failures that ordinary perplexity would not reveal.

The strongest negative evidence is more important for Genesis:

- Matched small-scale tension and softmax perplexity was neutral.
- TensionLM curricula forgot earlier domains; replay retained taught templates
  without producing broad mathematics.
- Ten-SON failed copy and its shuffled-slot test barely hurt performance.
- TensionForge's complete recurrent training path was far slower than CPU.
- Auxiliary objectives without verifier-grounded outcomes did not establish a
  capability benefit.
- Hand-selected checkpoints and tiny evaluations can reverse a narrative.

## CPU repair, controls, and format mismatch

The 117M CPU repair experiment froze most of the model and trained top layers
8–11 on answer-prefix material. Across multiple seeds, raw TAC-style accuracy
was reported as 46/172, versus 28 for the base model and 12 for GPT-2. On a
held-out v1 set, repair scored 21/120 versus base 10, but a shuffled control
scored 15. In the larger TAC v2 seed-42 prefix-only run, repair scored 20/120,
base 7, GPT-2 3, category-shuffle 6, and global-shuffle 5; arithmetic was only
1/40.

This supports a small repair effect, but the shuffled controls show substantial
format/domain adaptation. A likely contributor is the evaluation wrapper's
`Question:`/`Answer:` schema differing from pretraining formats. The correct
Genesis control is not merely “base versus repair”: it must include shuffled
semantic labels, matched formatting exposure, held-out semantic IDs, and
repair/regression accounting.

EXODUS found the same problem at larger scale. Phase 2A's strict parser rejected
16/16 responses because of Markdown fences; observer v1.1 recovered all 16.
That is a parser/schema correction, not a semantic improvement. Format validity
must be measured separately from exact answer correctness.

## EXODUS representation findings

Phase 1 paired evaluation reported 40/64 full-answer correctness versus 57/64
oracle/decomposed correctness, with 20 repairs and three regressions. The
four-way follow-up produced 45/64, 40/64, 50/64, and 60/64 across formulations;
all errors were false negatives. Because formulations varied more than one
factor, it located instability but did not isolate a mechanism.

The 1,024-case broad run reported 769 correct: canonical 430/512 and paraphrase
339/512, a 91-answer gap. Mapping changed once and code-pair changed 11 times.
Only one stable failure remained under the particular adaptive subset; all 52
adaptive full answers were correct, so no confirmed adaptive repair survived
and that gate failed.

The phase-3 ORBIT corpus contained 768 semantic tasks (six families × 128, with
32 per difficulty bin) and 6,044 receipts. Of 3,364 semantically valid outputs,
only 517 were strict JSON and 734 were correct. Primary task classes included
615 schema-instability, 125 mixed, 13 stable-failure, two stable-success, eight
decomposition-repair, and five regression cases. At least one repair occurred
on 142 tasks and at least one regression on 103; pair-level counts were 177 and
171. There were 156 correctness-flip representation pairs across five families.

The leave-one-family-out active observer accepted 251 answers: 60 correct and
191 false accepts; it abstained on 517, averaged 2.909 calls and cost 3.413.
Its utility arose from abstention, not accuracy, and its false-accept rate is
unacceptable as a support gate. The unquantized/quantized backend match also
failed (observer agreement 51/96 and semantic agreement 22/55). No hidden-state
mechanism claim was established.

For Genesis, semantic task ID—not rendered prompt—must be the leakage unit.
Held-out transformations, symbol families, task IDs, and at least one whole task
family are required. Exact correctness, schema validity, acceptance,
calibration, decomposition repair, and decomposition regression must remain
separate outcomes.

## Reusable code and evidence patterns

Copying historical repositories wholesale would preserve confounds. The useful
ideas to reimplement or adapt with recorded provenance are:

- TensionLM: decoder shape utilities, parameter accounting, checkpoint/resume
  patterns, and matched-control discipline—not sigmoid attention in v0.
- Ten-SON: deterministic synthetic task generators, recurrent ablation layout,
  relaxation diagnostics, and explicit acceptance thresholds.
- TensionForge: device discovery, FP32 parity metrics, cold/steady timing split,
  and launch-count reporting. Integration is conditional on a complete decoder
  path.
- TSLC: deterministic narrow-language samples, rejection semantics, exact
  compiler/verifier cases, and adversarial format tests.
- BoggersTheAI: interface adapters only after checking against canonical source;
  copied model code is not authoritative.
- TS-Benchmarks: hash-addressed receipts, dirty-tree status, failure-visible
  schemas, deterministic seeds, and kill-condition reports.
- EXODUS: typed semantic worlds, exact evaluators, orbit groups, decomposition
  pairs, observer labels, and semantic-ID grouped splits. Genesis uses a
  read-only adapter pinned to the required commit.

## Historical lessons translated into Genesis gates

| Historical lesson | Evidence | Consequence for Genesis | Implementation requirement | Kill condition |
| --- | --- | --- | --- | --- |
| 1.1M sigmoid tension matched softmax perplexity but did not establish superiority | Reported 57.7 versus 57.8 PPL; arms also differed in locality and oscillation | Isolate objective before architecture | Model A/B share a conventional softmax trunk; no tension attention in v0 | Reject any attention claim based on this result or perplexity alone |
| Matched small-scale tension versus softmax was neutral | Three-seed 13,573,894-parameter pilot: 537.847747 versus 538.130084 mean PPL | Architecture novelty has no prior positive presumption | Parameter check and identical data/token/seed schedule for every arm | Stop the tension-attention branch if matched held-out metrics show no benefit at its preregistered scale |
| Sequential logic-language-math suffered forgetting | Stage PPL and 23-item checkpoint behaviour degraded across stages | Evaluate all retained domains continuously | Interleaved/replay manifests and per-domain validation at every checkpoint | Stop a curriculum when earlier-domain exact accuracy crosses its frozen regression bound |
| Logic replay preserved narrow taught structures but did not create broad mathematics | 2/3 transitivity, only 4/23 overall, zero broad math | Separate memorized templates from unseen semantic transfer | Hold out symbols, task IDs, transformations, and a task family | No transfer claim unless the held-out family improves with leakage checks passing |
| CPU top-layer repair mixed repair with format adaptation | 21/120 repair versus 10 base and 15 shuffled; v2 20 versus 7/6/5 controls | Format exposure needs its own controls | Shuffled-label and matched-schema controls; count repair and regression | Reject repair claim if semantic repair does not exceed shuffled controls or regression erases the gain |
| Ten-SON solved delayed recall but failed copy | 0.9896 recall versus 0.2305 copy; copy gate was 98% | A workspace branch needs stronger causal and copy gates | Parameter-matched recurrent baseline and held-out-length copy evaluation | Do not start language experiments unless copy and causal gates pass |
| Shuffled slot tensions barely hurt Ten-SON | Shuffled recall 100%, brackets 98.18%, copy 24.48% | Do not equate tension values with causal assignment | Assignment shuffle, detach, constant, random, dense, and intervention tests | Kill assignment-mechanism claim if slot shuffle stays within frozen equivalence margin |
| TensionForge reached parity but recurrent training was slower than CPU | Max numerical errors near FP32 noise; only 0.047–0.060× CPU throughput | Numerical parity is necessary, speed is separately necessary | Complete forward/backward/update/data-movement benchmark | Reject GPU backend unless matched full-step tokens/s exceeds CPU |
| TSLC is a narrow deterministic compiler | Strong bounded tests, fixed grammar/templates, no learned LM | Use it as data/verifier material only | Mark generated/natural status and compiler provenance in manifests | No natural-language claim from TSLC or synthetic-only results |
| EXODUS exposed representation instability and schema confounds | 156 flip pairs; 615 schema-instability tasks; fence parser failure 16/16 | Train/evaluate semantic orbits and separate formatting | Orbit/leakage groups, exact verifier, schema metric, abstention and false-accept metrics | Model B fails if held-out flip rate does not fall without material verifier/false-accept damage |
| Checkpoint choice changed the apparent conclusion | Step-14k 10/23; later/final checkpoint worse | Predeclare checkpoint selection | Fixed token-budget endpoint plus rule-based secondary checkpoint | No primary result from post-hoc best checkpoint |

## Audit conclusion

The historical programme establishes a high-value measurement problem, not a
winning language-model mechanism. Sigmoid tension attention has neutral matched
evidence at small scale; recurrent tension has a sharp delayed-recall result but
failed copy and causal assignment tests; GPU kernels have parity but not
training throughput; curricula and repairs are heavily confounded by forgetting,
format, and checkpoint selection. EXODUS supplies the clearest foundation:
semantic identities, lawful representation orbits, exact verifiers,
decomposition outcomes, and explicit abstention. Genesis v0 should therefore
hold architecture fixed and test only whether verifier-grounded semantic-orbit
objectives improve unseen representation stability.
