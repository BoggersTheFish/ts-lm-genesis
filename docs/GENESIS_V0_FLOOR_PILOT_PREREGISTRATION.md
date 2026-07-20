# Genesis v0 capability-floor pilot preregistration

Status: frozen before throughput measurement or training. This pilot is not the
six-run primary experiment and cannot establish an objective advantage.

## Immutable inputs and paired controls

The pilot uses corpus manifest revision 1
`ef4d5f45995d5a999e12bb558439ed26adac25a7a29487caa5d889338cfc49fb`,
formal tokenizer
`dad54e1748fc8e13ed6b76ea3dc17c62f6f746d75ce2369ac0c3212f737b682e`,
and packed units
`c320b708911abb980fc684bb410b954f03dd0fe2cad7f2cdb9af348ed51a2c58`.
Both arms use seed 101 and the same stateless unit-index sequence. The explicit
20-step cycle preserves the 40/15/15/10/20 English/code/mathematics/TSLC/ORBIT
mixture throughout.

Each arm uses the registered 6-layer, width-256, 8-head, FFN-768 conventional
causal-softmax decoder, context 256, batch 2, dropout 0.1, AdamW, 1,024-step
warmup, 3e-4 peak LR, 3e-5 minimum LR, cosine decay, betas 0.9/0.95, weight
decay 0.1, and gradient clip 1.0. Each arm processes exactly 2,097,152 tokens
in 4,096 optimizer steps. Model B's only parameter difference is its reported
1,028-parameter verifier/tension heads. No sigmoid tension attention is used.

The executable configs are
`configs/genesis_v0_floor_pilot_baseline.json` and
`configs/genesis_v0_floor_pilot_ts_objective.json`. The 200 generation cases
are frozen in `data/manifests/genesis_v0_floor_pilot_eval_v1.json`: eight
validation semantic IDs from each non-finite ORBIT family, four lawful
representations and one verified decomposition per ID. Formal test IDs and the
finite-constraint holdout remain unobserved.

## Metric definitions

- Next-token validation loss is mean cross-entropy over 40 fixed full-work
  validation units with the same persistent domain cycle. Initial and final
  loss use identical units.
- Semantic response validity requires the unchanged strict
  `genesis_bare_json_v1` parser: canonical bare JSON with exactly string fields
  `answer` and `support`.
- Token-level answer accuracy is aligned token-position agreement between the
  expected answer string and the answer recovered by the frozen diagnostic
  parser, divided by the longer token sequence. Missing answers score zero.
- Component verifier accuracy compares exact answer components. Ordinary
  families have one component; finite constraints (formal evaluation only)
  have one component per assignment.
- Full exact verifier accuracy requires strict schema validity, the exact
  canonical semantic answer, and `support="accept"`.
- False-accept rate is strict accepts among model outputs whose strict answer
  is wrong, divided by all strict-wrong outputs.
- A semantic task flips when full exact correctness is not constant across its
  canonical, lexical, structural, and adjudicator representations.
- Decomposition repair is decomposed-correct among canonical-direct-incorrect
  tasks. Regression is decomposed-incorrect among canonical-direct-correct
  tasks. Zero denominators are reported, never hidden.
- Generation calibration uses the geometric mean probability of sampled
  tokens against full exact correctness, with Brier score and ten equal-width
  ECE bins.
- Verifier-head accuracy/confusion and tension-head Brier/ECE are computed at
  frozen answer-prediction positions on the fixed validation units. Auxiliary
  probability standard deviation tests nonconstant predictions.
- The diagnostic tolerant parser is versioned
  `genesis_diagnostic_tolerant_v1`. It never changes or replaces a strict
  verdict.

## Frozen floor gate

The pilot passes only if every check below passes:

1. Each arm's final/initial validation-loss ratio is at most 0.90 and absolute
   loss improvement is at least 0.50.
2. Each arm has strict semantic response validity at least 0.10 and token-level
   answer accuracy at least 0.05.
3. At least one arm reaches 0.10 on either component-level or full exact
   verifier accuracy. Exact accuracy remains reported regardless.
4. Model B's verifier and tension heads each have a maximum observed gradient
   norm greater than 1e-12 and at least one positive-gradient step.
5. Model B's verifier correct-class probabilities and tension probabilities
   each have validation standard deviation at least 1e-4.
6. Validation contains all three verifier classes and both tension classes.
7. Both arms pass an exact next-step checkpoint/resume comparison, including
   dropout RNG, optimizer, sampler position, metrics, and training state.
8. Neither arm exhibits a NaN, non-finite metric, divergence, or collapse.

These thresholds may not be weakened after outputs are observed. Failure
blocks the formal experiment. Evidence is preserved and the cause is assigned
to capacity, mixture, output contract, target balance, tokenizer, or objective
implementation. At most one separately versioned corrective pilot is allowed.

## Checkpoint and claim policy

Trajectory checkpoints are initialization, 25%, 50%, 75%, and final. The final
step-4,096 checkpoint is primary; no checkpoint is selected after evaluation.
The pilot may show that the platform learns and emits measurable responses. It
does not answer the registered scientific question, establish broad language
competence, or establish reasoning.
