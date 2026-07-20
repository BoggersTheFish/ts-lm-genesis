# Future architecture branches — designs only

None of these branches may train until Genesis v0 has isolated whether the
verifier-grounded objective works. A branch inherits the same tokenizer, data,
objectives, splits, seeds, endpoints, and primary metrics unless a new
preregistration explicitly changes them.

## 1. Tension-attention branch

The experimental attention operator uses independent local causal sigmoid
tensions over a frozen window of 64 tokens. Its control uses local causal
softmax over the same 64-token receptive field. Both use the same projections,
positions, FFNs, layers, widths, parameter count, optimizer, tokens, and
objectives. Oscillation, global layers, tau-mass normalization, and Triton are
off in the first comparison so the normalization rule is the only variable.

Required gates before language training:

- forward/backward parity against a reference implementation;
- exact parameter/receptive-field match;
- complete-step throughput estimate under the selected backend;
- stable activation/gradient norms at context 256;
- matched tiny overfit and checkpoint resume.

The branch is killed at the registered scale if it does not improve the held-out
flip metric without false-accept/verifier damage, or if training cost exceeds
the frozen tolerance. Perplexity parity and tension visualization are not
success.

## 2. Ten-SON workspace branch

The experimental model adds a recurrent sparse workspace with 32 slots, hard
top-k routing, and a fixed microstep budget. Its control is a
parameter-matched recurrent workspace with a non-tension assignment rule—not
the historically much smaller GRU. Both receive identical sequences and v0
objectives.

It must first pass a stronger copy gate: at least 98% exact copy accuracy at
trained length and 95% at a preregistered longer held-out length across all
seeds. Delayed recall, brackets, and next-token controls remain. Causal tests
include random, detached, constant, dense, slot-shuffled, assignment-permuted,
and targeted-intervention tensions. A slot shuffle within the frozen
equivalence margin kills a slot-specific assignment claim. Failure of copy or
causal assignment blocks all language training.

## 3. Hybrid verifier-workspace branch

The language trunk remains the conventional v0 transformer. A compact recurrent
workspace reads selected trunk states and predicts verifier outcome, orbit
fragility, and decomposition support; it does not replace token attention. The
matched control gives an equal-parameter feed-forward auxiliary module the same
inputs and supervision.

Gradients, detachment policy, read positions, recurrence steps, and inference
calls must be frozen. Evaluation distinguishes trunk answer changes from better
support prediction. Success requires improved held-out flip/acceptance metrics
over both v0 and the feed-forward control at reported cost; a better auxiliary
loss alone is not sufficient.

## Common stop conditions

- Do not infer natural-language capability from synthetic tasks.
- Do not infer reasoning from attention/workspace plots.
- Do not accept a GPU implementation unless its complete matched training step
  beats CPU eager.
- Do not select a post-hoc checkpoint or transformation subset.
- Stop a branch on its preregistered kill condition before scaling it.
