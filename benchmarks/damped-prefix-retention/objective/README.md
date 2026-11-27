# Can training the choice itself improve cue binding?

[First GPT-2 small run, including both failed gates and a weight-only readback](RESULTS.md)

[Compare and train two equal-length geometry directions at the same origin](cue-directions/README.md).

A frozen GPT-2 small gets the same fixed-retention quarter-turn adapter on
its last MLP in both arms. Only its 768 gates and 768 biases learn. The
single supervised token is the answer: `mix=0` learns full-vocabulary CE,
`mix=1` learns CE conditional on the two declared colors. Use identical
origins, examples, update counts and orders. The Rust gradient ray moves
exactly 1/256 in trainable-parameter L2 up to f32 rounding (reject error
above 0.1%). This compares directions, not AdamW or a fixed learning rate.
There is no acceptance check on the evaluation set.

The [registered plan](plan.json) pins every prompt, answer, token ID and
order before model execution. It uses 24 new training and 16 new evaluation
prompts in disjoint templates; none was used in the earlier retention
study. Each block has two assignments of the colors and two possible
queries for each assignment. Orders 13/29/61 share the same evaluation
set; they are not independent samples. Train once through all 24 items
per arm and order. Score the bare model, the common initial adapter, and
all six trained endpoints. No sampling, GPU, outside service, retraining
on evaluation prompts or pretraining-weight writes.

**Primary:** the within-minus-full difference in evaluation conditional
NLL must be below -0.001 nats in *every* order for a directional signal.
**Behavioral check:** at least one more of the eight same-facts query
pairs must have *both* answers strictly correct in every order. A tie
does not count. Also report full NLL, set coverage, individual wins and
pairs with both answers wrong. A shift in confidence is not evidence
of better binding. This authored forced-choice task does not measure
free generation or general model quality.

Use a source CPU build with portable host GELU and attention exponential.
The two native operations use the same sorted candidate IDs and gold
index. No logits for unrelated tokens cross the client boundary:

```python
g = model.geometry_token_menu_gradients(prompt_ids, choices, gold_index=gold_index, mix=1.)
next_model, ray = model.step_adaptation_gradient_at_distance(g, mode="geometry", target_l2=1/256)
score = next_model.score_token_menu(prompt_ids, choices, gold_index=gold_index)
print(score["within_nll"], score["coverage_nll"], score["menu_winner_id"], score["greedy_id"])
```

In WASM use `geometryTokenMenuGradients`, `stepLineGradientAtDistance`
and `scoreTokenMenuJson` on a supported in-memory model; the browser's
existing model-size limit is unchanged. The same Rust scorer works before
attaching any adapter. It uses the last position of the prompt, never
appends an answer, distinguishes a tie from a strict win by the signed
margin, and returns only the sorted menu's logits.

## Reproduce

The tokenizer-only command below writes a *new* file. The live run needs
the locally pinned checkpoint, an isolated native wheel, a new output
directory, a supervisor enforcing 600 seconds and a 4 GiB free-space
reserve. First failure stops the run; keep partial records. No retries.

```sh
python -I -B cases.py "$GPT2" "$NEW_PLAN"
shasum -a 256 "$NEW_PLAN" plan.json
export RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$WHEEL_PY" -I -B study.py run "$NEW_OUT" "$GPT2" "$EXTENSION_SHA256"
python -I -S -B study.py audit "$NEW_OUT/events.jsonl" --artifacts "$NEW_OUT"
```

The external runner should stop if either budget is exceeded. A journal
entry precedes each scheduled score or update. Audit checks order, owner,
fixed retention, step lengths and the held-out target IDs. It recomputes
conditional NLL from the two saved logits and checks that native-reported
coverage and conditional NLL add up to the native-reported full NLL. The
other vocabulary logits are not logged. On training rows the key selects
the input menu in the pinned runner; the gradient report exposes the
objective and target/rival *counts*, not an independent copy of their IDs.
With the retained adapter files, audit also checks their byte hashes.
Auditing needs neither the model nor the wheel.
