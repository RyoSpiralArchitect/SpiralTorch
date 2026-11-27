# Does the query change the direction of the geometry update?

The [preceding study](../RESULTS.md) measured movement along training
trajectories. This probe instead holds **one starting model** fixed. It
uses the same 24 training prompts, never the held-out 16. The model runner
loads only the [training-only matrix](train.json), the matching GPT-2
small checkpoint and the retained starting adapter. No optimizer, weight
update, generation, quality evaluation or external service.

See the [measured controls and assignment-swap results](RESULTS.md).

## Native operation

Let `u = g1 / ||g1||` and `v = g2 / ||g2||`, using **all and only
trainable geometry coordinates at the same origin**. The block reports
are slices of these globally normalized vectors, not independently
normalized tensor directions. Their `mean_unit_l2` is
`||(u_block + v_block)/2||`. Squares add across blocks. Cosine is absent
if either block is zero; a zero entire gradient has no unit direction
and is rejected. The frozen retention logit has a factual derivative
but is absent from this calculation.

```python
left = model.geometry_token_menu_gradients(first_prompt, choices, gold_index=0, mix=1.)
right = model.geometry_token_menu_gradients(second_prompt, choices, gold_index=1, mix=1.)
report = model.geometry_unit_pair_alignment(left, right)
print(report["total"]["mean_unit_l2"], report["parameters"][site]["gate"])
# Optional training, not used in this probe:
next_model, step = model.step_geometry_unit_pair(left, right, member_l2=1/256)
```

WASM exposes `geometryUnitPairAlignmentJson(left, right)` and
`stepGeometryUnitPair(left, right, memberL2)` on the native decoder.
The latter returns a handle with `reportJson()` and consuming
`intoModel()`. The two gradients are not consumed. The step applies
`-member_l2*(u+v)/2`, **not** a new fixed-length step along that mean.
Perfect cancellation is a no-op; nonzero but unrepresentable motion is
refused. The operation never claims the loss will decrease on new data.

## Registered single run

Full CE on the assigned answer, two-color CE on the assigned answer, and
two-color CE on the opposite answer give **72** individual gradients on
the one restored model. Six previously observed first-step objectives
and trainable gradient norms must agree. Once measured, the handles are
reused for the following **84** comparisons with no further decoding:

| Control | What changes | Pairs |
| --- | --- | ---: |
| Opposing query | Same facts, other query and other correct color, conditional CE | 12 |
| Full control | Same pairs and assignments, full CE | 12 |
| Constant target | Same facts, other query, same supervised color (both choices) | 24 |
| Same prompt | Same prompt, reverse only the supervised color, conditional CE | 24 |
| Opposing facts | Swap both color assignments, keep query, change correct color | 12 |

Each pair gets one vote; overlapping constructed pairs are not independent
samples. The same-prompt calibration passes if *every* normalized
binary-CE pair leaves at most 0.0001 of a step. If it fails, do not
attribute the observed floor to a cue. Call query-pair cancellation
strong only if *all 12* leave less than 0.01. Measure which block carries
the remaining signal by summing its squared residuals across those 12
pairs and dividing by the sum for all trainable coordinates. Predeclare
gate-majority as strictly above 50%; undefined if nothing remains.
These are gradient measurements on training inputs, not a quality claim
or a decomposition of the historical epoch's updates.

Registration: matrix SHA-256
`4709772c12ee66d4ada3164021e89552dab854a6f3cff67a76384e345614f415`.
One offline CPU attempt, 300 seconds and a 4 GiB free-space reserve,
single-thread host math, stop on first error, no retries. Keep the
partial journal and original f32 buffers on failure.

```sh
export RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Run under a supervisor enforcing the wall-clock limit and free-space reserve.
"$WHEEL_PY" -I -B probe.py run "$NEW_OUT" "$GPT2" "$INITIAL_ADAPTER" "$EXTENSION_SHA256"
python -I -S -B probe.py audit "$NEW_OUT/events.jsonl" --raw "$NEW_OUT/gradients.f32le"
```

The journal binds scheduled menu arguments, native loss reports and
gradient-byte hashes. It does not contain all parameter coordinates.
The optional local raw readback independently recomputes every block's
norm, cosine and surviving length in f64 from the original f32 vectors.
