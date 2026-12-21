# Crossing query bias at fit and read time

Does geometry improve learning, or does it change the answer at inference?
Fit the [same binding head](query_binding_attention.md) twice. Then evaluate
each set of parameters twice, with and without the additive decoder scores.
Comparing a plain decoder **without** a trained head against a biased decoder
**with** one cannot distinguish these effects.

## A frozen control

Rust and Python: `let control = blend.without_query_bias();` (omit `let`
and the semicolon in Python). WASM: `const control = blend.withoutQueryBias();`.
This returns a separate soft blend. Start fresh prefix caches. Keep both
checkpoint IDs. For a trained head, transfer the **parameter vector**, not
a bound readout or cache, across policies on the same base.

The control leaves the decoder, adapters, layer, QKV and outer selector
alone. It zeros self bias and mixes opposite scores equally in each expert.
The attractive metric basis has two negative distance channels, so the
control uses signed tangent on the same ball coordinates instead. Setting
`raw_gain=0` alone would give a positive gain. The control still computes
the intermediate features: it is not a fast path, a constraint on later
training, or a switch to remove other adapters. Check plain logits against
the same frozen decoder, not a different set of weights.

## A disjoint-name panel

Put [the examples directory](../bindings/st-py/examples/) on the Python path.
Use one token per name, item, alias, verb and separator. Supply a soft
`QueryGeometryBlend` with a full-coordinate expert. Each split has 24
distinct people, 12 blocks of two people, and four questions per block.
The two assignments in a block are related, not independent samples.
The four items and their aliases are shared across splits.

```python
import binding_geometry_ablation as study

# Replace the numeric fixture IDs with IDs from your own vocabulary.
packet, answers = study.prepare(range(8, 32), range(32, 56), range(56, 80),
                                80, 81, range(8))
# Use an empty Path for each run. Each logits file is 48*vocab_size float32s.
output.mkdir(exist_ok=False)
def emit(name, data):
    with (output / name).open("xb") as f:
        f.write(data)

pins = study.run(blend, vocab_size, packet, emit)
# Keep pins independently. Score only after all predictions have been saved.
scores = {p.stem: study.score(p.read_bytes(), vocab_size, answers)
          for p in output.glob("*.logits")}
```

The example saves 14 last-token panels, with position probabilities for
the 12 that use a head. It never trains the decoder or refits on test rows.

- `base.read_off` and `base.read_on`: decoder only.
- `aligned.fit_off.read_on`, for example: fit the matched head on ordinary
  attention, then apply those parameters to the supplied bias. Cross all
  four settings. Vary only `fit` to test learning, only `read` for inference.
- `exchanged`: the same four contrasts with training answers swapped
  between people. This preserves the item frequencies.
- `gain` and `prior`: the two matched policies after gain calibration,
  then with item offsets. These use separate calibration names. Do not mix
  calibration effects into the raw four-way comparison.

At fixed head parameters and identical QKV the position probabilities
should agree across the two reads. This does not imply identical logits.
`both` counts assignments where **both** target tokens strictly outrank
the rival (out of 24); `complete` requires both allocations (out of 12).
`assignment_nll` averages softplus of the negative sum of the two target
margins. A common preference for one item cancels in that sum, but can
still break a strict win. Always report full-vocabulary `nll` and `greedy`
(out of 48) separately. Neither the two-choice result nor teacher-forced
next-token accuracy establishes generation quality.
