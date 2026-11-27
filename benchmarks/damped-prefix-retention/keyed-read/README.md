# Registered: does a query-keyed history improve GPT-2 binding?

**Protocol only. No real-model measurements are claimed here.** The
[geometric mechanism and executable synthetic control](../../../docs/python/keyed-prefix-transport.md)
are separate from this comparison. The test is motivated by [cancellation
under assignment swaps](../objective/cue-directions/RESULTS.md), not by
knowing how the keyed arm performs on these prompts.

Use the [frozen matrix](plan.json). The 24 training rows and three orders
are identical to the earlier two-color experiment. The 16 newly prepared
held-out rows ask about labels and jars. Each of four fact blocks has two
assignments and two queries per assignment. Check the matrix without
weights, tokenizer or ML libraries:

```sh
python -I -S -B prepare.py --verify
```

To reproduce the bytes offline, run `python -I -B prepare.py "$GPT2" "$NEW_PLAN"`
with the registered local tokenizer installed. Both the tokenizer digest
and single-token continuations are checked. SHA-256:
`dc5ec0d293e351e88a7ba9b77e994b1948cf045cbf4d6318e55caa95f2014a9c`.

## Controlled run

Use the same pinned GPT-2 small CPU base, portable host math, packed
forward readout, f32 vocabulary accumulator and final MLP. Attach either
ordinary damped transport or disk-keyed damped transport. Both start
with gate and bias zero, quarter-turn rotation, strength 0.5 and frozen
retention 0.75: **1,536 trainable parameters** in each arm. No LoRA or
base updates. Verify that initial menu reports match exactly before
attributing any later differences to learning.

- At the common functional origin, measure 24 two-color gradients per
  arm. Normalize over all trainable coordinates only; compare the
  length of the mean (one equal vote per training row). The registered
  mechanism prediction is keyed > uniform. It is not a quality metric.
- Independently restart both arms in each training order. Train only on
  the assigned answer, conditional on the two declared colors. Take one
  native geometry step of length 1/256 per example, never stretching
  individual parameter blocks. Require realized distance within 0.1%
  and an unchanged retention logit on every step.
- Score the same 16 held-out rows at the two initial models and six
  endpoints **only**. Count a query pair as correct only if both gold
  colors strictly beat their rivals; ties do not count. The behavioral
  gate requires at least one additional both-correct pair **and** mean
  two-color NLL at least 0.001 lower for keyed than uniform in each of
  the three orders. Report negative, split and null outcomes as such.

Bounds: 48 initial training gradients, 144 updates, 128 held-out reads,
one offline CPU attempt, 600 seconds, one thread, 4 GiB free-space
floor, first failure stops. Keep the journal, all six endpoints and
initials; do not optimize against this held-out set or treat the three
orders as independent test sets. Match parameters, update travel and
data, **not** wall time or cache capacity. This is neither a language
generation benchmark nor a general result about Transformers.

## Evidence before the GPT-2 run

| Checked | Observation | Scope |
| --- | --- | --- |
| [16-example synthetic control](synthetic-reference.json) | After one equal-rate update: 16 uniform ties, 16 strict keyed answers, 8/8 both-query pairs | Independent explicit-lag Python calculation; identical report on 3.9.6 and 3.12.6. The prior native wheel also produced all 16 uniform ties. Not a keyed-wheel result. |
| [Actual Rust plane kernel](plane-check.json) | Maximum absolute forward/input-VJP/retention-VJP errors below 7e-16; constant-prefix retention derivative exactly zero | Rust 1.100 compiled the production plane and rotation math to in-memory WASM; Node executed 54 cases. The reference enumerated lags in complex arithmetic and differentiated by an imaginary perturbation of 1e-20. Not a full decoder, package or speed test. |

The plane check crossed lengths 1, 2, 5, plane widths 1 and 2, all three
rotation choices and retentions 0.1, 0.5, 0.9. A separate two-identical-row
check used `11*2^53`; a constant read cannot train the decay. The
implementation centers its covariance and differentiates the differences
between incoming and prior means so this case does not spuriously move
the retention logit.

The host Rust crate, including its test code, was type-checked. At this
checkpoint no new package was linked and the full integration tests on
the new wheel and WASM package were **not** run. To run those with normal
build capacity, use the repository's portable math targets, then:

```sh
cargo test -p st-nn --lib keyed_
python -I -B bindings/st-py/tests/test_native_damped_prefix_transport.py
python -I -B bindings/st-py/examples/native_keyed_prefix_recall.py
python -I -B bindings/st-py/tests/test_native_damped_prefix_transport.py --emit-keyed-bridge "$NEW_BRIDGE"
ST_KEYED_DAMPED_TRANSPORT_BRIDGE="$NEW_BRIDGE" node bindings/st-wasm/tests/native_causal_lm_node.mjs "$WASM_JS"
```
