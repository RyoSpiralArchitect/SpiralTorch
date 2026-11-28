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

## Run and replay

Use Python 3.10+ with the development CPU wheel installed. From this
directory, let `$EXT_SHA256` be the independently recorded SHA-256 of
the installed **native extension**, not the wheel archive. `$PARENT`
is an existing local directory, `$GPT2` the pinned offline snapshot:

```sh
python -I -B run.py preflight "$PARENT" "$EXT_SHA256"
python -I -B run.py run "$PARENT/attempt-1" "$GPT2" "$EXT_SHA256"
python -I -S -B run.py audit "$PARENT/attempt-1" "$EXT_SHA256"
```

Preflight reads no model files. The runner refuses an old extension, an
existing attempt directory or less than 4 GiB free. Select one study
parent up front: a persistent plan claim under it prevents a second
attempt under a new name, even after failure. This is a local guard, not
a lock across different parents or machines. It uses one CPU
thread, a separate 600-second watchdog, and no model downloads. Stop on
the first failure; do not create a second attempt to turn it green.
The two native constructors have distinct required artifact schemas.
Every order restarts from the corresponding initial geometry. At steps
12 and 24 the runner saves and **reopens** the checkpoint before the
next update or the first endpoint score. This exercises successful
geometry-only continuation, not recovery of an interrupted experiment.

Audit needs the same runner sources and the complete local evidence:
the attempt record, journal, 14 geometry checkpoints (2 initials, 6 midpoints, 6
endpoints) and the 48 observed training gradients in gate-then-bias
little-endian f32 order. It recomputes normalized direction lengths and
paired behavior gates without importing SpiralTorch or opening GPT-2.
Numerical identity and language quality are different claims.

```sh
python -I -S -B test_run.py         # contracts only, no model calls
python -I -B test_run.py --native   # complete harness on artificial tiny weights and token IDs
```

## Evidence before the GPT-2 run

| Checked | Observation | Scope |
| --- | --- | --- |
| [Train the cue axis on next-token gradients](axis-retrieval-summary.json) | When unseen markers requested left vs right, both answers were correct in 0/54 matched pairs for all five arms. Fitted-axis NLL 2.45475 vs 2.45335 neutral and 2.44889 with a learned shared cue. **Neither registered gate passed.** | 6 markers, 3 payload IDs, 3 folds on one synthetic decoder. The two learned selectors used real vs scrambled training targets; cue updates always used the true targets. [Plan](axis-retrieval-plan.json), [full scores](axis-retrieval-results.json), [client checks](axis-retrieval-clients.json). |
| [Does input-coordinate magnitude transfer?](cue-magnitude-results.json) | On 72 unseen-marker inputs, full-vocabulary NLL was 2.38241 continuous, 2.38337 unit polarity, 2.38177 train-RMS polarity, and 2.37948 neutral. Continuous beat both polarity controls in only 1/3 folds. **Failed the fixed gate.** | Public width-3 fixture, targets set by token rank independently of embeddings. Eight of nine non-anchor coordinates had interior magnitudes. 36 cue updates, zero model updates. [Frozen inputs](cue-magnitude-inputs.json), [plan](cue-magnitude-plan.json), [native client checks](cue-magnitude-clients.json). |
| [Learn a cue on frozen prefixes](frozen-cue-learning.json) | Four fixed-length steps on a shared cue: mean hidden-read loss on eight different prefixes was 8.6634e-7 unchanged, 4.7551e-7 downhill, and 1.3865e-6 uphill. All eight had that ordering. No decoder parameters changed. | Teacher-generated hidden targets, not language scores. The installed macOS CPU wheel, Node and Chrome also compared 9 forward reads, 6 neutral-cue steps and 6 nonneutral pullbacks. [Run the example](../../../docs/python/keyed-prefix-transport.md#learn-a-cue-without-changing-the-decoder). |
| [Linked development packages](linked-clients.json) | One Python update, a WASM update, and a Python restore: the keyed endpoint matched the independent Python update byte for byte on Linux and macOS. Node and Chrome also checked all 9 pinned cue reads. | Artificial decoder only; no Torch or NumPy in either installed Python environment. In the separate synthetic recall control both wheels gave 16 uniform ties vs. 16 strict keyed answers (8/8 pairs). Not a GPT-2 score. |
| [Read a written prefix with a new cue](cached-cue-kernel.json) | 180 histories x 4 probes, plus 8 two-fact controls: all 2,388 f32 coordinates matched independent lag enumeration. Both opposite probes selected their corresponding value in 8/8 controls; the neutral value tied in 8/8. | Rust moment updates and read compiled to an isolated WASM kernel. Python/Wasmtime and Node agreed on 188 valid cases and 2 rejections. Not a linked Python decoder, browser package or pretrained evaluation. |
| [Cross-client checkpoint](checkpoint-exchange-uniform.json) | Python SGD -> WASM SGD -> Python restore. Independent second update byte-identical; all 11 logits matched, including cached inference | Ordinary transport, artificial width 3, one suffix. Checkout Python facade over the preserved native binary, and preserved WASM in Node; no keyed-package or pretrained evidence. [Reproduce](../../../docs/python/keyed-prefix-transport.md#continue-a-python-update-in-wasm). |
| [16-example synthetic control](synthetic-reference.json) | After one equal-rate update: 16 uniform ties, 16 strict keyed answers, 8/8 both-query pairs | Independent explicit-lag Python calculation; identical report on 3.9.6 and 3.12.6. The prior native wheel also produced all 16 uniform ties. Not a keyed-wheel result. |
| [Actual Rust plane kernel](plane-check.json) | Maximum absolute forward/input-VJP/retention-VJP errors below 7e-16; constant-prefix retention derivative exactly zero | Rust 1.100 compiled the production plane and rotation math to in-memory WASM; Node executed 54 cases. The reference enumerated lags in complex arithmetic and differentiated by an imaginary perturbation of 1e-20. Not a full decoder, package or speed test. |

The plane check crossed lengths 1, 2, 5, plane widths 1 and 2, all three
rotation choices and retentions 0.1, 0.5, 0.9. A separate two-identical-row
check used `11*2^53`; a constant read cannot train the decay. The
implementation centers its covariance and differentiates the differences
between incoming and prior means so this case does not spuriously move
the retention logit.

The read-only cue matrix crossed lengths 1, 2, 5, 17, 64; widths 1, 2,
3, 7; retentions 0.1, 0.5, 0.9; and all three rotations. Flattened
input coordinate `i` was `((19*i+3)%37-18)/8`; the four probes were
zero, `q[j]=(j-1.5)*2.25`, `-q`, and `q` again. The oracle enumerated
only written rows with lag `length-1-position` and rounded the result
to f32. The decoder regression separately uses real captured site inputs
for attention, MLP and block output, testing full prefill, suffix forks
and both chunked constructors. Run it on a linked development build:

```sh
cargo test -p st-nn --lib query_cached_geometry_reads_the_named_site
cargo test -p st-nn --lib one_written_prefix_answers_both_cues
```

The linked Rust oracle initially failed **before reading anything**: the
fixture placed geometry on a block and inside the same block. The corrected
fixture puts attention and MLP on block 0, and the whole-block placement on
block 1. Admission rules and numerical assertions are unchanged. All 1,402
enabled CPU library tests passed; the one private-buffer replay is ignored.
These checks do not consume the registered language evaluation.

To reproduce, install the development wheel built with
`--no-default-features --features python-default,cpu,portable-host-gelu,portable-host-attention-exp`.
Build `spiraltorch-wasm` for `wasm32-unknown-unknown` with
`--features nn,portable-host-gelu,portable-host-attention-exp`; generate web
glue with the lockfile-matched `wasm-bindgen` (0.2.129 for this record).
From the repository root:

```sh
cargo test -p st-nn --lib keyed_
python -I -B bindings/st-py/tests/test_native_damped_prefix_transport.py
python -I -B bindings/st-py/tests/test_native_geometry_checkpoint_io.py
python -I -B bindings/st-py/examples/native_keyed_prefix_recall.py
python -I -B bindings/st-py/tests/test_native_damped_prefix_transport.py --emit-keyed-bridge "$NEW_BRIDGE"
ST_KEYED_DAMPED_TRANSPORT_BRIDGE="$NEW_BRIDGE" node bindings/st-wasm/tests/native_causal_lm_node.mjs "$WASM_JS"
```

The [exchange and browser instructions](../../../docs/python/keyed-prefix-transport.md#continue-a-python-update-in-wasm)
exercise an actual second update across runtimes and the optional browser
reference. Numerical agreement here is not evidence of natural-language quality.

## Paired role retrieval

The [fixed plan](paired-role-plan.json) and [inputs](paired-role-inputs.json)
were set without looking at these outputs. Position 1 now contains a filler
instead of a payload, so no prompt repeats the previous axis experiment.
The four residual objectives share the same training-only axis, frozen common
vector and update distance. The decoder never updates. The [complete result](paired-role-results.json)
retains all 648 vocabulary rows; the [summary](paired-role-summary.json) is
recomputed from them. Shared-only has the lowest pooled NLL; all six arms
still choose the same payload under opposite instructions in all 54 frames.
An **exploratory** read of the frozen embeddings found that one held marker
pair already occupied opposite poles (+1 and -1). Even that fold had zero
both-correct frames. This rules out identical input coordinates as a complete
explanation, not other routing, learning or readout limitations.

```sh
python -I -S -B examples/learn_paired_role_cue.py --plan-only
python -I -S -B benchmarks/damped-prefix-retention/keyed-read/audit_paired_role.py
# Optional: actual synthetic learning, with a matching installed dev wheel.
python -I -B examples/learn_paired_role_cue.py --output /path/to/new-result.json
python -I -B bindings/st-py/tests/test_native_role_cue.py --emit-bridge /path/to/new-bridge.json
ST_ROLE_CUE_BRIDGE=/path/to/new-bridge.json node bindings/st-wasm/tests/native_causal_lm_node.mjs "$WASM_JS"
```

## Direction versus reach

This [registered probe](role-margin-plan.json) uses only the previous **training**
frames, saved input axes and cue vectors. No refit or test-prefix evaluation.
Each frame keeps the originally weaker lane fixed for all comparisons; changing
which lane is weaker cannot disguise a reversal. Numbers below compare its
gold-minus-foil logit margin with the shared-only starting point.

| Role vector | Improved but still wrong or tied | Worsened | Crossed zero |
| --- | ---: | ---: | ---: |
| Previously learned | 57 | 51 | 0 |
| Sign-reversed | 53 | 55 | 0 |
| Direction chosen for this labeled frame | 108 | 0 | 0 |

The learned direction was mixed across folds (18:18, 21:15 and 18:18).
At the original cue the optimistic **linear** gain for the initially failing
lane, `radius * ||gradient||`, fell short of its deficit on all 108 frames.
Its median share of the required change was 1.32%. The per-frame candidate
also never closed the gap under actual nonlinear scoring. This is neither a
global nonlinear impossibility proof nor a deployable per-prompt predictor.
It motivates comparing where the signal is attenuated before changing the loss
or increasing the gain.

[Training inputs and checkpoints](role-margin-train.json) |
[Raw scores and candidates](role-margin-results.json) |
[Verified summary](role-margin-summary.json).
Replay without a model:
`python -I -S -B benchmarks/damped-prefix-retention/keyed-read/audit_role_margin.py`.
To repeat the actual measurement using a matching local development wheel:
`python -I -B examples/probe_role_margin.py --output /path/to/new-probe.json`.

## Where the role enters

The [registered site comparison](role-site-plan.json) keeps the same training
frames, origin, learned vectors, radius and gain. One question needs no new
decoder run: even if the role were sent straight to the **normalized** row,
how much could the frozen head move the preferred-minus-alternative margin?
The route has magnitude at most one. A vector of length at most `r` can
therefore gain at most `r * ||W_preferred - W_alternative||` at this site
in real arithmetic. The [exact squared comparison](role-site-head-bound.json)
rules out a strict crossing on 36/36 initially weak training lanes in **each**
fold (108/108). No new model was run for that finding. It is about an
additive shift and a fixed budget relative to the recorded origin; it is
neither a bound on pre-normalization shifts nor a replay of rounded logits.

Replay the algebra with `python -I -B examples/probe_role_sites.py`. With
a matching **new** wheel, `python -I -B examples/probe_role_sites.py --native
--output /path/to/new-sites.json` measures the three actual forward paths
and their local derivatives. An older wheel is rejected, not simulated.

Before that training-input probe, the small cross-client gate compares Python
with WASM on one **different, public synthetic prefix**. With matching source
builds installed and fresh output paths:

```sh
python -I -B bindings/st-py/tests/test_native_role_sites.py --emit-bridge "$OUT/python-role-sites.json"
node bindings/st-wasm/tests/run_role_site_exchange.mjs "$WASM_JS" "$OUT/python-role-sites.json" "$OUT/wasm-role-sites.json"
```

The inputs, model identity, geometry identity, marker and ordered token IDs must
match exactly, as must the reported attention-exponential and GELU policies.
Use the same portable features on the two builds. All 65 computed values
(including full vocabulary logits and both cue gradients) are compared with
`abs=2e-7` and `rel=2e-5`; the result records
the maximum difference by quantity and fingerprints the Python receipt and WASM
bytes. A second Python receipt cannot substitute for a WASM result. The general
browser/Node smoke test alone does not establish cross-client agreement. `node --test
bindings/st-wasm/tests/role_site_exchange.test.mjs` checks the validator with
artificial reports only; it does not run either model.

To verify the **normalized role contrast API** on that same prefix, add
`--with-contrast` to both commands (on Node, before the glue path) and use
fresh filenames. Each client calls its Rust method on the same displacement.
The extended result compares all seven analytic values exactly on this
fixture (three axis coordinates, both norms, signed change and same-length
gain); the rounded forward change is checked separately. The original
65-value check still runs, but its receipt alone does not pass this mode.

### Can a vocabulary bias stand in for the instruction?

These are **training-only algebraic controls**, not new model predictions.
They use the same 108 saved pairs and the two neutral logits per instruction.
At the normalized site, one fixed role vector changes the ideal logits by
`s * u`, with `u = W*d`. Relaxing `u` to arbitrary vocabulary offsets and
removing the radius limit gives the intervention every advantage.

* **One signed role per fold:** the two anchor markers require opposite signs.
  Among the 18 anchor-marked weak lanes in each fold, each of the three payload
  pairs demands both orders three times each. At least 9 lanes per fold must
  miss. Even granting all 54 non-anchor lanes a success, the ceiling is
  **81/108 weak lanes**, not an achieved score. [Counts and opposing frame IDs](normalized-role-order-bound.json)
* **Independent offsets for every marker:** all 36 weak-lane ordering
  constraints per fold are compatible. In fact, the *same* token order
  `8 > 7 > 6` satisfies all 108 weak-lane preferences without reading the
  instruction at all. This is a property of these baseline-selected lanes,
  not evidence for a marker-specific model. [Orders by marker](normalized-role-marker-order-bound.json)
* **Require both instructions to win:** a marker-independent offset changes
  their signed margins to `m_left + x` and `m_right - x`. Both can be
  strictly positive only if `-m_left < x < m_right`. Using exact differences
  of the saved logits, **58/108 pairs** have no such interval (22, 18, 18
  across folds; no ties). The other 50 have an interval *per pair*, not a
  demonstrated single shared correction. [Paired control](paired-constant-logit-control.json)

Thus an unlimited step does not resolve every signed-role conflict, and a
gain on the weak lane alone does not demonstrate retrieval. A subsequent
learning comparison should score both instructions and include a fixed
token-bias control. These bounds do not cover rounded inference, nonlinear
history/residual interventions, or unseen prompts. The registered native
site probe remains separate.

Run `audit_normalized_role_order.py` in this directory with Python, first
without flags, then with `--per-marker` or `--paired-control`. The first
two runs count the maximum compatible strict orders by an integer subset
recurrence; the last checks the interval without fitting offsets. None
loads a model, updates weights, or reads the study's held-out prompts.

### Did the history cue change the instruction contrast?

Replay the **recorded history logits** for the same 108 training pairs.
Each pair has the same suffix and two candidate tokens; only the instruction
marker swaps. Define `m_left` and `m_right` as gold minus foil **for that
instruction**. The Rust paired-gap rank coordinate is
`R = (m_left + m_right) / 2`: a fixed preference for either vocabulary
token adds to one margin and subtracts from the other. A change in `R`
therefore measures something that a fixed additive output bias alone cannot
explain. For every rank change counted as up or down, even the full rounding cells of all eight
stored f32 logits exclude zero change. This accounts for final-logit
rounding, not earlier numerical error inside the model.

| Compared with the shared cue | Rank up / down | Both margins up / down | One up, one down | Bias interval opened / closed | Both correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned history role | 58 / 50 | 29 / 27 | 52 | 8 / 1 | 0 |
| Sign-reversed learned role | 50 / 58 | 28 / 29 | 51 | 4 / 10 | 0 |
| Label-informed proposal for each pair | 84 / 24 | 56 / 0 | 52 | 11 / 1 | 0 |

The unchanged cue had 108 unresolved rank changes and no interval crossings.
The learned role improved the initially weak instruction in 57 pairs, **13
of them while making the rank worse**. Its mean rank gain was +0.000844
logits (sign reversal: -0.000818). Even the label-informed proposal, which
helped every weak instruction, reduced the rank on 24 pairs. Opening a bias
interval only makes two correct answers *possible* after some additional
pair-specific vocabulary shift; no shift was fitted and none of the arms
actually got both answers right. This is an instruction-dependent response
in a synthetic training set, not successful retrieval or a held-out gain.

[Per-fold and pooled results](recorded-role-response.json).
Reproduce them with `python -I -B benchmarks/damped-prefix-retention/keyed-read/audit_role_response.py`.
No model, update, or new evaluation data is needed.
