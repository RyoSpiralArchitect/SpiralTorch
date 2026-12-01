# Same travel, different endpoints, no better cue binding

We ran the [registered protocol](README.md) once on a local GPT-2 small
CPU checkpoint, with no retries. Registration and runner: `08021ea`.
All 144 geometry updates and 128 held-out reads completed (41.3 seconds
on this machine, not a speed benchmark). Torch, NumPy, Transformers,
MLX and the tokenizer were absent from the runner's loaded modules at
completion. Every endpoint
retained the initial decay rate. The six trained endpoints used the
same 16 held-out prompts, not three independent evaluation sets.

| Training order | Full CE: conditional NLL | Two-color CE: conditional NLL | Difference (two-color minus full) | Both-correct query pairs (full / two-color) |
| --- | ---: | ---: | ---: | ---: |
| 13 | 0.70398221 | 0.70399261 | +0.00001040 | 0 / 0 of 8 |
| 29 | 0.70398136 | 0.70399244 | +0.00001108 | 0 / 0 of 8 |
| 61 | 0.70398289 | 0.70399261 | +0.00000972 | 0 / 0 of 8 |

The predeclared directional and behavioral gates both failed. Lower NLL
is better: the mean conditional difference was **+0.00001040 nats**,
not a decrease of at least 0.001 in every order. Bare, initial and all
six endpoints chose the gold color in **8/16** cases with no ties. They
also had no *both-wrong* pairs: each retained one winning color across
each pair of queries about identical facts, not necessarily identical
logits. Full-vocabulary NLL was about 0.001247 lower for full CE than for
two-color CE; almost all of that difference was coverage, not choice.
Neither trained arm surpassed the bare model's 2.081927 full NLL.

## What happened to the updates?

**Post hoc, no additional model calls.** We summed the realized lengths of
the 24 updates in each run and measured the Euclidean distance between
the initial and final stored f32 gate/bias values. Retention did not move.

| Objective | Distance traveled | Distance from start across orders | Fraction of travel retained |
| --- | ---: | ---: | ---: |
| Full CE | 0.093750 | 0.060481 | 64.51% |
| Two-color CE | 0.093750 | 0.00012468 to 0.00012475 | 0.133% |

The two-color updates did move the adapter each time; their **net
displacement** nearly canceled over a balanced epoch. This does not
establish which examples or channels cause the cancellation, or show
that equal endpoint distances would make their predictions equivalent.
The next discriminating test is to inspect the two opposing cue
gradients at **one identical starting adapter**, using training prompts
only, and compare bias with the history-dependent gate before designing
a new geometry.

That [same-origin measurement is now available](cue-directions/RESULTS.md):
the query left a measurable gate direction, but balancing the two fact
assignments nearly canceled it.

## Verify

The [full journal](events.jsonl) includes every before/after call marker,
menu readout, gradient objective and realized step, with its owner.
[Registered results](results.json) can be checked without any ML runtime:

```sh
python -I -S -B study.py audit events.jsonl --expected results.json
```

[Displacements](path.json) are measurements from the privately retained
run, not independently recoverable from the checkout alone. The journal
reproduces path lengths and independently yields conditional NLL from
the two candidate logits; coverage and full NLL are native-reported and
their sum relation is checked. To reproduce endpoint distances with
the seven retained or regenerated adapter files, run
`python -I -S -B path_readback.py "$RUN_DIRECTORY"`. It checks each saved
adapter against the journal before comparing the f32 coordinates.
Plan SHA-256: `780de9ff7a60883aea5c454adba28691539317fb0583daec4f3e0c86dbc3ac37`.
Journal: `fc588fbd979fd6eeb1acaf1d2bd3038475709041c53762f9979fa260227d0e6c`.
CPU wheel: `c5e740701dcfe9db76f47703b429207f1835a130b1a9478dd01e40df2b6fb9cc`.
