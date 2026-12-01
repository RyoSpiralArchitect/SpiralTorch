# The query leaves a direction; swapping the facts almost reverses it

On a single frozen GPT-2 small starting adapter, changing the question as
well as the correct color left a median **5.73%** of a normalized geometry
step. Reversing the label on the *identical* prompt left at most **0.000048%**.
The history gate carried **99.22%** of the pooled squared residual on the
12 query pairs. It is sensitive to this contrast; that did **not** demonstrate
better answers or a learned association.

## Registered measurements

The [protocol and API](README.md) were committed at `2fe20dc` before the
single CPU attempt. **72 gradients**, **84 comparisons**, **6/6 previous
first-step anchors matched**; no real-model updates, held-out calls or
generation. Runtime was 11.29 s, not a throughput benchmark. Torch, NumPy,
Transformers, MLX and tokenizers were absent from the runner's loaded
modules at completion.

| Contrast at the same weights | Pairs | Median surviving length | Min to max |
| --- | ---: | ---: | ---: |
| Same facts, change query and answer, two-color CE | 12 | 5.734% | 3.334% to 7.522% |
| Same contrast, full-vocabulary CE | 12 | 86.404% | 74.907% to 91.632% |
| Same facts, change query, hold target fixed, two-color CE | 24 | 99.828% | 99.717% to 99.944% |
| Same prompt, reverse target, two-color CE | 24 | 0.000018% | 0.000007% to 0.000048% |
| Same query, swap fact colors and true answer, two-color CE | 12 | 1.962% | 1.359% to 3.080% |

Length is relative to **one globally normalized member**, not the raw
gradient or a measured loss change. Same-prompt calibration passed. The
registered criterion that *all* opposing-query pairs retain less than
1% **failed** (none did). The gate-majority criterion passed; the bias
accounts for the remaining 0.78% of the pooled squared residual. These
overlapping controls are not independent test samples.

## Post hoc: where the epoch cancels

We averaged the saved directions first across queries at each assignment,
then across the two color assignments inside each fact block, then across
six blocks. The table shows the **mean of group lengths** at each stage,
not the median above. Each of the 24 training examples gets equal weight.

| Objective | After pairing queries (12 groups) | After balancing assignments (6 groups) | All blocks together |
| --- | ---: | ---: | ---: |
| Two-color CE | 5.602% | 0.252% | 0.133% |
| Full-vocabulary CE | 84.170% | 84.090% | 64.528% |

The two assignment means pointed against each other in **all six blocks**
under two-color CE (cosines -0.9995 to -0.9864); under full CE they
pointed together (+0.9913 to +0.9989). This is a grouping of gradients
at one origin, **not** a replay of the training order.

As a separate cross-check we multiplied the negative mean by the original
24-step budget, 24/256, and compared the predicted vector to the
[earlier six saved endpoints](../RESULTS.md). For two-color CE, predicted
length was 0.00012483, observed 0.00012468 to 0.00012475, with cosine
above 0.99998 and relative **vector** error below 0.63% in each order.
For full CE the corresponding error was below 0.031%. No additional model
was evaluated. The old endpoints all scored 8/16; a close geometric
prediction is not evidence of language quality.

The next comparison worth making is a history update conditioned on the
queried key, against a shared gate with the same trainable budget and
step length. Test whether swapping the fact assignment now preserves a
useful learning direction **and** whether both paired queries are
answered correctly on fresh examples. This is a hypothesis, not a result.

## Verify

The [journal](events.jsonl) and [registered results](results.json) can be
checked without model weights or an ML library:

```sh
python -I -S -B probe.py audit events.jsonl --expected results.json
```

With the privately retained f32 gradient bytes, add
`--raw "$RUN/gradients.f32le"` to independently recompute all block sizes,
cosines and residuals. The [post hoc hierarchy](hierarchy.json) additionally
needs the previous initial and six final adapter files, verified by digest:

```sh
python -I -S -B hierarchy.py events.jsonl "$RUN/gradients.f32le" "$PREVIOUS_RUN"
```

After independent review the native operator was hardened for nearly
opposite directions at unequal scales. The original journal and wheel
were retained, **not** regenerated with the fix. From the repository root,
the repaired implementation can read the same original bytes without
loading a model:

```sh
ST_CUE_RUN="$RUN" cargo test -p st-nn --lib replay_saved_cue_gradient_pairs -- --ignored --nocapture
```

Across all 252 recorded lengths (84 pairs times total/gate/bias), the
maximum absolute difference was 1.12e-16 or less; the maximum relative
difference was 8.02e-11 or less. This check does not substitute for
directed tests at cancellation scales much smaller than those in GPT-2.
