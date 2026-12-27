# Which photograph is guaranteed?

A museum has three plinths A, B and C in a ring. For each of four flashes
a scarab starts at A. One torn log says it moved first to A once, B twice
and C once. Another log says it then stayed twice and moved clockwise
twice. The pairing is missing. **Must** a camera at B get a picture?

```python
import spiraltorch as st

# Rows: A, B, C after move one. Columns: stay, advance.
event = [[False, True], [True, False], [False, False]]
b = st.choice_event_bounds([1, 2, 1], [2, 2], event)
assert (b["minimum"]["count"], b["maximum"]["count"]) == (0, 3)
assert b["minimum"]["table"] == [[1, 0], [0, 2], [1, 0]]
assert b["maximum"]["table"] == [[0, 1], [2, 0], [0, 1]]
# The two default alignment orders BOTH give B positive mass.
menu = st.choice_weave_plan([1, 2, 1], [2, 2])
assert all(row[1] + row[2] > 0 for row in menu["basis"])
```

In the first world the arrivals at B both advance to C. In the second,
both stay and the arrival at A advances to B. The two logs are identical.
Even perfect fitting within the default [weave](choice-weave.md) menu
cannot supply the first world. A learned model is a proposal, not proof.
If you can take another measurement, [plan a discriminating question](choice-probes.md).

## Read the evidence

- Pass two lists of 2..64 unsigned 32-bit counts with the same positive
  total. A zero-count label is valid. These are counts of the **same**
  population, not two samples with arbitrary normalization.
- Use one boolean per pair. False means a miss, **not an impossible pair**.
  The bounds cover every nonnegative integer table with these row and
  column sums. For observed cell counts or exclusions use the limited
  mode below. This function does not consume model scores.
- Each endpoint returns its own feasible table and certificate. For the
  maximum, every True cell touches a row in `cover_left` or a column in
  `cover_right`. Sum the counts of those labels: no more events can fit.
  For the minimum the cover applies to **False** cells. Subtract that
  sum from `total`. Both certificates are tight. Witnesses need not be
  unique; do not assume every integer between the endpoints is attainable.
- For a path-dependent event use [a trace](choice-trace.md) with one
  declared path per pair in left-major order. Query each path, **not**
  the de-duplicated outcome index. For more than 64 paths, build the
  mask in chunks and submit a single complete event matrix.

```python
moves = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
pairs = [(i, j) for i in range(3) for j in range(2)]
t = st.choice_trace([0], width=3, paths=6, watch=1)
t = t.advance(maps=[moves[i] for i, j in pairs])
t = t.advance(maps=[moves[j] for i, j in pairs])
hits = t.frame()["first_hits"]
visited = [[hits[2*i+j][0] is not None for j in range(2)] for i in range(3)]
v = st.choice_event_bounds([1, 2, 1], [2, 2], visited)
assert (v["minimum"]["count"], v["maximum"]["count"]) == (2, 3)
```

A camera at the end can miss B every time, but the first move alone
guarantees two visits. Bounds on different events may require **different**
witnesses. They are not a joint law or a confidence interval.

Rust: `st_core::inference::choice_orbit::ChoiceEventRequest { left, right, event }.evaluate()?`.
In a loaded WASM module, call `choiceEventBoundsObject({left,right,event})`
or `choiceEventBoundsJson(text)`. Totals fit exactly in JavaScript numbers.
Both bindings use the same integer max-flow computation, including for
large inventories. No gradients or random completion of missing pairs.

## What if a sensor rules out a pairing?

Six tide pools are graded low, middle or high on two days. The two
inventories are trusted here; the pools are not individually labelled.
How many could have risen if a separate sensor saw **no** middle-to-high
transition? Setting the event bit to False would merely stop counting it.

```python
import spiraltorch as st

up = [[i < j for j in range(3)] for i in range(3)]
before, after = [2, 2, 2], [1, 2, 3]
no = st.choice_event_bounds(before, after, up, limits=[dict(row=1, column=2, upper=0)])
yes = st.choice_event_bounds(before, after, up, limits=[dict(row=1, column=2, lower=1)])
assert no["feasible"] and yes["feasible"]
assert (no["minimum"]["count"], no["maximum"]["count"]) == (1, 2)
assert (yes["minimum"]["count"], yes["maximum"]["count"]) == (2, 4)
impossible = st.choice_event_bounds(before, after, up, limits=[dict(row=1, column=2, lower=3)])
assert not impossible["feasible"] and impossible["minimum"] is None
print(impossible["obstruction"])
```

In this separate contract each limit names one distinct zero-based cell
and at least one endpoint. Endpoints are inclusive unsigned 32-bit counts;
omitted endpoints default to 0 and 4294967295. For an exact observation
set both to the same value. Use a nonempty list of named records. Null,
duplicate, inverted or out-of-range specifications are errors. Malformed
input, impossible evidence and a feasible table with zero events differ.
For uncertain inventories, evaluate each admissible pair of margins,
discard only infeasible pairs and take the outer extremes. An empty set
of feasible pairs means the assumptions conflict.

### Verify the certificate

The solver reserves the lower bounds, then routes all remaining counts
at minimum cost. The upper endpoint minimizes **misses**. Each endpoint
includes the table and two integer potential vectors instead of a cover.
Check the margins, cell limits and counted hits. In each cell let
`c` be 1 for a hit at the minimum (a miss at the maximum), otherwise 0.
Let `r = c + left_potential[i] - right_potential[j]`. Require `r >= 0`
below the upper bound and `r <= 0` above the lower bound. Thus no legal
change can reduce the cost: the potential terms cancel at fixed margins.

An infeasible report has no endpoints. For a `lower` obstruction add the
mandatory cells of the indicated row or column: they exceed its inventory.
For a `cut`, first subtract the lower bounds from supplies, demands and
capacities. Add the residual supplies **outside** the listed rows, demands
**inside** the listed columns and capacities from listed rows to unlisted
columns. This is `available`, strictly below the residual total `required`.

Rust: `ChoiceLimitedEventRequest { left, right, event, limits }.evaluate()?`.
WASM: `choiceLimitedEventBoundsObject({left,right,event,limits})` or
`choiceLimitedEventBoundsJson(text)`. As with the unrestricted method, keep
requests inside the binding budget (8,500 nodes, 256 KiB). In particular,
specify only cells with additional evidence. Never split the inventory
to fit a request: partial bounds need not hold for the combined problem.

## Ask one decisive question

Seven matches pair an east player with a west player. Only the numbers
from each of three clubs survive. A vs C was forbidden; at least one B vs
C was required. Call an extra referee if at least five matches cross club
boundaries. Could a single yes/no question settle this?

```python
import spiraltorch as st

east, west = [3, 2, 2], [2, 3, 2]
different = [[i != j for j in range(3)] for i in range(3)]
known = [dict(row=0, column=2, upper=0), dict(row=1, column=2, lower=1)]
questions = [dict(row=i, column=i, at_least=1) for i in range(3)]
report = st.choice_event_question(
    east, west, different, limits=known, threshold=5, questions=questions,
)
assert report["before"] == {"minimum": 3, "maximum": 7, "decision": None}
assert report["reason"] == "ask" and report["resolving"] == [1]
split = report["branches"][report["selected"]]  # is there a B vs B match?
assert split["yes"] == {"minimum": 3, "maximum": 4, "decision": False}
assert split["no"] == {"minimum": 5, "maximum": 7, "decision": True}
# If the reply is "no", check the endpoint tables and potentials:
proof = st.choice_event_bounds(east, west, different, limits=[
    *known, dict(row=1, column=1, upper=0),
])
assert proof["feasible"] and proof["minimum"]["count"] == 5
```

Only `before` describes current knowledge. The branches are hypothetical:
without a reply we still hold. A missing range means **impossible**; a
range with `decision=None` means **possible but ambiguous**. False means
definitely below the threshold, not a missing or contradictory reply.
Use `is None`, including for `selected`, since question 0 is valid.

Provide 1..64 distinct questions. Each compares a zero-based cell count
with a positive unsigned 32-bit cut. The overall threshold must be in
1..total. For a cut k, 'yes' adds a lower bound k; 'no' adds an upper
bound k-1. Intersect with any existing limit on that cell, never weaken
it. The solver checks both extrema over **all** compatible integer tables
per answer, not just the two original witnesses. It does not enumerate
matchings or assign probabilities. Questions returning two feasible,
definite, opposite decisions are listed in input order. Put cheaper
questions first: `selected` is the first such ID. For `infeasible`,
`already_decided` and `no_resolving_question` no ID is selected. The
last case rules out only this particular menu of single questions.

When priors, noise or a limited catalogue of hypotheses matter, consider
[statistical probe design](choice-probes.md) separately. It scores
information or predicted risk; it does not certify either answer.

Rust: `ChoiceEventQuestionRequest::evaluate` (use an empty vector for no
limits). WASM: `choiceEventQuestionObject({left,right,event,threshold,questions,limits})`
or `choiceEventQuestionJson(text)`. Omit limits if there are none.
