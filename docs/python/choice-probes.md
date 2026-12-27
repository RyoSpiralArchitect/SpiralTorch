# Which question should we ask next?

Four plausible transfer records disagree about which shelves to inspect.
A and B make the same split. C asks about a different distinction. D
contains no information about these records. We have time for two checks.

```python
import spiraltorch as st

answers = [  # rows are questions, columns are hypotheses
    [1, 1, 0, 0],  # A
    [1, 1, 0, 0],  # B
    [1, 0, 1, 0],  # C
    [0, 0, 0, 0],  # D
]
plan = st.choice_probe_plan(answers, budget=2)
assert plan["selected"] == [0, 2]
assert plan["inert"] == [3]
assert [[q["id"] for q in group] for group in plan["near_best"]] == [[0, 1, 2], [2]]
# Only because these are noiseless and the four records are exhaustive:
assert len(set(zip(answers[0], answers[2]))) == 4
```

You supply predicted yes probabilities, not outcomes or labels. A row does
**not** have to sum to one. For example, each hypothesis could be an
ordering in a [weave](choice-weave.md). Compute the visit probability
under each ordering **before** choosing where to collect a count:

```python
import spiraltorch as st

def camera(left, right, slot):
    slides = [0, 1, 2]
    choices = [(a, b) for a in slides for b in (0, 1)]
    event = [(a + b) % 3 == slot for a, b in choices]
    basis = st.choice_weave_plan(left, right)["basis"]
    return [sum(p for p, hit in zip(row, event) if hit) for row in basis]

rows = [camera([1, 2, 1], [2, 2], slot) for slot in range(3)]
print(st.choice_probe_plan(rows, 1)["selected"])
```

The result depends on the hypotheses. A blind spot in the menu can be
shared by every question. To check a guarantee without that modeling
assumption see [event bounds and counterexamples](choice-event-bounds.md).

## Geometry and selection

For a probability p choose a coordinate, then subtract its row mean:

- `"root"` (default): (sqrt(p) - sqrt(1-p)) / sqrt(2). This is the
  tangent projection of the two square roots at a fair Bernoulli, not
  the full spherical distance or the logarithm map.
- `"probability"`: p. Their derivatives agree at p = 1/2. For rows
  [.4, .6] and [0, .15] the probability rule prefers the first split;
  root prefers the second. Neither preference guarantees better learning.

Starting from M = ridge I, choose the remaining nonconstant centered
row x with largest x' M^(-1) x. Report the natural log of one plus this
score and update M by x x'. This greedily grows the regularized log
determinant, not expected accuracy or information in bits. Rust updates
a Cholesky factor. Exact ties favor the earlier row; numerically close
scores can reorder. No answers, labels, learned prior, GPU or provider
are needed. The design is fixed before sampling. Collect the responses
separately; deterministic checks can use [choice_decision](#decide-or-hold-after-observing-checks).

Both planners return `near_best` in selection order. Each group lists
eligible `{id, gain}` pairs in input order, including the winner. The
reported gain (log gain or target risk decrease) is within the winner's
gain times 1e-12 of the best. This is a relative display convention, not a
statistical test, and it never changes the chosen row. Even a permutation
of hypothesis columns can move the winner within a near tie. Inspect the
group before assigning meaning to that choice. Later groups assume the
actual selected prefix, not every possible alternative prefix.

Limits: 1..64 questions, 2..64 equally weighted hypotheses, finite
probabilities in [0,1], a budget from 1 through the row count, and
`ridge` from 1e-6 to 100 (default .05). Use lists or tuples. A constant
row is inert; the plan can be shorter than the budget. Repeated rows
are separate, selectable measurements. Only include repetitions when
fresh observations have value. A nonconstant row may have zero reported
gain if its squared contrast underflows.

Rust: `st_core::inference::choice_orbit::ChoiceProbeRequest::evaluate`.
WASM: `choiceProbePlanObject({likelihoods, budget})` or
`choiceProbePlanJson(text)`. Both accept optional `geometry` and `ridge`.

## Plan for a particular decision

Suppose the four shipping records are equally plausible. Knowing the dock
or the shift separates the records, but neither check **by itself** tells
us which packages need cold storage. A third check reads a special seal.

```python
import spiraltorch as st

dock, shift, seal = [0,0,1,1], [0,1,0,1], [1,0,0,1]
cold = [0,1,1,0]  # hypothetical need, by record, not observed labels
checks = [dock, shift, seal]
assert st.choice_probe_plan(checks, 1)["selected"] == [0]  # tie
p = st.choice_target_plan(checks, [cold], budget=1)
assert p["selected"] == [2]  # read the seal
assert p["risk_after"] < p["risk_before"]

# For this exhaustive noiseless example only, check what the answer resolves.
probe = checks[p["selected"][0]]
for answer in (0, 1):
    remaining = {c for c, seen in zip(cold, probe) if seen == answer}
    print(answer, remaining)  # 0 -> {1}, 1 -> {0}

# Counterexample: jointly dock and shift identify the record, but neither
# has a linear correlation with cold. An empty plan is NOT a proof.
assert st.choice_target_plan(checks[:2], [cold], 2)["selected"] == []
```

Use the **same column order** in both matrices. Supply 1..64 targets,
one row per downstream event, with probabilities in [0,1]. For example,
use new, hypothetical inventories and the same proposed orderings to plan
for specific cells of a weave. Do not select probes using test labels.

The target planner defaults to `geometry="probability"`; `"root"` transforms
only the questions. Let T be the m centered **probability** rows for the
requested events. Under the same M as above, `risk_before` and `risk_after`
are the mean t' M^(-1) t over these rows. Each `risk_gains` entry is the
predicted decrease ||T M^(-1) x||^2 / (m (1 + x' M^(-1) x)). Duplicate
targets give extra weight. This is a linear design criterion, not a
probability, a posterior variance estimate from actual answers, or a
guarantee that a trained model will improve.

Returns at most `budget` row IDs. Only constant probe rows are listed in
`inert`. To avoid spending a check on numerical noise after a factor
update, stop if the best gain is at most current risk times
`max(hypotheses, target_count) * f64::EPSILON`. This is a relative
resolution convention, not a rigorous bound on roundoff. The two
matrix sizes together must fit the binding's bounded request.

Rust: `st_core::inference::choice_orbit::ChoiceTargetRequest::evaluate`.
WASM: `choiceTargetPlanObject({likelihoods, targets, budget})` or
`choiceTargetPlanJson(text)`. Both accept optional `geometry` and `ridge`.

## Decide or hold after observing checks

For a **deterministic** catalogue, pass a single outcome vector and the
answers in selected order. A decision of `0` is an action, not a hold.
Only `None` (JSON `null`) is a hold. Never round a noisy sensor or use
this routine as a posterior over an unlisted alternative.

```python
import spiraltorch as st

checks = [[0, 0, 0, 1], [0, 0, 1, 1]]
failure = [0, 0, 1, 1]
plan = st.choice_target_plan(checks, [failure], 1)
assert plan["selected"] == [1]
answer = st.choice_decision(checks, failure, plan["selected"], [0])
assert answer["decision"] == 0 and answer["matching"] == [0, 1]
partial = st.choice_decision(checks, failure, [1, 0], [1, None])
assert partial["decision"] is None and partial["missing"] == [0]
ambiguous = st.choice_decision(checks, failure, [0], [0])
assert ambiguous["counts"] == [2, 1] and ambiguous["decision"] is None
priced = st.choice_decision(checks, failure, [0], [0], mistake_cost=3, hold_cost=1)
assert priced["costs"] == {"zero": 3, "one": 6, "hold": 3}
assert priced["decision"] is None and priced["reason"] == "tie"
```

Use 1..64 check rows, 2..64 hypothesis columns and integer bits. Each
selected row ID is distinct and zero-based. Give an explicit missing
marker for each skipped answer. Empty selections, impossible answers and
missing observations always hold, even if the remaining columns agree.
The report includes matching column IDs, missing check IDs and counts
in outcome order. It cannot tell whether the catalogue is complete.

By default all matching columns must agree. To count columns equally
(duplicates count twice), specify **both** positive 32-bit integer costs.
An action's total is the number of wrong columns times `mistake_cost`;
review costs `hold_cost` per matching column. Only a strictly cheapest
action wins. Review and ties hold. Cost totals are absent (null) without
the cost policy or without a complete, consistent observation.
Planning risk is not any of these costs.

Rust: `st_core::inference::choice_orbit::ChoiceDecisionRequest::evaluate`.
WASM: `choiceDecisionObject({checks, outcome, selected, answers})` or
`choiceDecisionJson(text)`; the same two optional cost fields apply.
