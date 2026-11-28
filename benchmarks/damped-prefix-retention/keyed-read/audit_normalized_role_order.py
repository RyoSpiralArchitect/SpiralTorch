"""An unlimited-radius upper bound for one shared post-normalization role per fold.

At an anchor the ideal logit change is s*u with s=+1 or -1, u=W*d.
Relax u to arbitrary per-token scores. A strictly negative preferred margin
can cross zero only if u ranks that pair in the signed order. Ties help no
strict margin; breaking them can only increase the number of admissible lanes.
Maximizing over rankings gives a ceiling, not a cue: no ranking is returned
and no model parameter is fitted or evaluated.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
PLAN_SHA = "46df4591b81f22f0f45af52539dbf52f1ab9f854cd5cea092bf1717c0bd07947"


def max_ordered(edges):
    tokens = sorted({token for pair in edges for token in pair})
    if len(tokens) > 11 or any(a == b or n <= 0 for (a, b), n in edges.items()):
        raise ValueError("expected strict pairs from the small public vocabulary")
    # Choose the highest token in a subset; every edge from it to the rest wins.
    n = len(tokens)
    counts = [[edges.get((a, b), 0) for b in tokens] for a in tokens]
    best = [0] * (1 << n)
    for mask in range(1, len(best)):
        members = [i for i in range(n) if mask & (1 << i)]
        best[mask] = max(best[mask ^ (1 << i)] + sum(counts[i][j] for j in members)
                         for i in members)
    return best[-1]


def anchor_order(marker, anchors, tokens):
    if marker == anchors[0]:
        return tuple(tokens)
    if marker == anchors[1]:
        return tuple(reversed(tokens))
    return None  # Give unclassified markers a free success, not a guessed sign.


def fold_bound(samples, anchors):
    edges, first, unknown = Counter(), {}, 0
    for marker, tokens, frame_id in samples:
        order = anchor_order(marker, anchors, tokens)
        if order is None:
            unknown += 1
        else:
            edges[order] += 1
            first.setdefault(order, frame_id)
    opposing = [(a, b) for a, b in sorted(edges) if a < b and (b, a) in edges]
    direct = sum(min(edges[a, b], edges[b, a]) for a, b in opposing)
    total = sum(edges.values()) + unknown
    upper = max_ordered(edges) + unknown
    witness = None
    if opposing:
        a, b = opposing[0]
        witness = [dict(required_higher=i, required_lower=j, frame_sha256=first[i, j])
                   for i, j in [(a, b), (b, a)]]
    return dict(weak_lanes=total, unclassified_granted_success=unknown,
                required_orders=[[a, b, n] for (a, b), n in sorted(edges.items())],
                direct_conflicts_minimum_misses=direct, opposite_order_witness=witness,
                relaxed_max_possible=upper, minimum_misses=total-upper)


def audit():
    plan_path = ROOT / "role-site-plan.json"
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != PLAN_SHA:
        raise ValueError("unexpected role-site plan")
    api = runpy.run_path(str(ROOT.parents[2] / "examples/probe_role_sites.py"))
    _, fixture, folds = api["sources"]()  # Verifies the train extract, history and weights.
    embeddings = api["tied_embedding"](fixture)
    reports = []
    for src, saved in folds:
        route = src["route"]
        anchors = (route["positive_id"], route["negative_id"])
        if embeddings[anchors[0]] == embeddings[anchors[1]]:
            raise ValueError("coincident anchor rows cannot identify the route sign")
        samples = ((ids[route["position"]], tokens, trial["frame_id"])
                   for ids, tokens, trial, _, _ in api["rows"](src, saved))
        reports.append(fold_bound(samples, anchors))
    return dict(schema="spiraltorch.normalized_role_order_bound.v1", parent_plan_sha256=PLAN_SHA,
                scope="initially weak training lanes; arbitrary token offsets independently per fold",
                folds=reports, pooled={k: sum(r[k] for r in reports) for k in
                    ("weak_lanes", "unclassified_granted_success", "direct_conflicts_minimum_misses",
                     "relaxed_max_possible", "minimum_misses")},
                model_calls=0, role_updates=0, test_prefixes=0)


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))
