"""An unlimited-radius upper bound for one shared post-normalization role per fold.

At an anchor the ideal logit change is s*u with s=+1 or -1, u=W*d.
Relax u to arbitrary per-token scores. A strictly negative preferred margin
can cross zero only if u ranks that pair in the signed order. Ties help no
strict margin; breaking them can only increase the number of admissible lanes.
Alternatively grant every marker its own unrestricted vocabulary offsets.
Maximizing over rankings gives a ceiling, not a cue: no ranking is returned
and no model parameter is fitted or evaluated.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
PLAN_SHA = "46df4591b81f22f0f45af52539dbf52f1ab9f854cd5cea092bf1717c0bd07947"
COUNTS = ("weak_lanes", "direct_conflicts_minimum_misses", "relaxed_max_possible", "minimum_misses")


def totals(reports, fields=COUNTS):
    return {key: sum(r[key] for r in reports) for key in fields}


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


def summarize_orders(lanes):
    edges, first, unknown = Counter(), {}, 0
    for order, frame_id in lanes:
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


def fold_bound(samples, anchors):
    return summarize_orders((anchor_order(marker, anchors, tokens), frame)
                            for marker, tokens, frame in samples)


def marker_bound(samples):
    # Grant every observed marker its own arbitrary vocabulary bias. Its sign
    # and even its dependence on the frozen output weights are now unrestricted.
    groups = {}
    for marker, tokens, frame in samples:
        groups.setdefault(marker, []).append((tuple(tokens), frame))
    reports = []
    for marker, lanes in sorted(groups.items()):
        record = summarize_orders(lanes)
        del record["unclassified_granted_success"]  # Every marker participates.
        reports.append(dict(marker_id=marker, **record))
    return dict(groups=reports, **totals(reports))


def verified_inputs():
    plan_path = ROOT / "role-site-plan.json"
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != PLAN_SHA:
        raise ValueError("unexpected role-site plan")
    api = runpy.run_path(str(ROOT.parents[2] / "examples/probe_role_sites.py"))
    _, fixture, folds = api["sources"]()  # Verifies the train extract, history and weights.
    return api, api["tied_embedding"](fixture), folds


def audit(*, per_marker=False):
    api, embeddings, folds = verified_inputs()
    reports = []
    for src, saved in folds:
        route = src["route"]
        anchors = (route["positive_id"], route["negative_id"])
        if embeddings[anchors[0]] == embeddings[anchors[1]]:
            raise ValueError("coincident anchor rows cannot identify the route sign")
        samples = ((ids[route["position"]], tokens, trial["frame_id"])
                   for ids, tokens, trial, _, _ in api["rows"](src, saved))
        reports.append(marker_bound(samples) if per_marker else fold_bound(samples, anchors))
    kind = "normalized_role_marker_order_bound" if per_marker else "normalized_role_order_bound"
    scope = ("independent arbitrary token offsets per observed marker per fold" if per_marker
             else "arbitrary token offsets independently per fold")
    fields = COUNTS if per_marker else (*COUNTS, "unclassified_granted_success")
    return dict(schema=f"spiraltorch.{kind}.v1", parent_plan_sha256=PLAN_SHA,
                scope="initially weak training lanes; " + scope, folds=reports, pooled=totals(reports, fields),
                model_calls=0, role_updates=0, test_prefixes=0)


def interval_sign(scores):
    # A vocabulary gap correction x enters the two desired margins as +x and -x.
    # The strict interval (-left_margin, right_margin) is open iff their sum > 0.
    (a, b), (c, d) = scores
    width = Fraction(a) - Fraction(b) + Fraction(c) - Fraction(d)
    return (width > 0) - (width < 0)


def paired_control():
    api, _, folds = verified_inputs()
    reports = []
    for src, saved in folds:
        widths, higher_id = Counter(), 0
        for _, (i, j), trial, _, _ in api["rows"](src, saved):
            higher_id += int(i > j)
            widths[interval_sign(trial["scores"]["shared"])] += 1
        reports.append(dict(frames=sum(widths.values()), higher_id_preferred_on_weak_lane=higher_id,
                            negative_interval_width=widths[-1], zero_interval_width=widths[0],
                            positive_interval_width=widths[1]))
    return dict(schema="spiraltorch.paired_constant_logit_control.v1", parent_plan_sha256=PLAN_SHA,
                scope="training pairs; arbitrary real additive token offsets common to both instructions within each frame",
                folds=reports, pooled=totals(reports, reports[0].keys()),
                model_calls=0, role_updates=0, test_prefixes=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--per-marker", action="store_true",
                       help="allow a completely independent vocabulary ranking for each input marker")
    group.add_argument("--paired-control", action="store_true",
                       help="check a marker-independent logit correction on both instructions")
    args = parser.parse_args()
    result = paired_control() if args.paired_control else audit(per_marker=args.per_marker)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
