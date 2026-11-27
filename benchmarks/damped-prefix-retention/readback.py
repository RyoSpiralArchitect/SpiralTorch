"""Post hoc loss decomposition from the sealed scores. No model is loaded."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot


def decompose(nll, margin):
    # -log P(gold) = -log P({gold, foil}) - log P(gold | {gold, foil}).
    within = max(0., -margin) + math.log1p(math.exp(-abs(margin)))
    mass = nll - within
    pilot.require(math.isfinite(mass) and mass >= -1e-10, "invalid implied probability mass")
    return mass, within


def from_scores(registered, rows):
    source = {r["key"]: r for r in pilot.texts() if r["split"] == "eval"}
    expected = {"bare", "initial", *(f"{s}/{a}" for s in pilot.ORDERS for a in pilot.ARMS)}
    pilot.require(set(registered["endpoints"]) == expected and len(rows) == 128, "wrong scored arms or count")
    owners, measured = {}, {}
    winners = {}
    for owner in registered["endpoints"]:
        data = [r for r in rows if r["owner"] == owner]
        pilot.require([r["key"] for r in data] == list(source), "missing, extra or reordered scored case")
        measured[owner] = data
        for key, val in pilot.metrics(data).items():
            pilot.require(math.isclose(registered["endpoints"][owner][key], val, rel_tol=0, abs_tol=1e-12),
                          "score rows disagree with registered endpoint")
        mass, within = zip(*(decompose(r["nll"], r["margin"]) for r in data))
        choices = {}
        cue_pairs = {}
        for r in data:
            case = source[r["key"]]
            chosen = (case["gold"] if r["margin"] > 0 else case["foil"] if r["margin"] < 0 else None)
            choices[case["key"]] = chosen
            cue_pairs.setdefault((case["block"], case["swap"]), []).append(chosen)
        pilot.require(len(cue_pairs) == 8 and all(len(v) == 2 for v in cue_pairs.values()), "wrong cue pairs")
        winners[owner] = choices
        owners[owner] = dict(color_set_nll=math.fsum(mass) / len(mass),
                             within_pair_nll=math.fsum(within) / len(within),
                             switches_when_query_changes=sum(None not in v and v[0] != v[1] for v in cue_pairs.values()),
                             tied_cue_pairs=sum(None in v for v in cue_pairs.values()), cue_pairs=len(cue_pairs))
    differences = []
    pilot.require([d["order"] for d in registered["learned_minus_fixed"]] == list(pilot.ORDERS), "wrong order contrasts")
    for p in registered["learned_minus_fixed"]:
        fixed, learned = (f"{p['order']}/{a}" for a in pilot.ARMS)
        for lane in ("earlier", "later"):
            selected = [l["nll"] - f["nll"] for f, l in zip(measured[fixed], measured[learned])
                        if source[f["key"]]["lane"] == lane]
            pilot.require(abs(math.fsum(selected) / len(selected) - p[lane + "_delta_nll"]) < 1e-12,
                          "wrong cue distance contrast")
        d_mass = owners[learned]["color_set_nll"] - owners[fixed]["color_set_nll"]
        d_within = owners[learned]["within_pair_nll"] - owners[fixed]["within_pair_nll"]
        pilot.require(abs(d_mass + d_within - p["delta_nll"]) < 1e-12, "decomposition does not close")
        differences.append(dict(order=p["order"], delta_color_set_nll=d_mass, delta_within_pair_nll=d_within,
                                choice_changes_vs_fixed=sum(winners[fixed][k] != winners[learned][k] for k in source)))
    delta = [p["delta_nll"] for p in registered["learned_minus_fixed"]]
    decision = ("lower_in_all_orders" if max(delta) < -pilot.NLL_FLOOR else
                "higher_in_all_orders" if min(delta) > pilot.NLL_FLOOR else "mixed_or_subthreshold")
    pilot.require(abs(math.fsum(delta) / len(delta) - registered["mean_delta_nll"]) < 1e-12 and
                  decision == registered["decision"], "wrong primary result")
    return dict(endpoints=owners, paired=differences)


def analyze(plan, directory, export):
    registered = pilot.audit(plan, pilot.PLAN_SHA256, directory)
    events = [json.loads(line) for line in (directory / "events.jsonl").read_bytes().splitlines()]
    rows = [e for e in events if e["kind"] == "score"]
    result = dict(registered=registered, post_hoc=from_scores(registered, rows))
    if export is not None:
        pilot.save(export, b"".join(pilot.canonical(r) + b"\n" for r in rows))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    issue = sub.add_parser("issue")
    issue.add_argument("plan", type=Path)
    issue.add_argument("directory", type=Path)
    issue.add_argument("--scores", type=Path, help="new output path for the 128 score rows")
    verify = sub.add_parser("verify-scores", help="recalculate score metrics, not model/optimizer lineage")
    verify.add_argument("scores", type=Path)
    verify.add_argument("results", type=Path)
    args = parser.parse_args()
    if args.mode == "issue":
        out = analyze(pilot.load_plan(args.plan, pilot.PLAN_SHA256), args.directory, args.scores)
    else:
        saved = json.loads(args.results.read_bytes())
        rows = [json.loads(line) for line in args.scores.read_bytes().splitlines()]
        rebuilt = from_scores(saved["registered"], rows)
        for key, record in rebuilt["endpoints"].items():
            for metric, value in record.items():
                pilot.require(math.isclose(value, saved["post_hoc"]["endpoints"][key][metric], rel_tol=0, abs_tol=1e-12),
                              "wrong decomposed endpoint")
        for new, old in zip(rebuilt["paired"], saved["post_hoc"]["paired"], strict=True):
            pilot.require(all(math.isclose(v, old[k], rel_tol=0, abs_tol=1e-12) for k, v in new.items()),
                          "wrong decomposed contrast")
        out = dict(verified_scores=len(rows), model_calls=0, scores_sha256=pilot.file_hash(args.scores))
    print(json.dumps(out, indent=2, allow_nan=False))
