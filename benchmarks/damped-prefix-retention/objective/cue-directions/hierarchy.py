"""Post hoc cancellation by query, color assignment and fact block. No model imports."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe
from path_readback import params

HISTORY = "200c990afae730aabd20cfbe3c905823a04282b24f729c3987f72f78eecd23f7"
MEMBER_L2 = 1/256  # Matched ray length in the earlier pinned experiment.


def norm(x):
    return math.sqrt(math.fsum(v*v for v in x))


def unit(x):
    n = norm(x)
    probe.require(0 < n < math.inf, "no finite direction")
    return tuple(v/n for v in x)


def average(xs):
    return tuple(math.fsum(col)/len(xs) for col in zip(*xs, strict=True))


def cosine(x, y):
    scale = norm(x)*norm(y)
    if not scale:
        return None
    return max(-1., min(1., math.fsum(i*j for i,j in zip(x,y,strict=True))/scale))


def levels(vectors, split):
    """Inputs are globally normalized member gradients, indexed by (block, swap, lane)."""
    blocks = sorted({b for b,s,l in vectors})
    probe.require(bool(blocks) and set(vectors) == {(b,s,l) for b in blocks for s in (0,1) for l in (0,1)},
                  "incomplete factorial block")
    probe.require(all(len(v) == 2*split and probe.near(norm(v), 1.) for v in vectors.values()), "not unit gradients")
    by_assignment = {(b,s): average([vectors[b,s,l] for l in (0,1)]) for b in blocks for s in (0,1)}
    by_block = {b: average([by_assignment[b,s] for s in (0,1)]) for b in blocks}
    end = average(list(by_block.values()))

    def stats(xs):
        sizes = [norm(x) for x in xs]
        for x,n in zip(xs,sizes,strict=True):
            probe.require(probe.near(n, math.hypot(norm(x[:split]),norm(x[split:]))), "blocks lost a coordinate")
        return dict(groups=len(xs), mean_length=math.fsum(sizes)/len(xs), median_length=median(sizes),
                    bias_mean_length=math.fsum(norm(x[:split]) for x in xs)/len(xs),
                    gate_mean_length=math.fsum(norm(x[split:]) for x in xs)/len(xs))

    stages = [stats(list(by_assignment.values())), stats(list(by_block.values())), stats([end])]
    for k in ("mean_length", "bias_mean_length", "gate_mean_length"):
        probe.require(all(b[k] <= a[k]+1e-12 for a,b in zip(stages,stages[1:])), "averaging increased mean length")
    probe.require(norm(tuple(a-b for a,b in zip(end, average(list(vectors.values())), strict=True))) < 1e-12,
                  "grouping changed the final vector")
    return (dict(zip(("after_query","after_assignment","after_blocks"), stages, strict=True)) |
            dict(assignment_cosines=[cosine(by_assignment[b,0], by_assignment[b,1]) for b in blocks])), end


def read(journal, raw, previous):
    p = probe.plan()
    receipt = probe.audit(p, journal, raw)
    previous_path = HERE.parent / "path.json"
    probe.require(probe.file_hash(previous_path) == HISTORY, "unknown prior trajectory receipt")
    history = json.loads(previous_path.read_bytes())
    probe.require(history["journal"] == p["previous_journal"] and
                  set(history["owners"]) == {f"{seed}/{mode}" for seed in (13,29,61) for mode in ("within","full")},
                  "wrong prior study or endpoint set")
    def pinned_params(owner, digest):
        path = probe.study.checkpoint(previous, owner)
        probe.require("sha256:"+probe.file_hash(path) == digest, "wrong saved checkpoint: "+owner)
        return params(path)
    start, first = pinned_params("initial", probe.ORIGIN)
    buf = raw.read_bytes()
    probe.require(sha256(buf).hexdigest() == receipt["raw_sha256"], "raw gradients changed after audit")
    directions = {}
    for (key, row, _, _), values in zip(probe.calls(p), probe.RAW.iter_unpack(buf), strict=True):
        mode = key.split("/")[-1]
        if mode != "counter":
            directions.setdefault(mode,{})[row["block"], row["swap"], row["lane"]] = unit(values[:-1])
    paths = {}
    for mode, vs in directions.items():
        report, end = levels(vs,768)
        distance = len(vs)*MEMBER_L2
        prediction = tuple(-distance*v for v in end)
        comparisons = {}
        for owner, prior in history["owners"].items():
            if owner.split("/")[1] != mode:
                continue
            probe.require(math.isclose(distance, prior["path_l2"], rel_tol=1e-3), "unexpected prior step budget")
            target, last = pinned_params(owner, prior["checkpoint"])
            probe.require(start == target and first["retention_logit"] == last["retention_logit"], "frozen state changed")
            delta = tuple(y-x for block in probe.BLOCKS for x,y in zip(first[block], last[block], strict=True))
            probe.require(len(delta) == len(prediction) and probe.near(norm(delta), prior["endpoint_l2"]),
                          "prior displacement does not match")
            comparisons[owner] = dict(checkpoint=prior["checkpoint"], actual_l2=norm(delta),
                                      cosine=cosine(prediction, delta), error_over_actual=math.dist(prediction,delta)/norm(delta))
        paths[mode] = dict(**report, fixed_origin_predicted_l2=norm(prediction), prior_endpoints=comparisons)
    return dict(schema="spiraltorch.same_origin_cue_hierarchy.v1", kind="post_hoc", model_calls=0,
                journal=receipt["journal"], raw_sha256=receipt["raw_sha256"], previous_path_sha256=HISTORY,
                modes=paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("journal","raw","previous_checkpoints"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(read(args.journal, args.raw, args.previous_checkpoints), indent=2, allow_nan=False))
