"""Post hoc parameter travel versus displacement, from checked artifacts; zero model calls."""
from array import array
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study


def params(path):
    record = json.loads(path.read_bytes())
    placement, = record["placements"]
    params = {}
    for t in placement["tensors"]:
        values = array("f", t.pop("values"))  # Recover the actual f32 values from shortest JSON decimals.
        study.require(values.itemsize == 4 and all(math.isfinite(v) for v in values), "invalid f32 tensor")
        params[t["name"]] = values
    study.require(set(params) == {"gate", "bias", "retention_logit"}, "unexpected adapter state")
    return record, params


def read(directory):
    log = directory / "events.jsonl"
    checked = study.audit(study.plan(), log, directory)
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    origin, first = params(study.checkpoint(directory, "initial"))
    owners = {}
    for owner, pin in checked["checkpoints"].items():
        target, last = params(study.checkpoint(directory, owner))
        study.require(origin == target and first["retention_logit"] == last["retention_logit"], "changed frozen state")
        lengths = [e["data"]["ray"]["realized_l2"] for e in events if e["kind"] == "end"
                   and e["op"] == "update" and e["owner"] == owner]
        path = math.fsum(lengths)
        channels = {k: math.dist(first[k], last[k]) for k in ("gate", "bias")}
        net = math.hypot(*channels.values())
        study.require(len(lengths) == 24 and 0 <= net <= path+1e-10, "inconsistent travel")
        owners[owner] = dict(checkpoint=pin, path_l2=path, endpoint_l2=net, endpoint_over_path=net/path, **channels)
    return dict(schema="spiraltorch.damped_menu_displacement.v1", journal=checked["journal"],
                model_calls=0, owners=owners)


if __name__ == "__main__":
    print(json.dumps(read(Path(sys.argv[1])), indent=2, allow_nan=False))
