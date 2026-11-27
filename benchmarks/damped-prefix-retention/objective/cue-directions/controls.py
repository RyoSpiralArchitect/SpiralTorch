"""Prepare the training-only, same-origin probe. No decoder or tokenizer required."""
from collections import Counter
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import study
from study import BASE_ID, ORIGIN, RETENTION, canonical, file_hash, pilot, require

MODES = ("full", "within", "counter")
BLOCKS = ("bias", "gate")
KINDS = {"opposing_query": 12, "full_control": 12, "constant_target": 24,
         "same_prompt": 24, "opposing_facts": 12}


def pairs():
    for b in range(6):
        for swap in range(2):
            a, z = (f"train/{b}/{swap}/{lane}/" for lane in (0, 1))
            yield "opposing_query", a+"within", z+"within"
            yield "full_control", a+"full", z+"full"
            yield "constant_target", a+"within", z+"counter"
            yield "constant_target", a+"counter", z+"within"
            for q in (a, z):
                yield "same_prompt", q+"within", q+"counter"
        for lane in (0, 1):
            yield "opposing_facts", f"train/{b}/0/{lane}/within", f"train/{b}/1/{lane}/within"


def prepare(dest):
    source = study.plan()
    journal = HERE.parent / "events.jsonl"
    require(file_hash(journal) == "fc588fbd979fd6eeb1acaf1d2bd3038475709041c53762f9979fa260227d0e6c",
            "wrong preceding run")
    anchors = {}
    for line in journal.read_bytes().splitlines():
        e = json.loads(line)
        if e.get("kind") != "end" or e.get("op") != "update":
            continue
        ray = e["data"]["ray"]
        if ray["geometry"]["origin_id"] == ORIGIN:
            name = e["key"] + "/" + e["owner"].split("/")[1]
            anchor = dict(objective=e["data"]["objective"], norm=ray["gradient_l2"])
            require(anchors.setdefault(name, anchor) == anchor, "inconsistent first-step reference")
    rows = [r for r in source["rows"] if r["split"] == "train"]
    p = dict(schema="spiraltorch.same_origin_cue_directions.v1", previous_plan=study.PIN,
             previous_journal=file_hash(journal), base=BASE_ID, geometry=ORIGIN, site=pilot.SITE,
             retention=RETENTION, model_files=pilot.MODEL_FILES, rows=rows, anchors=anchors,
             comparisons=list(pairs()), modes=MODES, controls=KINDS, max_gradients=72, max_seconds=300,
             same_prompt_ceiling=1e-4, opposing_query_ceiling=0.01, gate_squared_share_floor=0.5)
    require(len(rows) == 24 and len(anchors) >= 2 and Counter(k for k, _, _ in pairs()) == KINDS, "incomplete probe")
    pilot.save(dest, canonical(p) + b"\n")
    print(file_hash(dest))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
