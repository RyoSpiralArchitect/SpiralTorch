"""Freeze fresh counterbalanced prompts using the tokenizer only (no model execution)."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pilot
from pilot import canonical, file_hash, require

ARMS = {"full": 0., "within": 1.}
BASE_ID = "sha256:0c552e7a3d7fae610edd7a22831f91e0fa718b212d38d15a07ff875e3979fb3c"
RETENTION = 0.7500000037188914
OPTIONS = {**pilot.OPTIONS, "learnable_retention": False}
TEMPLATES = {
    "cup": "The {a} cup has a {x} stripe. The {b} cup has a {y} stripe. The stripe on the {q} cup is",
    "door": "The {a} door was marked {x}, while the {b} door was marked {y}. The mark on the {q} door is",
    "chair": "On the {a} chair the cushion is {x}; on the {b} chair the cushion is {y}. The cushion on the {q} chair is",
    "handle": "The tag tied to the {a} handle is {x}. The tag tied to the {b} handle is {y}. The tag on the {q} handle is",
}
BLOCKS = {
    "train": [("cup", "clean", "dirty", "blue", "red"), ("door", "front", "back", "black", "white"),
              ("cup", "small", "large", "gold", "green"), ("door", "outer", "inner", "blue", "red"),
              ("cup", "new", "old", "black", "white"), ("door", "heavy", "light", "gold", "green")],
    "eval": [("chair", "high", "low", "black", "white"), ("handle", "inside", "outside", "blue", "red"),
             ("chair", "left", "right", "gold", "green"), ("handle", "top", "bottom", "black", "white")],
}


def texts():
    rows = []
    for split, blocks in BLOCKS.items():
        for n, (template, a, b, first, second) in enumerate(blocks):
            for swap, (x, y) in enumerate([(first, second), (second, first)]):
                for lane, (q, gold, foil) in enumerate([(a, x, y), (b, y, x)]):
                    rows.append(dict(key=f"{split}/{n}/{swap}/{lane}", split=split, block=n, swap=swap,
                                     lane=lane, prompt=TEMPLATES[template].format(a=a, b=b, x=x, y=y, q=q),
                                     gold=" " + gold, foil=" " + foil))
    return rows


def protocol(rows):
    keys = [r["key"] for r in rows if r["split"] == "train"]
    orders = {str(s): sorted(keys, key=lambda k: sha256(f"objective-v1/{s}/{k}".encode()).digest())
              for s in pilot.ORDERS}
    return dict(schema="spiraltorch.damped_menu_objective.v1", model=pilot.MODEL_FILES, site=pilot.SITE,
                base_id=BASE_ID, geometry=OPTIONS, arms=ARMS, step={"method": "selected_parameter_gradient_ray_f32.v1",
                "target_l2": 1/256, "relative_distance_tolerance": 0.001},
                orders=orders, primary="mean_within_nll", floor_nats=0.001,
                behavioral_gate="at least one more both-correct query pair in each order",
                budgets={"score": 128, "update": 144, "seconds": 600}, rows=rows)


def validate(plan):
    rows = plan["rows"]
    require(plan == protocol(rows) and len(rows) == 40, "changed recipe or matrix")
    require(len({r["prompt"] for r in rows}) == len({tuple(r["ids"]) for r in rows}) == len(rows),
            "duplicate prompt or token sequence")
    require({r["prompt"] for r in rows}.isdisjoint(r["prompt"] for r in pilot.texts()), "reused old prompt")
    for slot in (0, 1, 2):
        require({b[slot] for b in BLOCKS["train"]}.isdisjoint(b[slot] for b in BLOCKS["eval"]), "split leakage")
    for r, e in zip(rows, texts(), strict=True):
        require(all(r[k] == v for k, v in e.items()), "incorrect semantic target")
        ids, choices, gold = r["ids"], r["choices"], r["gold_index"]
        require(1 <= len(ids) <= 40 and all(type(i) is int and 0 <= i < 50257 for i in ids), "prompt bounds")
        require(len(choices) == 2 and choices[0] < choices[1] and gold in (0, 1) and
                all(ids.count(i) == 1 for i in choices), "wrong menu")
        require((ids.index(choices[gold]) > ids.index(choices[1-gold])) == bool(r["lane"]), "incorrect cue lane")
    for split in BLOCKS:
        by_lane = [Counter(r["choices"][r["gold_index"]] for r in rows if r["split"] == split and r["lane"] == l)
                   for l in (0, 1)]
        require(by_lane[0] == by_lane[1], "unbalanced answer identities")


def prepare(snapshot, dest):
    from tokenizers import Tokenizer
    source = snapshot / "tokenizer.json"
    require(file_hash(source) == pilot.MODEL_FILES["tokenizer.json"], "wrong tokenizer")
    tokenizer = Tokenizer.from_file(str(source))
    encode = lambda t: tokenizer.encode(t, add_special_tokens=False).ids
    rows = texts()
    for r in rows:
        ids = encode(r["prompt"])
        answers = [encode(r[k]) for k in ("gold", "foil")]
        for label, tail in zip(("gold", "foil"), answers):
            require(len(tail) == 1 and encode(r["prompt"] + r[label]) == ids + tail, "invalid target boundary")
        choices = sorted((answers[0][0], answers[1][0]))
        r.update(ids=ids, choices=choices, gold_index=choices.index(answers[0][0]))
    plan = protocol(rows)
    validate(plan)
    pilot.save(dest, canonical(plan) + b"\n")
    return file_hash(dest)


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1]), Path(sys.argv[2])))
