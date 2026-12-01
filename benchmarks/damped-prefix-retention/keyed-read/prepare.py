"""Freeze inputs and decision rules for uniform vs. disk-keyed GPT-2. Never loads weights."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "objective"))
import cases as earlier
from cases import canonical, file_hash, pilot, require

TRAIN = HERE.parent / "objective/cue-directions/train.json"
TRAIN_PIN = "4709772c12ee66d4ada3164021e89552dab854a6f3cff67a76384e345614f415"
PLAN_PIN = "dc5ec0d293e351e88a7ba9b77e994b1948cf045cbf4d6318e55caa95f2014a9c"
BLOCKS = [("label","upper","lower","red","blue"), ("jar","east","west","white","black"),
          ("label","round","square","green","gold"), ("jar","near","far","blue","red")]
TEMPLATES = {
    "label":"The {a} label shows {x}; the {b} label shows {y}. What is the color on the {q} label? It is",
    "jar":"A {x} band circles the {a} jar. A {y} band circles the {b} jar. The band around the {q} jar is",
}


def heldout():
    for i,(name,a,b,one,two) in enumerate(BLOCKS):
        for swap,(x,y) in enumerate([(one,two),(two,one)]):
            for lane,(q,g,f) in enumerate([(a,x,y),(b,y,x)]):
                yield dict(key=f"eval/{i}/{swap}/{lane}",split="eval",block=i,swap=swap,lane=lane,
                           prompt=TEMPLATES[name].format(a=a,b=b,x=x,y=y,q=q),gold=" "+g,foil=" "+f)


def recipe(rows):
    keys=[r["key"] for r in rows if r["split"]=="train"]
    return dict(schema="spiraltorch.keyed_prefix_binding.v1",training_source=TRAIN_PIN,
                model_files=pilot.MODEL_FILES,base_model_identity=earlier.BASE_ID,site=pilot.SITE,
                options=dict(rotation="quarter_turn",strength=0.5,initial_gate=0.,retention=0.75,
                             learnable_retention=False),arms=["uniform","keyed"],objective_mix=1.,
                member_step_l2=1/256,relative_step_tolerance=0.001,
                orders={str(s):sorted(keys,key=lambda k:sha256(f"objective-v1/{s}/{k}".encode()).digest())
                        for s in (13,29,61)},rows=rows,
                budgets=dict(initial_training_gradients=48,updates=144,heldout_scores=128,seconds=600),
                controls=dict(same_initial_menu_reports=True,trainable_values=1536,base_and_retention_frozen=True),
                mechanism="norm of the mean of all 24 unit training gradients at the initial weights; keyed > uniform",
                behavior="at least one more both-correct query pair AND mean two-color NLL lower by >= 0.001 in every order",
                nll_floor=0.001)


def validate(plan):
    require(file_hash(TRAIN)==TRAIN_PIN, "wrong source")
    train=json.loads(TRAIN.read_bytes())["rows"]
    rows=plan["rows"]
    require(rows[:24]==train and len(train)==24 and len(rows)==40 and plan==recipe(rows),"protocol mismatch")
    old={r["prompt"] for r in earlier.texts()+pilot.texts()}
    require(len({r["prompt"] for r in rows})==len({tuple(r["ids"]) for r in rows})==40, "duplicate input")
    for r,expected in zip(rows[24:],heldout(),strict=True):
        require(all(r[k]==v for k,v in expected.items()) and r["prompt"] not in old,"changed or repeated evaluation")
        ids,choices,g=r["ids"],r["choices"],r["gold_index"]
        require(1<=len(ids)<=40 and all(type(v) is int and 0<=v<50257 for v in ids) and
                len(choices)==2 and choices[0]<choices[1] and g in (0,1) and all(ids.count(v)==1 for v in choices)
                and (ids.index(choices[g])>ids.index(choices[1-g]))==bool(r["lane"]), "incorrect candidate binding")
    by_lane=[Counter(r["gold"] for r in rows[24:] if r["lane"]==i) for i in (0,1)]
    require(by_lane[0]==by_lane[1],"unbalanced evaluation")


def prepare(snapshot,dest):
    from tokenizers import Tokenizer
    source=snapshot/"tokenizer.json"
    require(file_hash(source)==pilot.MODEL_FILES["tokenizer.json"] and file_hash(TRAIN)==TRAIN_PIN, "unpinned source")
    tokenizer=Tokenizer.from_file(str(source))
    encode=lambda text:tokenizer.encode(text,add_special_tokens=False).ids
    rows=json.loads(TRAIN.read_bytes())["rows"]
    for r in heldout():
        ids=encode(r["prompt"])
        answers=[encode(r[k]) for k in ("gold","foil")]
        require(all(len(v)==1 and encode(r["prompt"]+r[k])==ids+v for k,v in zip(("gold","foil"),answers)),
                "answer not one continuation token")
        choices=sorted(v[0] for v in answers)
        rows.append(dict(**r,ids=ids,choices=choices,gold_index=choices.index(answers[0][0])))
    p=recipe(rows)
    validate(p)
    pilot.save(dest,canonical(p)+b"\n")
    return file_hash(dest)


if __name__=="__main__":
    if sys.argv[1:] == ["--verify"]:
        path=HERE/"plan.json"
        require(file_hash(path)==PLAN_PIN,"changed registration")
        validate(json.loads(path.read_bytes()))
        print(f"{PLAN_PIN}: 24 training rows, 16 evaluation rows, no model calls")
    else:
        print(prepare(Path(sys.argv[1]),Path(sys.argv[2])))
