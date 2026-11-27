"""One balanced geometry-only update. --reference-only uses no installed ML package."""
import argparse
from itertools import product
import json
import math

TRAIN = [(1., 1., 1.), (1.5, 0.5, 2.)]
TEST = [(0.75, 1.5, 1.25), (2., 0.75, 0.5)]


def aligned(left, right):
    if len(left) != len(right):
        raise ValueError("unaligned rows")
    return zip(left, right)


def cases(levels):
    return [([(s*k, 2*a*v), (-s*k, -a*v), (q*h, 0.)], a*s*q)
            for k,v,h in levels for s,a,q in product((-1,1), repeat=3)]


def feature(doc, keyed):
    # Direct lag enumeration, independent of the compact Rust runtime.
    q = doc[-1]
    weights = []
    for lag, x in zip((2,1,0),doc):
        sim = sum(a*b for a,b in zip(q,x))/(math.hypot(1., *q)*math.hypot(1., *x))
        weights.append(0.5**lag * (1.+0.75*sim if keyed else 1.))
    return math.fsum(w*x[1] for w,x in zip(weights,doc))/math.fsum(weights)


def metrics(values, rows):
    margins = [y*target for y,(_,target) in aligned(values,rows)]
    return dict(strict_correct=sum(m>0 for m in margins), ties=margins.count(0.),
                both_queries=sum(min(margins[i:i+2])>0 for i in range(0,len(margins),2)),
                mse=math.fsum((y-g)**2 for y,(_,g) in aligned(values,rows))/len(rows))


def reference(keyed, train, test):
    # Initially g=b=0. Only the value channel of the last row contributes to MSE.
    gate = math.fsum(2*target*feature(x,keyed) for x,target in train)/len(train)
    bias = math.fsum(2*target for _,target in train)/len(train)
    scores = [gate*feature(x,keyed)+bias for x,_ in test]
    return scores, dict(gate=gate, bias=bias, **metrics(scores,test))


def native(keyed, train, test):
    import spiraltorch as st
    schema = "keyed_damped_prefix_transport" if keyed else "damped_prefix_transport"
    def param(name, shape, vals, learn):
        return dict(name=name,shape=shape,values=vals,requires_grad=learn,role="parameter")
    record = dict(schema="spiraltorch.geometry_adapter_artifact.v1",base_model_identity="sha256:"+"a"*64,
                  policy="full_prefix_f32_no_cache.v1",training=True,placements=[dict(path="site",training=True,
                  recipe=dict(schema=f"spiraltorch.{schema}.v1",features=2,strength=1.,rotation="identity",max_values=96),
                  tensors=[param("gate",[2],[0.,0.],True),param("bias",[2],[0.,0.],True),
                           param("retention_logit",[],[0.],False)])])
    runtime = st.NativeGeometryRuntime(st.GeometryAdapterArtifact.create_json(json.dumps(record)))
    def forward(rows):
        return runtime.forward_sequence("site",[v for doc,_ in rows for x in doc for v in x], (len(rows),3))
    batch = forward(train)
    initial = batch.output[5::6]
    if any(v != 0. for v in initial):
        raise ValueError("the arms must start with identical tied readouts")
    upstream = [0.]*len(batch.output)
    upstream[5::6] = [2*(v-g)/len(train) for v,(_,g) in aligned(initial,train)]
    origin = runtime.artifact().artifact_id
    runtime.step_sgd(batch,upstream,1.)
    artifact = runtime.artifact()
    tensors = {t["name"]:t["values"] for t in json.loads(artifact.to_json())["placements"][0]["tensors"]}
    if tensors["retention_logit"] != [0.] or tensors["gate"][0] != 0. or tensors["bias"][0] != 0.:
        raise ValueError("unexpected parameter movement")
    values = forward(test).output[5::6]
    return values, dict(gate=tensors["gate"][1], bias=tensors["bias"][1], origin=origin,
                        endpoint=artifact.artifact_id, **metrics(values,test))


def compare(reference_only=False):
    train,test=cases(TRAIN),cases(TEST)
    if set(tuple(x) for x,_ in train) & set(tuple(x) for x,_ in test):
        raise ValueError("repeated test sequence")
    result = {}
    for label,keyed in [("uniform",False),("keyed",True)]:
        expected,r=reference(keyed,train,test)
        if not reference_only:
            actual,measured=native(keyed,train,test)
            error=max(abs(a-b) for a,b in aligned(actual,expected))
            if error>1e-6 or abs(measured["gate"]-r["gate"])>1e-6 or measured["bias"]!=r["bias"]:
                raise ValueError(f"{label}: native step differs from explicit lag sum")
            r=dict(**measured,max_abs_oracle=error)
        if (r["strict_correct"],r["both_queries"],r["ties"]) != ((16,8,0) if keyed else (0,0,16)):
            raise ValueError(f"{label}: unexpected strict readouts")
        result[label]=r
    return dict(execution="stdlib_explicit_lags" if reference_only else "rust_via_python",
                train_cases=len(train),evaluation_cases=len(test),updates_per_arm=1,trainable_scalars=4,arms=result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true", help="run the algebraic control instead of the native extension")
    print(json.dumps(compare(parser.parse_args().reference_only),indent=2,allow_nan=False))
