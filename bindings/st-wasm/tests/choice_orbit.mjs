// SPDX-License-Identifier: AGPL-3.0-or-later
// node choice_orbit.mjs path/to/spiraltorch_wasm.js (wasm-bindgen --target web or nodejs)
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const specifier = pathToFileURL(process.argv[2]);
const mod = await import(specifier.href);
if (typeof mod.default === 'function') {
    const binary = new URL(specifier.href.replace(/\.js$/, '_bg.wasm'));
    await mod.default({ module_or_path: readFileSync(binary) });
}
const {
    choiceOrbitOrders, dihedralChoiceOrbitOrders, zspaceChoiceOrbitObject: evaluate,
    zspaceChoiceOrbitJson, choiceOrbitPenaltyObject: penalty, choiceOrbitPenaltyJson,
    choiceTransportPenaltyObject: transport, choiceTransportPenaltyJson, AutogradTensor,
    choicePathsObject, choicePathsJson, ChoiceTrace, ChoiceLedger,
    choiceWeavePlanObject, choiceWeavePlanJson, choiceEventBoundsJson, choiceEventBoundsObject,
    choiceLimitedEventBoundsJson, choiceLimitedEventBoundsObject,
    choiceEventQuestionJson, choiceEventQuestionObject,
    choiceProbePlanJson, choiceProbePlanObject, choiceTargetPlanJson, choiceTargetPlanObject,
    choiceDecisionJson, choiceDecisionObject,
} = typeof mod.default === 'object' ? mod.default : mod;

{
    const request = {likelihoods:[[0,0,1,1],[0,0,1,1],[0,1,0,1],[0,0,0,0]],budget:4};
    const p = choiceProbePlanObject(request);
    assert.deepEqual(p, JSON.parse(choiceProbePlanJson(JSON.stringify(request))));
    assert.deepEqual(p.selected,[0,2,1]);
    assert.deepEqual(p.near_best.map(group => group.map(q => q.id)),[[0,1,2],[2],[1]]);
    assert.deepEqual(p.inert,[3]);
    assert.ok(Math.abs(p.log_gains[0] - Math.log(41)) < 1e-10);
    assert.throws(() => choiceProbePlanObject({...request,budget:0}));
    assert.throws(() => choiceProbePlanObject({...request,geometry:{root:null}}));
    assert.throws(() => choiceProbePlanObject({...request,likelihoods:[[0,NaN]]}));
    assert.throws(() => choiceProbePlanObject({...request,answers:[0,1,1]}));
}

{
    const likelihoods = [[1,1,0,0],[1,0,1,0],[0,1,1,0]];
    const catalog = {checks:[[0,0,0,1],[0,0,1,1]],outcome:[0,0,1,1],selected:[0],answers:[0]};
    const verdict = choiceDecisionObject(catalog);
    assert.deepEqual(verdict, JSON.parse(choiceDecisionJson(JSON.stringify(catalog))));
    assert.equal(verdict.decision, null);
    assert.equal(verdict.reason, "ambiguous");
    const priced = {...catalog,mistake_cost:3,hold_cost:1};
    assert.equal(choiceDecisionObject(priced).reason, "tie");
    assert.equal(choiceDecisionObject({...priced,mistake_cost:2}).decision, 0);
    assert.equal(choiceDecisionObject({...catalog,selected:[1,0],answers:[1,null]}).reason,"missing");
    assert.equal(choiceDecisionObject({...catalog,selected:[1,0],answers:[0,1]}).reason,"contradiction");
    assert.throws(()=>choiceDecisionObject({...catalog,answers:[0.5]}));
    assert.throws(()=>choiceDecisionObject({...catalog,answers:[false]}));
    assert.throws(()=>choiceDecisionObject({...catalog,answers:[NaN]}));
    assert.throws(()=>choiceDecisionObject({...catalog,answers:[undefined]}));
    const gap = Object.setPrototypeOf(new Array(1), [0]);
    assert.throws(()=>choiceDecisionObject({...catalog,selected:[1],answers:gap}));
    assert.equal(choiceDecisionObject({...catalog,selected:[1],answers:[0]}).decision,0);
    assert.throws(()=>choiceDecisionObject({...catalog,weights:[1,0,0,1]}));
    const line = Array(64).fill(0);
    const edge = choiceDecisionObject({...priced,checks:Array(64).fill(line),outcome:line,
        mistake_cost:4294967295,selected:Array.from(line, (_, i)=>i),answers:line});
    assert.equal(edge.costs.one, 64*4294967295);
    const spec = {likelihoods, targets:[likelihoods[2]], budget:3, ridge:0.25};
    const p = choiceTargetPlanObject(spec);
    assert.deepEqual(p.near_best, [[{id:2,gain:p.risk_gains[0]}]]);
    assert.deepEqual(p, JSON.parse(choiceTargetPlanJson(JSON.stringify(spec))));
    assert.deepEqual(p.selected, [2]);
    assert.equal(p.geometry, "probability");
    assert.equal(p.risk_before, 4);
    assert.ok(Math.abs(p.risk_after-.8) < 1e-13);
    const root = choiceTargetPlanObject({...spec,geometry:"root"});
    assert.deepEqual(root.selected,[2]);
    assert.ok(Math.abs(root.risk_after-1/2.25) < 1e-13);
    for (const ridge of [0.000001, .05, 100]) {
        for (const geometry of ["probability", "root"]) {
            assert.deepEqual(choiceTargetPlanObject({...spec,geometry,ridge}).selected, [2]);
        }
    }
    assert.throws(()=>choiceTargetPlanObject({...spec,targets:[[1,0]]}));
    assert.throws(()=>choiceTargetPlanObject({...spec,targets:[[0,1,NaN,1]]}));
    assert.throws(()=>choiceTargetPlanObject({...spec,answers:[true]}));
    const full = Array.from({length:64}, (_,i)=>Array.from({length:64},(_,j)=>Number(j===i)));
    assert.equal(choiceTargetPlanObject({likelihoods:full,targets:full,budget:2}).selected.length,2);
}

{
    const state = new AutogradTensor(2,3,Float32Array.of(4,-0,3.875,4,0,3.875),true);
    const routes = new AutogradTensor(1,2,Float32Array.of(1,0),true);
    const spec = {candidates:[[0,1,2],[1,0,2]], geometry:"root"};
    const policy = {write_mask:[false,true]};
    const start = new ChoiceLedger(state, policy);
    policy.write_mask.reverse();
    const temporary = start.advance(routes,{...spec,event_mask:[true,false]});
    const untouched = temporary.state();
    assert.equal(untouched.id(), state.id());
    assert.throws(()=>start.advance(routes,{...spec,candidates:[spec.candidates[0]],event_mask:[false,false]}));
    assert.deepEqual(untouched.values(),state.values());
    assert.deepEqual(temporary.routeHistory(),[false,false]);
    assert.deepEqual(temporary.writeMask(),[false,true]);
    const resumed = temporary.advance(routes,{...spec,event_mask:[true,true]});
    const sealed = resumed.restrict({write_mask:[false,false]});
    assert.deepEqual(resumed.routeHistory(),[false,true]);
    assert.deepEqual(sealed.routeHistory(),[false,true]);
    assert.deepEqual(start.routeHistory(),[false,false]);
    for (const event_mask of [null,[],[true],[0,1],[true,false,true]]) {
        assert.throws(()=>start.advance(routes,{...spec,event_mask}));
    }
    for(const handle of [untouched, temporary, resumed, sealed])handle.free();
    assert.throws(()=> new ChoiceLedger(state, {}));
    assert.throws(()=> new ChoiceLedger(state, {write_mask:[0,1]}));
    assert.throws(()=> start.advance(routes,{...spec,write_mask:[true,true]}));
    const a = start.advance(routes,spec);
    const b = a.advance(routes,{...spec,geometry:"probability"});
    const c = b.advance(routes,spec);
    for (const handle of [start,a,b]) handle.free();
    const out = c.state();
    assert.deepEqual([...out.values()].slice(0,3),[4,-0,3.875]);
    assert.notEqual(out.values()[3],4);
    out.backwardWithGrad(Float32Array.of(2,1,-1,0,0,0));
    assert.deepEqual([...routes.gradientValues()],[0,0]);
    assert.deepEqual([...state.gradientValues()],[2,1,-1,0,0,0]);
    const cut = c.detach();
    assert.deepEqual(c.routeHistory(),[false,true]);
    assert.deepEqual(cut.routeHistory(),[false,false]);
    assert.deepEqual(cut.writeMask(),[false,true]);
    const final = cut.state();
    assert.equal(final.requiresGrad(),false);
    const axes = {row_ids:['sealed','draft'],column_ids:['left','right','other']};
    const saved = c.snapshot(axes);
    assert.equal(saved.logit_bits[1],2147483648);
    const same = ChoiceLedger.fromSnapshot(JSON.parse(JSON.stringify(saved)),axes,{write_mask:[false,true]});
    assert.deepEqual(same.routeHistory(),[false,false]);
    const fresh = same.state();
    assert.equal(fresh.requiresGrad(),false);
    assert.deepEqual(fresh.values(),final.values());
    const frozen = same.restrict({write_mask:[false,false]});
    assert.throws(()=>frozen.restrict({write_mask:[false,true]}));
    assert.throws(()=>ChoiceLedger.fromSnapshot(saved,axes,{write_mask:[true,true]}));
    assert.throws(()=>ChoiceLedger.fromSnapshot({...saved,axes:[axes.row_ids,axes.column_ids]},axes,{write_mask:[false,true]}));
    assert.throws(()=>ChoiceLedger.fromSnapshot(saved,{...axes,row_ids:['draft','sealed']},{write_mask:[false,true]}));
    saved.logit_bits[0]=0x7f800000;
    assert.throws(()=>ChoiceLedger.fromSnapshot(saved,axes,{write_mask:[false,true]}));
    for (const handle of [same,frozen,fresh]) handle.free();
    for (const handle of [final,cut,out,c,state,routes]) handle.free();
}

{
    const root = new ChoiceTrace({starts:[0],width:2,paths:3,watch:1});
    const trace = root.advance({maps:[[1,0],[1,0],[0,1]]});
    const law = new AutogradTensor(2,3,Float32Array.of(.5,.375,.125,1,0,0),true);
    assert.deepEqual(trace.weighted(law,{ids:[0],include_hits:true}), [
        {outcome:{positions:[0],first_hits:[null]}, paths:[2], probabilities:[.125,0]},
        {outcome:{positions:[1],first_hits:[1]}, paths:[0,1], probabilities:[.875,1]},
    ]);
    assert.equal(law.hasGradient(), false);
    for (const handle of [law,trace,root]) handle.free();
}

{
    const spec = {left:[1,2,1],right:[2,2],event:[[false,true],[true,false],[false,false]]};
    const b = choiceEventBoundsObject(spec);
    assert.deepEqual(b, JSON.parse(choiceEventBoundsJson(JSON.stringify(spec))));
    assert.deepEqual([b.minimum.count,b.maximum.count],[0,3]);
    assert.deepEqual(b.minimum.table, [[1,0],[0,2],[1,0]]);
    for (const [w, hit] of [[b.minimum, false], [b.maximum, true]]) {
        assert.deepEqual(w.table.map(row => row.reduce((a,b)=>a+b)), spec.left);
        assert.deepEqual(spec.right.map((_,j)=>w.table.reduce((s,row)=>s+row[j],0)), spec.right);
        let hits = 0;
        spec.event.forEach((row,i)=>row.forEach((flag,j)=>{
            if (flag) hits += w.table[i][j];
            if (flag === hit) assert.ok(w.cover_left.includes(i) || w.cover_right.includes(j));
        }));
        const bound = w.cover_left.reduce((s,i)=>s+spec.left[i],0)
                    + w.cover_right.reduce((s,j)=>s+spec.right[j],0);
        assert.equal(hits,w.count);
        assert.equal(bound, hit ? hits : b.total-hits);
    }
    const empty = choiceEventBoundsObject({left:[1,0],right:[1,0],event:[[true,true],[true,true]]});
    assert.deepEqual(empty.minimum.table, [[1,0],[0,0]]);
    assert.throws(() => choiceEventBoundsObject({...spec, right:[2,1]}));
    assert.throws(() => choiceEventBoundsObject({...spec, event:[[0,1],[1,0],[0,0]]}));
    const many = Array(64).fill(4294967295);
    const large = choiceEventBoundsObject({left:many,right:many,
        event:many.map((_,i)=>many.map((_,j)=>i===j))});
    assert.equal(large.maximum.count,64*4294967295);
    assert.equal(large.minimum.count,0);
    const capped = { ...spec, limits:[{row:1,column:0,upper:0}] };
    const result = choiceLimitedEventBoundsObject(capped);
    assert.deepEqual(result, JSON.parse(choiceLimitedEventBoundsJson(JSON.stringify(capped))));
    assert.equal(result.feasible,true);
    assert.deepEqual([result.minimum.count,result.maximum.count],[0,0]);
    assert.equal(result.maximum.table[1][0],0);
    const blocked = choiceLimitedEventBoundsObject({...capped,limits:[...capped.limits,{row:2,column:0,upper:0}]});
    assert.equal(blocked.feasible,false);
    assert.equal(blocked.minimum,null);
    assert.equal(blocked.obstruction.reason,"cut");
    assert.throws(()=>choiceEventBoundsObject(capped));
    assert.throws(()=>choiceLimitedEventBoundsObject({...spec,limits:[[1,0,0]]}));
    assert.throws(()=>choiceLimitedEventBoundsJson(JSON.stringify(capped).replace('"upper":0','"upper":0,"upper":1')));
    assert.throws(()=>choiceLimitedEventBoundsObject({...spec,limits:[{row:2,column:0,lower:null}]}));
    assert.throws(()=>choiceLimitedEventBoundsObject({...spec,limits:[{row:2,column:0,uppper:0}]}));
    const big = choiceLimitedEventBoundsObject({left:many,right:many,
        event:many.map((_,i)=>many.map((_,j)=>i===j)),limits:[{row:0,column:0,lower:1}]});
    assert.equal(big.maximum.count,64*4294967295);
    assert.equal(big.minimum.count,1);
}

{
    const ids = [0,1,2];
    const req = {
        left:[3,2,2], right:[2,3,2], event:ids.map(i=>ids.map(j=>i!==j)),
        threshold:5, questions:ids.map(i=>({row:i, column:i, at_least:1})),
        limits:[{row:0,column:2,upper:0}, {row:1,column:2,lower:1}],
    };
    const plan = choiceEventQuestionObject(req);
    assert.deepEqual(plan, JSON.parse(choiceEventQuestionJson(JSON.stringify(req))));
    assert.equal(plan.reason, "ask");
    assert.deepEqual(plan.resolving, [1]);
    assert.equal(plan.before.decision, null);
    assert.deepEqual(plan.branches[1], {
        no:{minimum:5, maximum:7, decision:true},
        yes:{minimum:3, maximum:4, decision:false}
    });
    const stuck = choiceEventQuestionObject({...req, limits:[{row:0,column:2,lower:4}]});
    assert.equal(stuck.reason, "infeasible");
    assert.equal(stuck.before, null);
    assert.equal(stuck.selected, null);
    assert.throws(()=>choiceEventQuestionObject({...req, questions:[[0,0,1]]}));
    assert.throws(()=>choiceEventQuestionObject({...req, questions:[{row:0,column:0,at_least:0}]}));
    assert.throws(()=>choiceEventQuestionJson(JSON.stringify(req).replace('"at_least":1','"at_least":1,"at_least":2')));
}

{
    const a = [1,0,2], b = [2,1,0];
    const start = new ChoiceTrace({starts: [0], width: 3, paths: 4, watch: 1});
    const first = start.advance({maps: [a,a,b,b]});
    const end = first.advance({maps: [a,b,a,b]});
    assert.equal(first.frame().step, 1);
    assert.deepEqual(end.frame().positions, [[0],[1],[2],[0]]);
    assert.deepEqual(end.frame().first_hits, [[1],[1],[null],[null]]);
    assert.throws(() => first.gatherOrders(), Error);
    assert.throws(() => end.advance({shared: [0,1,1]}), /map 0/);
    assert.throws(() => end.advance({shared: a, maps: [b,b,b,b]}), Error);
    const weights = new AutogradTensor(1,4,new Float32Array([.4375,.3125,.0625,.1875]),true);
    const base = {ids: [0]}, time = {ids: [0], include_hits: true};
    assert.deepEqual(end.outcomes(time).path_to_outcome, [1,2,3,0]);
    const p = end.readout(weights, base), q = end.readout(weights, time);
    assert.deepEqual([...p.values()], [.625,.3125,.0625]);
    assert.deepEqual([...q.values()], [.1875,.4375,.3125,.0625]);
    p.backwardWithGrad(new Float32Array([1,0,0]));
    assert.deepEqual([...weights.gradientValues()], [.375,-.625,-.625,.375]);
    for (const handle of [q,p,weights,end,first,start]) handle.free();
}

{
    const init = new ChoiceTrace({starts:[0,1,2,3,4], paths:6, width:5});
    const moves = [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
    const a = init.advance({holders:[0,1,2], maps:moves});
    assert.deepEqual(a.gatherOrders()[3], [2,0,1,3,4]);
    const b = a.advance({holders:[2,0,4], shared:[2,0,1]});
    const c = b.advance({holders:[4,1,3], shared:[1,0,2]});
    const table = c.outcomes({ids:[0,1]});
    assert.deepEqual(table.path_to_outcome.map(k => table.outcomes[k].positions),
                     [[2,0],[1,0],[2,1],[0,1],[1,2],[0,2]]);
    const w = new AutogradTensor(2,6,
        new Float32Array([1/3,0,0,1/3,1/3,0,0,1/3,1/3,0,0,1/3]),true);
    const y = c.readout(w, {ids:[0,1]});
    const v = [...y.values()];
    assert.ok(v.slice(0,6).every((x,i) => (x > 0) !== (v[6+i] > 0)));
    for (const handle of [y,w,c,b,a,init]) handle.free();
}

{
    const spec = { left: [1, 1], right: [1, 1] };
    const plan = choiceWeavePlanObject(spec);
    assert.deepEqual(plan, JSON.parse(choiceWeavePlanJson(JSON.stringify(spec))));
    assert.deepEqual(plan.basis, [[.5,0,0,.5],[0,.5,.5,0]]);
    assert.throws(() => choiceWeavePlanObject({ ...spec, left: [1, -1] }));
    assert.throws(() => choiceWeavePlanObject({ ...spec, orders: [[0, 1], [1, 1]] }));
    const z = new AutogradTensor(2, 2, new Float32Array([0,0,-1,1]), true);
    assert.throws(() => z.choiceWeave(spec));
    const p = z.rowEntmax15();
    const joint = p.choiceWeave(spec);
    assert.deepEqual([...joint.values()], [.25,.25,.25,.25,0,.5,.5,0]);
    const edits = [[1,2,0],[2,0,1]];
    const paths = edits.flatMap(a => edits.map(b => [a,b]));
    const ends = choicePathsObject({paths}).frames.at(-1).candidates;
    const lookup = new AutogradTensor(4,3,new Float32Array(
        ends.flatMap(c => [0,1,2].map(i => Number(i === c[0])))),false);
    const y = joint.matmul(lookup);
    assert.deepEqual([...y.values()], [.5,.25,.25,1,0,0]);
    y.backwardWithGrad(new Float32Array([1,0,0,1,0,0]));
    const h = Math.fround(Math.SQRT1_2 / 2);
    assert.deepEqual([...z.gradientValues()], [-h,h,0,0]);
    for (const n of [y,lookup,joint,p,z]) n.free();

    const law = new AutogradTensor(2,2,new Float32Array([1,0,.75,.25]),true);
    assert.throws(() => law.choiceMirrorStep(.5));
    const pair = law.choiceWeave(spec);
    pair.backwardWithGrad(new Float32Array([1,0,0,1,2,2,2,2]));
    const root = law.choiceMirrorStep(.5);
    const flat = law.choiceMirrorStep(.5,"euclidean");
    assert.deepEqual([...flat.values()], [.75,.25,.75,.25]);
    assert.ok(root.values()[1] > 0 && root.values()[1] < .1);
    assert.deepEqual([...root.values().slice(2)], [.75,.25]);
    assert.deepEqual([...law.gradientValues()], [0,-1,0,0]);
    assert.throws(() => law.choiceMirrorStep(true));
    assert.throws(() => pair.choiceMirrorStep(.5));
    for (const n of [root,flat,pair,law]) n.free();

    const tail = 5 * 2 ** -27;
    const w = new AutogradTensor(1,6,new Float32Array([.5,tail,tail,tail,tail,.5-4*tail]),true);
    const concentrated = {left:[1,0],right:[1,0,0],orders:dihedralChoiceOrbitOrders(3)};
    const once = w.choiceWeave(concentrated);
    const twice = once.choiceWeave(concentrated);
    assert.deepEqual([...twice.values()], [1,0,0,0,0,0]);
    twice.backwardWithGrad(new Float32Array(6).fill(3e38));
    assert.deepEqual([...w.gradientValues()], [0,0,0,0,0,0]);
    for (const n of [twice,once,w]) n.free();
}

// Two edits, only the last one's output receives a seed. One of four
// possible address triples collides and must be excluded, not averaged.
{
    const nodes = [];
    function own(node) { nodes.push(node); return node; }
    function tensor(rows, xs, grad = false) {
        return own(new AutogradTensor(rows, xs.length / rows, new Float32Array(xs), grad));
    }
    const logits = tensor(1, [0, -3, -3, 0, -3, -3], true);
    const mix = own(logits.rowEntmax15());
    assert.deepEqual([...mix.values()], [.5, 0, 0, .5, 0, 0]);
    const eye = tensor(4, Array.from({length: 16}, (_, i) => Number(i % 5 === 0)));
    const keys = own(eye.gatherRows([0, 1, 2]));
    const transform = own(keys.choiceRelay(mix));
    const rooms = own(transform.matmul(eye));
    const current = own(own(rooms.transpose()).gatherRows([0, 1, 3]));
    const move = tensor(1, [0, 0, 0, 1, 0, 0]);
    const indirect = own(current.choiceRelay(move));
    const output = own(indirect.matmul(tensor(4, [7, 9, 11, 13])));
    const expected = [11, 29/3, 9, 31/3];
    output.values().forEach((value,i) => assert.ok(Math.abs(value - expected[i]) < 2e-6));
    output.backwardWithGrad(new Float32Array([1, 0, 0, 0]));
    const slope = 2 * Math.sqrt(2);
    const gradient = [slope, 0, 0, -slope, 0, 0];
    logits.gradientValues().forEach((value,i) => assert.ok(Math.abs(value - gradient[i]) < 2e-6));
    const impossible = tensor(3, [1,0,0, 1,0,0, 0,0,1]);
    assert.throws(() => impossible.choiceRelay(move));
    assert.throws(() => keys.choiceRelay(logits));
    const s = 2 ** -60;
    const edge = own(tensor(3, [2,0,0, 2,s,0, 0,0,2]).rowEntmax15());
    assert.equal(edge.values()[4], s * s / 4);
    const act = tensor(1, [0,0,0,1,0,0], true);
    const exact = own(edge.choiceRelay(act));
    assert.deepEqual([...exact.values()], [0,0,1, 1,0,0, 0,1,0]);
    const seed = new Float32Array([0,0,0, 1,0,0, 0,0,0]);
    exact.backwardWithGrad(seed);
    assert.deepEqual([...act.gradientValues()], [-1,-1,0,0,-1,-1]);
    const x = tensor(1, [1e-10,.25,.75], true);
    const tied = own(x.gatherRows([0,0,0]));
    own(tied.choiceRelay(tensor(1, [1,2,0,0,0,3]))).backwardWithGrad(seed);
    assert.ok(tied.gradientValues().some(v => v !== 0));
    assert.deepEqual([...x.gradientValues()], [0,0,0]);
    const near = tensor(3, [s,1,0,0, s*s,1,0,0, 0,0,.5,.5], true);
    const p = own(near.choiceRelay(tensor(1, [0,0,0,0,0,1])));
    p.backwardWithGrad(Float32Array.from({ length: 16 }, (_, i) => Number(i === 8)));
    assert.equal(near.gradientValues()[0], .5);
    const raw = tensor(1, [0,1.2,1.5999999], true);
    const shared = own(raw.gatherRows([0,0,0]));
    const relay = own(own(shared.rowEntmax15()).choiceRelay(tensor(1, [1,2,0,0,0,3])));
    assert.deepEqual([...relay.vectorJacobianProduct(raw, seed)], [0,0,0]);
    const roles = relay.vectorJacobianProduct(shared, seed);
    assert.ok(roles.some(v => v !== 0));
    relay.backwardWithGrad(seed);
    assert.deepEqual([...shared.gradientValues()], [...roles]);
    assert.deepEqual([...raw.gradientValues()], [0,0,0]);
    for (const node of nodes.reverse()) node.free();
}

const orders = choiceOrbitOrders(3);
assert.deepEqual(orders, [[0, 1, 2], [1, 2, 0], [2, 0, 1]]);
const first = [[1, 0, 0], [1, 0, 0], [1, 0, 0]];
const split = evaluate({ rows: first });
assert.equal('execution_client' in split.coherence, false);
assert.equal('coherence_dominant' in split.coherence.partial, false);
assert.equal(split.coherence.diagnostics.dominant_channel, null);
assert.throws(() => evaluate({ rows: first, logits: first }));
assert.deepEqual(evaluate({ rows: first, orders: null }), split);
assert.throws(() => evaluate({ rows: first, orders: undefined }));
assert.throws(() => evaluate({ rows: first, target: 0 }));
assert.deepEqual(split, JSON.parse(zspaceChoiceOrbitJson(JSON.stringify({ rows: first }))));
assert.equal(split.semantic_owner, 'st-core::inference::choice_orbit');
assert.equal(split.balanced, true);
assert.equal(split.selected, null);
assert.equal(split.arithmetic_selected, null);
assert.equal(split.logit_gradient, null);
assert.deepEqual(split.point_mass_votes, [1, 1, 1]);
assert.equal(split.orientation, null);
assert.ok(Math.abs(split.dispersion - 2 / 3) < 1e-14);
const repeated = evaluate({ rows: first, orders: Array(3).fill(orders[0]) });
assert.equal(repeated.balanced, false);
assert.equal(repeated.selected, 0);
assert.equal(repeated.coherence.partial.coherence_dominant, 0);
const aligned = evaluate({ rows: [[0, 1, 0], [1, 0, 0], [0, 0, 1]] });
assert.deepEqual(aligned.probabilities, [0, 1, 0]);
assert.equal(aligned.selected, 1);
assert.equal(aligned.dispersion, 0);

const both = dihedralChoiceOrbitOrders(3);
assert.deepEqual(both, [...orders, [0, 2, 1], [2, 1, 0], [1, 0, 2]]);
const reversal = evaluate({ orders: both, rows: both.map((order, view) =>
    order.map(id => (view < 3 ? [70, 65, 26] : [58, 77, 26])[id])) });
assert.equal(reversal.orientation.forward_selected, 0);
assert.equal(reversal.orientation.reverse_selected, 1);
assert.equal(reversal.orientation.stable_selected, null);
assert.equal(reversal.orientation.within, 0);
assert.ok(Math.abs(reversal.dispersion - reversal.orientation.between) < 1e-14);
assert.equal(reversal.point_mass_votes, null);
assert.throws(() => dihedralChoiceOrbitOrders(2));
assert.throws(() => dihedralChoiceOrbitOrders(33));

const request = { input: 'logits', orders: [[0, 2, 1], [1, 0, 2]], rows: [[2.3, -.8, .2], [.1, 2, -.7]] };
const grad = evaluate(request).logit_gradient;
for (const [view, row] of grad.entries()) {
    assert.ok(Math.abs(row.reduce((x, y) => x + y, 0)) < 1e-14);
    for (const [slot, value] of row.entries()) {
        const sample = delta => {
            const rows = request.rows.map(r => [...r]);
            rows[view][slot] += delta;
            return evaluate({ ...request, rows }).dispersion;
        };
        assert.ok(Math.abs((sample(1e-5) - sample(-1e-5)) / 2e-5 - value) < 1e-9);
    }
}

for (const value of [1, 65, NaN, 2.5, '3', true]) assert.throws(() => choiceOrbitOrders(value));
for (const value of [NaN, Infinity, -1, true, '1']) {
    assert.throws(() => evaluate({ rows: [[1, value], [0, 1]] }));
}
assert.throws(() => evaluate({ rows: first, orders: [[0, 0, 1], ...orders.slice(1)] }));
assert.throws(() => evaluate({ rows: first, selected: 0 }));
assert.throws(() => zspaceChoiceOrbitJson('{"rows":[[1,0],[0,1]],"rows":[[1,0],[0,1]]}'));
// The shared ingress takes one bounded snapshot, including enumerable getters.
let reads = 0;
const snapshot = evaluate({ get rows() { reads += 1; return reads === 1 ? first : []; } });
assert.deepEqual(snapshot, split);
assert.equal(reads, 1);
assert.throws(() => evaluate({ get rows() { throw new Error('unavailable'); } }));
const train = {logits: request.rows, orders: request.orders, target: 2, consistency: .5, alignment: .75};
const supervised = penalty(train);
const pairLoss = { logits: [[1, 0], [0, 1]], target: 0, consistency: 1, alignment: 0 };
assert.deepEqual(penalty({ ...pairLoss, orders: null }), penalty(pairLoss));
assert.throws(() => penalty({ ...pairLoss, orders: undefined }));
assert.throws(() => penalty({ ...pairLoss, rows: pairLoss.logits }));
assert.deepEqual(supervised, JSON.parse(choiceOrbitPenaltyJson(JSON.stringify(train))));
assert.equal(supervised.dispersion, evaluate(request).dispersion);
assert.ok(Math.abs(supervised.target_hellinger - (1 - Math.sqrt(evaluate(request).probabilities[2]))) < 1e-14);
for (const [view, row] of supervised.logit_gradient.entries()) {
    for (const [slot, value] of row.entries()) {
        const sample = delta => {
            const logits = train.logits.map(r => [...r]);
            logits[view][slot] += delta;
            return penalty({ ...train, logits }).penalty;
        };
        assert.ok(Math.abs((sample(1e-5) - sample(-1e-5)) / 2e-5 - value) < 1e-9);
    }
}
// A separately rounded label pullback leaves -1 instead of zero.
for (const [size, points, c, a, scale] of [
    [12, Array.from({length: 11}, (_, i) => i + 1), 36260, 2160, 2 ** 50],
    [10, [...Array(6).fill(0), ...Array.from({length: 12}, (_, i) => i % 6 + 2), ...Array(4).fill(9)], 3125, 47916, 2 ** 46],
]) {
    const ids = Array.from({length: size}, (_, i) => i);
    const logits = [...Array(3).fill(ids.map(i => i < 9 ? 0 : -2000)),
        ...points.map(id => ids.map(i => i === id ? 0 : -2000))];
    const request = { logits, orders: logits.map(() => ids), target: 0,
        consistency: c * scale, alignment: a * scale };
    assert.equal(penalty(request).logit_gradient[0][1], 0);
    // The string API sees decimal integer tokens, not the Numbers that
    // produced them. Use exact tokens for the same cancellation fixture.
    const rounded = JSON.stringify(request);
    const raw = rounded.replace(/"(alignment|consistency)":\d+/g,
        (_, name) => `"${name}":${BigInt(request[name])}`);
    assert.deepEqual(JSON.parse(raw), request);
    const report = JSON.parse(choiceOrbitPenaltyJson(raw));
    assert.equal(report.logit_gradient[0][1], 0);
    assert.deepEqual(report, penalty(request));
    assert.throws(() => choiceOrbitPenaltyJson(rounded), /exactly/);
}
const wrong = { logits: [[3, -1], [-1, 3]], target: 1, consistency: 1, alignment: 0 };
assert.equal(penalty(wrong).penalty, 0);
assert.ok(penalty({ ...wrong, alignment: 1 }).logit_gradient[0][1] < 0);
const saturated = penalty({ ...wrong, logits: [[80, 0], [80, 0]], target: 0, consistency: 0, alignment: 1e18 });
assert.ok(Math.abs(saturated.logit_gradient[0][0] + 0.7510100256998516) < 1e-12);
const tiny = penalty({ ...wrong, logits: [[760, 0], [0, 760]], target: 0, consistency: 0, alignment: 1e30 });
assert.ok(Math.abs(tiny.penalty / (1e30 * Math.exp(-380) * Math.exp(-380)) - 0.5) < 1e-12);
const subnormal = penalty({ ...wrong, logits: [[760, 0], [0, 760]], target: 0, consistency: 0, alignment: 1e18 });
const residual = (0.25e18 * Math.exp(-380)) * Math.exp(-380);
assert.deepEqual(subnormal.logit_gradient[0], [-residual, residual]);
const vanishing = penalty({ ...wrong, logits: [[1500, 0], [1500, 0]], target: 0, consistency: 0, alignment: 1e30 });
assert.ok(Math.abs(vanishing.logit_gradient[1][1] / 3.361735833384173e-297 + 1) < 1e-12);
assert.throws(() => evaluate({...request, target: 1}));
for (const target of [-1, 3, 0.1, true, '1']) assert.throws(() => penalty({...train, target}));
for (const consistency of [-1, NaN, Infinity, false]) assert.throws(() => penalty({...train, consistency}));
const duplicateTarget = JSON.stringify(train).replace('"target":2', '"target":0,"target":2');
assert.deepEqual(JSON.parse(duplicateTarget), train);
assert.throws(() => choiceOrbitPenaltyJson(duplicateTarget));
{
    const a = [1,2,0,3], b = [2,0,1,3], id = [0,1,2,3];
    const input = {paths: [[a,b],[b,a]]};
    const history = choicePathsObject(input);
    assert.deepEqual(history, JSON.parse(choicePathsJson(JSON.stringify(input))));
    assert.deepEqual(history.frames[1].unanimous, [null,null,null,3]);
    assert.deepEqual(history.frames[2].unanimous, id);
    assert.deepEqual(choicePathsObject({paths: [[a,b],[b,a],[b,b]]}).frames[2],
        {candidates:[id,id,a],unanimous:[null,null,null,3]});
    assert.throws(() => choicePathsObject({paths: [[a,b],[a]]}));
    assert.throws(() => choicePathsObject({...input, target:1}));
    const large = {paths: Array.from({length: 32}, () => Array.from({length: 63}, () => [0,1]))};
    assert.equal(choicePathsObject(large).frames.length, 64);
}
for (const geometry of ['root', 'probability']) {
    const plan = { candidates: [[0,1,2,3], [1,2,0,3]], geometry };
    const old = [3,0,1,-1.5];
    const state = new AutogradTensor(1, 4, new Float32Array(old), true);
    const routes = new AutogradTensor(1, 2, new Float32Array([0,0]), true);
    const next = state.choicePatch(routes, plan);
    const values = next.values();
    assert.equal(values[3], old[3]);
    const mass = row => row.slice(0,3).reduce((s,x) => s + Math.exp(x), 0);
    assert.ok(Math.abs(mass(values) / mass(old)-1) < 1e-6);
    const power = geometry === 'root' ? .5 : 1;
    const raw = old.slice(0,3).map((x,i) =>
        (Math.exp(power*x) + Math.exp(power*old[(i+2)%3]))**(1/power));
    assert.ok(Math.abs(Math.exp(values[0]-values[1]) - raw[0]/raw[1]) < 1e-6);
    const loss = next.crossEntropyWithLogits(new Int32Array([1]));
    assert.equal(loss.backward().leaf_gradient_count, 2);
    const [a,b] = routes.gradientValues();
    assert.ok(a > 0 && Math.abs(a+b) < 1e-6);
    for (const bad of [{geometry: 'unknown'}, {target: 1}, {candidates: [[0,0],[1,1]]}]) {
        assert.throws(() => state.choicePatch(routes, {...plan,...bad}));
    }
    for (const node of [loss,next,routes,state]) node.free();
}
for (const geometry of ['root','probability']) {
    const state = new AutogradTensor(2,3,new Float32Array([4,0,0,4,-0,3.875]),true);
    const routes = new AutogradTensor(2,2,new Float32Array([0,1,1,0]),true);
    const plan = {candidates:[[0,1,2],[1,0,2]],geometry,write_mask:[true,false]};
    const y = state.choicePatch(routes,plan);
    plan.write_mask.reverse();
    assert.deepEqual([...y.values().slice(3)], [4,-0,3.875]);
    y.backwardWithGrad(new Float32Array([1,0,-1,2,4,-3]));
    assert.deepEqual([...state.gradientValues().slice(3)], [2,4,-3]);
    assert.deepEqual([...routes.gradientValues().slice(2)], [0,0]);
    assert.notEqual(routes.gradientValues()[0],0);
    for (const mask of [null, [], [true], [0,1], [true,null]]) {
        assert.throws(() => state.choicePatch(routes,{...plan,write_mask:mask}));
    }
    for (const node of [y,routes,state]) node.free();
}
const peakTransport = transport({
    logits: [[0,-40,-40], [0,-80,-80]],
    transitions: [[0,2,1]], move_weight: 0, keep_weight: 1e36,
});
assert.ok(Math.abs(peakTransport.penalty - 0.25e36 * Math.exp(-80)) < 1e-12);
assert.ok(Math.abs(peakTransport.logit_gradient[0][0] + 2*peakTransport.penalty) < 1e-12);
const trajectory = {
    logits: [[3, 1, 0, 2], [0, 3, 1, 2], [0, 2, 3, 1]],
    transitions: [[1, 2, 0, 3], [0, 2, 3, 1]],
    move_weight: 2, keep_weight: .25,
};
const tracked = transport(trajectory);
assert.deepEqual(tracked, JSON.parse(choiceTransportPenaltyJson(JSON.stringify(trajectory))));
const precise = '{"logits":[[9007199254740993,9007199254740992],[0,0]],"transitions":[[0,1]],"move_weight":0,"keep_weight":1}';
assert.throws(() => choiceTransportPenaltyJson(precise), /exactly/);
// JSON.stringify(2**60) ends in 7000, not 6976. The Number itself is exact.
const exactObject = {...JSON.parse(precise), logits: [[2**60, 2**60 - 128], [0,0]]};
assert.deepEqual(transport(exactObject), transport({...exactObject,logits:[[128,0],[0,0]]}));
assert.throws(() => choiceTransportPenaltyJson(JSON.stringify(exactObject)), /exactly/);
const exactObjectRaw = '{"logits":[[1152921504606846976,1152921504606846848],[0,0]],"transitions":[[0,1]],"move_weight":0,"keep_weight":1}';
assert.deepEqual(JSON.parse(choiceTransportPenaltyJson(exactObjectRaw)), transport(exactObject));
const wide = 2n ** 128n;
for (const token of [String(wide),"18446744073709551617.0","18446744073709551617e0"]) {
    const raw = exactObjectRaw.replace("1152921504606846976",token);
    assert.deepEqual(JSON.parse(choiceTransportPenaltyJson(raw)), transport(JSON.parse(raw)));
}
for (const token of ["18446744073709551617", "-9223372036854775809", String(wide + 1n)]) {
    assert.throws(() => choiceTransportPenaltyJson(exactObjectRaw.replace("1152921504606846976",token)),/exactly/);
}
assert.ok(JSON.parse(choiceTransportPenaltyJson(precise.replace("993,", "994,"))).penalty > 0);
assert.deepEqual(tracked.orders, [[0, 1, 2, 3], [2, 0, 1, 3], [2, 3, 0, 1]]);
assert.equal(tracked.penalty, 0);
const stalled = {...trajectory, logits: trajectory.logits.map(() => trajectory.logits[0].slice())};
const shifted = transport(stalled);
assert.ok(shifted.penalty > 0);
assert.deepEqual(shifted.edges.map(e => e.moved_ids), [3, 3]);
{
    const {logits, ...plan} = structuredClone(stalled);
    const z = new AutogradTensor(3, 4, new Float32Array(logits.flat()), true);
    const extra = z.choiceTransportLoss(plan);
    assert.equal(extra.item(), Math.fround(shifted.penalty));
    assert.throws(() => z.choiceTransportLoss(stalled));
    assert.throws(() => z.choiceTransportLoss({...plan, transitions: [[0, 1, 2, 3]]}));
    plan.transitions[0][0] = 3;
    assert.throws(() => z.choiceTransportLoss(plan));
    const ce = z.crossEntropyWithLogits(new Int32Array([-100, 1, 2]));
    const combined = extra.add(ce);
    combined.backward();
    const base = ce.vectorJacobianProduct(z, new Float32Array([1]));
    for (const [j, g] of z.gradientValues().entries()) {
        assert.ok(Math.abs(g - (base[j] + shifted.logit_gradient.flat()[j])) < 1e-6);
    }
    for (const t of [combined, ce, extra, z]) t.free();
}
for (const [j, g] of shifted.logit_gradient[1].entries()) {
    const at = dx => {
        const logits = stalled.logits.map(row => row.slice());
        logits[1][j] += dx;
        return transport({...stalled, logits}).penalty;
    };
    assert.ok(Math.abs((at(1e-5) - at(-1e-5)) / 2e-5 - g) < 1e-10);
}
assert.throws(() => transport({...trajectory, transitions: [[0, 1, 1, 3], [0, 2, 3, 1]]}));
assert.throws(() => transport({...trajectory, transitions: []}));
assert.throws(() => transport({...trajectory, target: 2}));
assert.throws(() => transport({...trajectory, keep_weight: Infinity}));
assert.equal(transport({
    logits: Array.from({length: 64}, () => Array(64).fill(0)),
    transitions: Array.from({length: 63}, () => Array.from({length: 64}, (_, i) => i)),
    move_weight: 1, keep_weight: 1,
}).penalty, 0);
console.log('Choice orbit: rotations, abstention, gradients, guards, transport, paths, patch, relay, weave and mirror updates passed.');
