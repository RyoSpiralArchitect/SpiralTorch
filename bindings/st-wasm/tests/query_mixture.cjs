// Run with a Node-target wasm-bindgen package built with the nn feature.
'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
const vm = require('node:vm');
const fixture = require('../../fixtures/projected_query_mixture.json');
if (!process.argv[2]) throw Error('usage: node query_mixture.cjs path/to/package.js');
const {ProjectedQueryMixture: Tape, ProjectedQueryGradients, ProjectedQueryAttention, ProjectedQueryAttentionGradients, ProjectedQueryContext, scoreTokenLogitsJsonF32, NativeCausalLm, QueryGeometryRouter} =
    require(path.resolve(process.argv[2]));
const floats = xs => Float32Array.from(xs);

function queryGeometry() {
    const c = require('../../fixtures/query_geometry.json');
    const f = require('./native_causal_lm_cache_fixture.json');
    const windows = Uint32Array.from(c.windows), labels = Int32Array.from(c.labels);
    const ids = Uint32Array.from([...windows.slice(0,4), ...windows.slice(5,9)]);
    const params = floats(c.parameters);
    const owned = [];
    const keep = h => { owned.push(h); return h; };
    try {
        const model = keep(NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64')));
        const bind = decay => model.queryGeometry(c.layer, params, c.curvature, c.radius, c.raw_gain, decay);
        const gate = keep(bind(c.decay));
        {
            const opt = keep(gate.adamw(0.8, 0.95, 1e-5));
            const loss = o => keep(keep(o.router()).qkvLossGradients(windows, 2, 5, labels));
            const first = loss(opt);
            const one = keep(opt.step(first, 0.125, 0, 0.05, 0.01));
            assert.deepEqual([...opt.steps], [0, 0]);
            assert.deepEqual([...one.steps], [1, 0]);
            assert.deepEqual(keep(one.router()).qkvWeights, gate.qkvWeights);
            const saved = keep(one.checkpoint());
            const restored = keep(model.restoreQueryAdamW(saved.payload, saved.id));
            assert.equal(restored.revision, 1);
            assert.deepEqual(restored.config, opt.config);
            assert.deepEqual(keep(restored.checkpoint()).payload, saved.payload);
            const advance = o => keep(o.step(loss(o), 0, 0.25, 0.1, 0.01));
            const two = advance(restored);
            assert.deepEqual([...two.steps], [1, 1]);
            assert.equal(two.revision, 2);
            assert.deepEqual(keep(two.router()).parameters, keep(one.router()).parameters);
            assert.deepEqual(keep(two.checkpoint()).payload, keep(advance(one).checkpoint()).payload);
            for (const stale of [first, loss(one)]) {
                assert.throws(() => keep(restored.step(stale, 0.1, 0.1, 0, 0)));
            }
            assert.throws(() => keep(model.restoreQueryGeometry(saved.payload, saved.id)));
            assert.throws(() => keep(model.restoreQueryAdamW(saved.payload.slice(1), saved.id)));
            assert.throws(() => keep(model.restoreQueryAdamW([...saved.payload], saved.id)));
            assert.throws(() => keep(gate.adamw(false, 0.9, 1e-5)));
            assert.throws(() => keep(opt.step(first, true, 0.1, 0, 0)));
            assert.throws(() => keep(opt.step(first, 0.1, 1e-100, 0, 0)));
        }
        {
            const v = require('../../fixtures/query_geometry_checkpoint_v1.json');
            const raw = Buffer.from(v.payload_base64, 'base64');
            const fixed = keep(model.restoreQueryGeometry(raw, v.id));
            assert.equal(fixed.scoreBasis, 'signed_poincare');
            assert(fixed.usesInnovationEnergy);
            assert.deepEqual(fixed.parameters, params);
            assert.deepEqual([...fixed.qkvWeights], Array.from({length:27}, (_,i) => (i-13)/16));
            const saved = keep(fixed.checkpoint());
            assert.equal(saved.id, v.id);
            assert.deepEqual(Buffer.from(saved.payload), raw);
        }
        {
            const energy = keep(model.queryEnergy(c.layer, params, c.curvature, c.radius, c.raw_gain, c.decay));
            const update = r => keep(keep(r.qkvLossGradients(windows,2,5,labels)).sgdJoint(0.125,0.25));
            const trained = update(keep(energy.withScoreBasis("signed_cosine")));
            const saved = keep(trained.checkpoint());
            const state = saved.payload, pin = saved.id;
            assert(state instanceof Uint8Array);
            assert.equal(pin, "sha256:" + require("node:crypto").createHash("sha256").update(state).digest("hex"));
            const base = keep(NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, "base64")));
            const padded = new Uint8Array(state.length+4);
            padded.set(state,2);
            const view = padded.subarray(2,-2);
            const restored = keep(base.restoreQueryGeometry(view,pin));
            assert.equal(restored.scoreBasis, "signed_cosine");
            assert(restored.usesInnovationEnergy);
            assert.deepEqual(restored.qkvWeights, trained.qkvWeights);
            assert.deepEqual(keep(restored.checkpoint()).payload, state);
            assert.deepEqual(keep(update(restored).checkpoint()).payload, keep(update(trained).checkpoint()).payload);
            view[0] ^= 1;
            state[0] ^= 1;
            assert.notDeepEqual(saved.payload, state);
            assert.throws(() => keep(base.restoreQueryGeometry(view,pin)));
            assert.throws(() => keep(base.restoreQueryGeometry(saved.payload,"x".repeat(72))));
            assert.throws(() => keep(base.restoreQueryGeometry(saved.payload,false)));
            assert.throws(() => keep(base.restoreQueryGeometry([...saved.payload],pin)));
            assert.throws(() => keep(keep(base.withReadoutAccumulator("f64")).restoreQueryGeometry(saved.payload,pin)));
            if (typeof SharedArrayBuffer !== "undefined") {
                const shared = new Uint8Array(new SharedArrayBuffer(state.length));
                shared.set(saved.payload);
                assert.throws(() => keep(base.restoreQueryGeometry(shared,pin)));
            }
        }
        {
            const initial = gate.qkvWeights;
            const parent = keep(gate.prefill(ids.slice(0,2),4096));
            const old = keep(gate.lossGradients(windows,2,5,labels));
            const step = keep(gate.qkvLossGradients(windows,2,5,labels));
            assert.equal(old.qkvGradients,undefined);
            assert.equal(step.qkvGradients.length,27);
            assert.equal(step.targetTokens,5);
            equal(step.gradients,old.gradients);
            assert.throws(() => keep(old.sgdJoint(0.1,0.1)));
            assert.throws(() => keep(step.merge(old)));
            assert.throws(() => keep(step.sgdJoint(0.1,false)));
            assert.throws(() => keep(gate.qkvLossGradients(windows,2,5,new Int32Array(10).fill(-100))));
            const next = keep(step.sgdJoint(0.5,0.5));
            equal(gate.qkvWeights,initial);
            assert.notDeepEqual(next.qkvWeights,initial);
            equal(next.parameters,keep(old.sgd(0.5)).parameters);
            for (const [branch, root] of [[gate,parent],[next,keep(next.prefill(ids.slice(0,2),4096))]]) {
                const cached = keep(root.withSuffix(ids.slice(2,4))).nextLogits();
                const full = keep(branch.forward(ids.slice(0,4),1,4,true)).logits;
                assert.equal(cached.length,full.length);
                cached.forEach((v,i) => assert(Math.abs(v-full[i])<=1e-5));
            }
        }
        {
            const part = i => keep(gate.lossGradients(windows.slice(i,i+5),1,5,labels.slice(i,i+5)));
            const a = part(0), b = part(5), joint = keep(a.merge(b));
            const dense = keep(gate.lossGradients(windows,2,5,labels));
            assert.deepEqual([a.targetTokens,b.targetTokens,joint.targetTokens],[2,3,5]);
            assert(Math.abs(joint.loss - dense.loss) <= 1e-6);
            for (const key of ['gradients','featureCenters','featureVariances']) {
                const x = joint[key], y = dense[key];
                assert.equal(x.length,y.length);
                x.forEach((v,i) => assert(Math.abs(v-y[i]) <= 1e-6));
            }
            const updated = keep(joint.sgd(c.rate));
            const stale = keep(updated.lossGradients(windows,2,5,labels));
            assert.throws(() => keep(a.merge(stale)));
            assert.throws(() => keep(a.merge(b.gradients)));
        }
        const features = gate.prefixFeatures(ids,2,4);
        assert(features instanceof Float32Array);
        assert.equal(features.length,6);
        for (let i=0;i<2;i++) {
            const mask = new Int32Array(10).fill(-100);
            mask[i*5+4] = 1;
            const loss = keep(gate.lossGradients(windows,2,5,mask));
            assert.deepEqual(features.slice(i*3,i*3+3),loss.featureCenters);
        }
        assert.deepEqual(gate.prefixPivot(ids,2,4),
            Float64Array.from(features.slice(0,3),(v,i)=>(v+features[i+3])/2));
        assert.throws(() => gate.prefixFeatures(ids,1,4));
        assert.throws(() => gate.prefixFeatures(ids,false,4));
        assert.throws(() => gate.prefixFeatures(features,2,3));
        assert.throws(() => gate.prefixFeatures(Uint32Array.of(11),1,1));
        const recent = keep(bind(0));
        const read = keep(gate.forward(ids,2,4,false));
        const z = read.logits, w = read.weights;
        const signed = keep(gate.withSignedSourceAxis(0));
        assert.equal(gate.sourceAxis, undefined);
        assert.equal(signed.sourceAxis, 0);
        for (const axis of [false,-1,0.5,1,2**32,NaN]) {
            assert.throws(() => keep(gate.withSignedSourceAxis(axis)));
        }
        const signedRead = keep(signed.forward(ids,2,4,false));
        equal(signedRead.weights,w);
        assert.notDeepEqual(signedRead.logits,z);
        const signedLoss = keep(signed.lossGradients(windows,2,5,labels));
        assert(signedLoss.gradients.some((x,i) => i%2 && x !== 0));
        const trained = keep(signedLoss.sgd(c.rate));
        assert.equal(trained.sourceAxis,0);
        assert.equal(keep(signedLoss.sgdIntercepts(c.rate)).sourceAxis,0);
        assert.notDeepEqual(trained.parameters,signed.parameters);
        const restored = keep(model.queryGeometry(c.layer,trained.parameters,c.curvature,c.radius,c.raw_gain,c.decay));
        const same = keep(restored.withSignedSourceAxis(trained.sourceAxis));
        const expectedLogits = keep(trained.forward(ids.slice(0,4),1,4,true)).logits;
        const parent = keep(same.prefill(ids.slice(0,2),80));
        const appended = keep(parent.withSuffix(ids.slice(2,4)));
        assert.deepEqual([parent.cacheValues,appended.cacheValues],[50,80]);
        equal(appended.nextLogits(),expectedLogits);
        assert.throws(() => keep(same.prefill(ids.slice(0,4),79)));
        // One three-dimensional head: axis zero is no longer the only valid axis.
        const config = JSON.stringify({...JSON.parse(f.cases[0].config), n_head:1});
        const wide = keep(NativeCausalLm.fromGpt2(config,Buffer.from(f.weights,'base64')));
        const energy = p => keep(wide.queryEnergy(c.layer,p,c.curvature,c.radius,c.raw_gain,c.decay));
        assert.throws(() => energy(params.slice(0,4)));
        assert.throws(() => energy([0,1]));
        const compact = energy(params.slice(0,2));
        const scores = compact.prefixEnergy(ids,2,4);
        assert.deepEqual(compact.prefixFeatures(ids,2,4),scores);
        assert.equal(scores.length,2);
        const pivot = compact.prefixPivot(ids,2,4);
        assert(pivot instanceof Float64Array);
        assert.deepEqual(pivot,Float64Array.of((scores[0]+scores[1])/2));
        assert.throws(() => compact.prefixPivot(ids,1,4));
        assert.throws(() => compact.prefixPivot(ids,true,4));
        for (let i = 0; i < 2; i++) {
            const step = keep(compact.lossGradients(windows.slice(i*5,i*5+5),1,5,
                Int32Array.of(-100,-100,-100,-100,1)));
            assert(Math.abs(scores[i]-step.featureCenters[0]) < 1e-6);
        }
        assert.deepEqual(compact.prefixEnergy(ids.slice(0,2),2,1),floats([0,0]));
        const order = QueryGeometryRouter.energyBatchOrder;
        const bins = QueryGeometryRouter.energyStrata;
        assert.deepEqual(bins(floats([0,1,4,5,3,2,0]),3),Uint32Array.of(0,0,2,2,1,1));
        assert.deepEqual(bins(floats([1,0,1,0,0,-0]),3),Uint32Array.of(2,0,2,0,1,1));
        assert.deepEqual(bins(new Float32Array(6),2),new Uint32Array());
        assert.throws(() => bins(scores,true));
        assert.deepEqual(order(floats([0,1,4,5,3,2,0]),3),Uint32Array.of(0,2,4,1,3,5,6));
        assert.deepEqual(order(new Float32Array(6),2),Uint32Array.of(0,1,2,3,4,5));
        for (const bad of [false,0,-1,1.5,Infinity,'2']) assert.throws(() => order(scores,bad));
        for (const bad of [[],ids,floats([]),floats([-1]),floats([0,NaN]),floats([Infinity])]) {
            assert.throws(() => order(bad,2));
            assert.throws(() => bins(bad,2));
        }
        assert.throws(() => compact.prefixEnergy(ids,1,4));
        assert.throws(() => compact.prefixEnergy(floats([1]),1,1));
        assert.equal(compact.scoreBasis, 'metric');
        for (const bad of [false, 1, null, ['energy'], 'axis:3', 'axis:02', 'cosine', 'signed_cosine ']) {
            assert.throws(() => keep(compact.withScoreBasis(bad)));
        }
        assert.throws(() => keep(compact.withScoreBasis('x'.repeat(65536))), /score basis/);
        for (const key of ['signed_cosine','signed_tangent','signed_poincare']) {
            const choice = keep(compact.withScoreBasis(key));
            const step = keep(choice.lossGradients(windows,2,5,labels));
            const fit = keep(step.sgd(c.rate));
            assert.equal(step.featureCenters.length,1);
            const [mu] = step.featureCenters, [gb,gw] = step.gradients, [b,w] = choice.parameters;
            assert(mu > 0);
            const dw = gw - mu*gb;
            const centered = keep(step.sgdCentered(c.rate));
            assert(step.featureVariances instanceof Float64Array);
            const [variance] = step.featureVariances;
            assert(variance > 0);
            const distance = 1/32;
            const locked = keep(step.stepPivotAtDistance(distance,pivot,0));
            assert.equal(locked.scoreBasis,key);
            assert.deepEqual(choice.pivotLogits(pivot),Float64Array.of(b+w*pivot[0]));
            assert(Math.abs(locked.pivotLogits(pivot)[0]-choice.pivotLogits(pivot)[0]) < 1e-7);
            const [lb,lw] = locked.parameters;
            assert(Math.abs(Math.hypot(lb-b,lw-w)-distance)<1e-6);
            for (const bad of [false, -0.01, 1.1, NaN, null])
                assert.throws(() => keep(step.stepPivotAtDistance(0,pivot,bad)));
            for (const bad of [[], scores, new Float64Array(), Float64Array.of(0,1), Float64Array.of(NaN), Float64Array.of(1e60)]) {
                assert.throws(() => choice.pivotLogits(bad));
                assert.throws(() => keep(step.stepPivotAtDistance(0,bad,0)));
            }
            const adapted = keep(step.stepVarianceAtDistance(distance,1/64));
            assert.deepEqual(adapted.parameters,keep(step.stepVarianceAtDistance(distance,1/64,variance)).parameters);
            assert.deepEqual(adapted.parameters,keep(step.stepVarianceAtDistance(distance,1/64,null)).parameters);
            for (const next of [adapted,keep(step.stepAtDistance(distance)),keep(step.stepCenteredAtDistance(distance))]) {
                const [x,y] = next.parameters;
                assert(Math.abs(Math.hypot(x-b,y-w)-distance) < 1e-6);
                assert(gb*(x-b)+gw*(y-w)<0);
                assert.equal(next.scoreBasis,key);
            }
            for (const args of [[true,1],[0,false],[0,1,false],[0,'1'],[-1,1],[1,NaN],[0,0],[0,1,-1e-100],[0,1,Infinity]]) {
                assert.throws(() => keep(step.stepVarianceAtDistance(...args)));
            }
            assert.equal(centered.scoreBasis,key);
            assert(Math.abs(centered.parameters[0] - (b-c.rate*(gb-mu*dw))) < 1e-6);
            assert(Math.abs(centered.parameters[1] - (w-c.rate*dw)) < 1e-6);
            const restore = keep(energy(centered.parameters).withScoreBasis(key));
            const root = keep(restore.prefill(ids.slice(0,2),73));
            const tail = keep(root.withSuffix(ids.slice(2,4)));
            equal(tail.nextLogits(),keep(centered.forward(ids.slice(0,4),1,4,true)).logits);
            for (const rate of [false, '1', -1, NaN, Infinity, 1e-200]) {
                assert.throws(() => keep(step.sgdCentered(rate)));
            }
            equal(keep(step.sgdCentered(0)).parameters,choice.parameters);
            assert.equal(fit.scoreBasis,key);
            assert.notDeepEqual(fit.parameters,choice.parameters);
            const saved = keep(energy(fit.parameters).withScoreBasis(fit.scoreBasis));
            const prefix = keep(saved.prefill(ids.slice(0,2),73));
            const end = keep(prefix.withSuffix(ids.slice(2,4)));
            assert.deepEqual([prefix.cacheValues,end.cacheValues],[43,73]);
            equal(end.nextLogits(),keep(fit.forward(ids.slice(0,4),1,4,true)).logits);
            assert.throws(() => keep(saved.prefill(ids.slice(0,4),72)));
        }
        assert.equal(compact.scoreBasis, 'metric');
        assert.equal(compact.usesInnovationEnergy,true);
        assert.equal(compact.usesSourceEnergy,false);
        const radial = keep(keep(compact.withSignedSourceAxis(2)).withSignedSourceEnergy());
        assert.equal(radial.sourceAxis,undefined);
        assert.equal(radial.usesSourceEnergy,true);
        assert.equal(keep(radial.withSignedSourceAxis(1)).usesSourceEnergy,false);
        const metricRead = keep(compact.forward(ids,2,4,true));
        const radialRead = keep(radial.forward(ids,2,4,true));
        equal(metricRead.weights,radialRead.weights);
        assert.notDeepEqual(metricRead.logits,radialRead.logits);
        const energyStep = keep(radial.lossGradients(windows,2,5,labels));
        assert.equal(energyStep.gradients.length,2);
        assert.notEqual(energyStep.gradients[1],0);
        assert.equal(keep(energyStep.sgdIntercepts(c.rate)).parameters[1],params[1]);
        const learned = keep(energyStep.sgd(c.rate));
        assert(learned.usesSourceEnergy && learned.usesInnovationEnergy);
        const rebuilt = keep(energy(learned.parameters).withSignedSourceEnergy());
        const head = keep(rebuilt.prefill(ids.slice(0,2),65));
        const tail = keep(head.withSuffix(ids.slice(2,4)));
        assert.deepEqual([head.cacheValues,tail.cacheValues],[39,65]);
        equal(tail.nextLogits(),keep(learned.forward(ids.slice(0,4),1,4,true)).logits);
        assert.throws(() => keep(rebuilt.prefill(ids.slice(0,4),64)));
        assert.equal(gate.usesInnovationEnergy,false);
        const bindWide = p => keep(wide.queryGeometry(c.layer,p,c.curvature,c.radius,c.raw_gain,c.decay));
        const wideGate = keep(bindWide(params.slice(0,4)).withSignedSourceAxis(2));
        const wideStep = keep(wideGate.lossGradients(windows,2,5,labels));
        const wideNext = keep(wideStep.sgd(c.rate));
        assert.equal(wideNext.sourceAxis,2);
        const fresh = bindWide(wideNext.parameters);
        const axisTwo = keep(fresh.withSignedSourceAxis(wideNext.sourceAxis));
        const zero = keep(fresh.withSignedSourceAxis(0));
        const wideExpected = keep(wideNext.forward(ids.slice(0,4),1,4,true)).logits;
        assert.notDeepEqual(keep(zero.forward(ids.slice(0,4),1,4,true)).logits,wideExpected);
        const prefix = keep(axisTwo.prefill(ids.slice(0,2),128));
        equal(keep(prefix.withSuffix(ids.slice(2,4))).nextLogits(),wideExpected);
        const short = keep(recent.forward(ids,2,4,true)).weights;
        assert.equal(z.length, 88);
        assert.equal(w.length, 48);
        const last = [6,14,22];
        assert(last.some(i => Math.abs(w[i]-w[i+24]) > 1e-6));
        assert(last.every(i => short[i] === short[i+24]));
        const loss = keep(gate.lossGradients(windows,2,5,labels));
        assert.equal(loss.targetTokens,5);
        assert(loss.gradients.some((x,i) => i%2 && x !== 0));
        let expected = 0;
        [...labels.slice(1,5), ...labels.slice(6)].forEach((target,row) => {
            if (target === -100) return;
            const logits = z.slice(11*row,11*row+11);
            expected += Math.log([...logits].reduce((s,v) => s+Math.exp(v),0))-logits[target];
        });
        assert(Math.abs(loss.loss-expected/5)<5e-7);
        const updated = keep(loss.sgd(c.rate));
        const offsets = keep(loss.sgdIntercepts(c.rate));
        const g = loss.gradients;
        equal(offsets.parameters, params.map((x,i) => i%2 ? x : x - Math.fround(Math.fround(c.rate)*g[i])));
        assert.throws(() => keep(loss.sgdIntercepts(true)));
        assert.notDeepEqual(updated.parameters,params);
        equal(keep(loss.sgd(0)).parameters,params);
        equal(gate.parameters,params);
        const full = keep(updated.forward(ids.slice(0,4),1,4,true));
        const root = keep(updated.prefill(ids.slice(0,2),79));
        const child = keep(root.withSuffix(ids.slice(2,4)));
        const split = keep(keep(root.withSuffix(ids.slice(2,3))).withSuffix(ids.slice(3,4)));
        assert.deepEqual([root.tokenCount,root.cacheValues,child.cacheValues],[2,49,79]);
        for (const branch of [child,split]) {
            equal(branch.nextLogits(),full.logits);
            equal(branch.lastWeights,last.flatMap(i => [...full.weights.slice(i,i+2)]));
        }
        assert.throws(() => child.withSuffix(Uint32Array.of(5)));
        assert.throws(() => updated.prefill(ids.slice(0,2),48));
        assert.throws(() => gate.forward(ids,2.5,4,true));
        assert.throws(() => gate.forward(ids,2,4,1));
        assert.throws(() => bind(true));
        for (const d of [-1e-50, 1e-50, 1-1e-12]) assert.throws(() => keep(bind(d)));
        assert.throws(() => keep(model.queryGeometry(c.layer, params, c.curvature, 0.990000001, c.raw_gain, c.decay)));
        assert.throws(() => loss.sgd(1e-100));
        assert.throws(() => gate.lossGradients(windows,2,5,windows));
        assert.throws(() => gate.lossGradients(windows,2,5,new Int32Array(10).fill(-100)));
    } finally {
        for (const h of owned.reverse()) h.free();
    }
}

queryGeometry();

function cacheCheck(model, layer, context, args, table, next, baseline) {
    const [, x, gain, curvature, p] = args;
    const prompt = context.slice(0,2), ids = context.slice(2);
    let prefix, root, child, one, split, raw, full, plain, tail;
    try {
        prefix = Tape.from_metric_pair([1,3,2,1], x.slice(0,2), gain, curvature, p.slice(0,12), table);
        assert.throws(() => model.routerPrefill(layer, prefix, prompt, 41));
        assert.throws(() => model.routerPrefill(layer, prefix, context, 68));
        root = model.routerPrefill(layer, prefix, prompt, 68);
        assert(root instanceof ProjectedQueryContext);
        assert.deepEqual([root.tokenCount, root.cacheValues], [2,42]);
        assert.throws(() => root.withScoreSuffix(ids, new Float32Array(48), p.slice(12)));
        assert.throws(() => root.withMetricSuffix(ids, x.slice(2), p));
        assert.throws(() => root.withMetricSuffix(ids, [0,0], p.slice(12)));
        assert.throws(() => root.withMetricSuffix(ids, floats([0,1]), p.slice(12)));
        child = root.withMetricSuffix(ids, x.slice(2), p.slice(12));
        one = root.withMetricSuffix(ids.slice(0,1), x.slice(2,3), p.slice(12,18));
        split = one.withMetricSuffix(ids.slice(1), x.slice(3), p.slice(18));
        equal(root.nextLogits(), model.routerLogits(layer, prefix, prompt, true));
        const expected = model.routerLogits(layer, next, context, true);
        const weights = next.weights;
        for (const branch of [child, split]) {
            assert.deepEqual([branch.tokenCount, branch.cacheValues], [4,68]);
            assert.deepEqual([...branch.lastWeights], [6,7,14,15,22,23].map(i => weights[i]));
            equal(branch.nextLogits(), expected);
        }
        assert.throws(() => child.withMetricSuffix(Uint32Array.of(5), floats([0]), p.slice(0,6)));
        // Same asymmetric [H,Q,S,3] channels as test_nn_query_mixture.py.
        const scores = (start, end) => {
            const values = [];
            for (let h = 0; h < 3; h++) {
                for (let t = start; t < end; t++) {
                    for (let j = 0; j < end; j++) {
                        values.push((h+1)*x[j], -((x[t]-x[j])**2), x[t]*x[j]);
                    }
                }
            }
            return floats(values);
        };
        const proj = Float32Array.from({length: 36}, (_, i) => (i*5 % 13)/8);
        raw = new Tape([1,3,2,2,3], scores(0,2), proj.slice(0,18));
        full = new Tape([1,3,4,4,3], scores(0,4), proj);
        plain = model.routerPrefill(layer, raw, prompt, 57);
        tail = plain.withScoreSuffix(ids, scores(2,4), proj.slice(18));
        const reference = model.routerLogits(layer, full, context, true);
        assert(reference.some((x,i) => Math.abs(x-baseline[i]) > 2e-6));
        const w = full.weights;
        equal(tail.lastWeights, [0,1,2].flatMap(h => [...w.slice(12*h+9,12*h+12)]));
        equal(tail.nextLogits(), reference);
    } finally {
        for (const h of [tail, plain, raw, full, split, one, child, root, prefix]) h?.free();
    }
}

function decoderMetricPair() {
    const c = require('../../fixtures/lm_metric_pair.json');
    const f = require('./native_causal_lm_cache_fixture.json');
    const model = NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64'));
    const args = [c.shape, floats(c.coordinates), floats(c.raw_gain), c.curvature, floats(c.projection)];
    const windows = Uint32Array.from(c.windows);
    const context = windows.subarray(0, -1);
    const labels = Int32Array.from(c.labels);
    const original = () => model.nextLogits(JSON.stringify([...context]));
    let router, loss, grad, next, all, after;
    try {
        router = Tape.from_metric_pair(...args);
        assert.deepEqual([...router.shape], [1, 3, 4, 4, 2]);
        const baseline = original();
        const logits = model.routerLogits(c.layer, router, context, false);
        assert.equal(logits.length, 44);
        assert.notDeepEqual(logits.slice(-11), baseline);
        equal(model.routerLogits(c.layer, router, context, true), logits.slice(-11));
        loss = model.routerLossGradients(c.layer, router, windows, labels);
        assert.equal(loss.targetTokens, 2);
        let expected = 0;
        labels.slice(1).forEach((target, i) => {
            if (target === -100) return;
            const z = logits.slice(11*i, 11*i + 11);
            expected += Math.log([...z].reduce((s, v) => s + Math.exp(v), 0)) - z[target];
        });
        assert(Math.abs(loss.loss - expected/2) < 5e-7);
        const before = loss.loss;
        grad = loss.intoGradients();
        loss = undefined;
        const table = grad.sgd_shared_logits(c.rate);
        assert(table.some(x => x !== 0));
        next = Tape.from_metric_pair(...args, table);
        assert.notDeepEqual(model.routerLogits(c.layer, next, context, true), logits.slice(-11));
        after = model.routerLossGradients(c.layer, next, windows, labels);
        assert(after.loss < before);
        cacheCheck(model, c.layer, context, args, table, next, baseline);
        equal(original(), baseline);
        all = model.routerLossGradients(c.layer, router, windows);
        assert.equal(all.targetTokens, 4);
        assert.throws(() => model.routerLossGradients(c.layer, router, windows, windows));
        assert.throws(() => model.routerLossGradients(c.layer, router, windows, labels.subarray(1)));
        assert.throws(() => model.routerLogits(c.layer, router, labels, true));
        assert.throws(() => model.routerLogits(-1, router, context, true));
        assert.throws(() => model.routerLogits(2, router, context, true));
        assert.throws(() => Tape.from_metric_pair(c.shape, floats([0, 0, 0, 1]), ...args.slice(2)));
        assert.throws(() => Tape.from_metric_pair([1, 1, 512, 256], floats([]), floats([]), -1, floats([])), /budget/);
    } finally {
        for (const owned of [after, all, next, grad, loss, router, model]) owned?.free();
    }
}

decoderMetricPair();

function equal(array, expected) {
    assert(array instanceof Float32Array);
    assert.equal(array.length, expected.length);
    // An exact zero derivative can have either sign.
    expected.forEach((value, i) => assert(array[i] === value, 'wrong value at ' + i));
}

function foreignView(values) {
    const view = vm.runInNewContext(
        'Float32Array.of(NaN, ...values, NaN).subarray(1, values.length + 1)', {values},
    );
    assert(!(view instanceof Float32Array));
    // Only internal slots describe the subarray, not these own properties.
    Object.defineProperties(view, {
        length: {value: 0},
        byteOffset: {value: 0},
        buffer: {value: new ArrayBuffer(0)},
    });
    return view;
}

const x = floats(fixture.components);
const projection = floats(fixture.projection);
const tape = new Tape(fixture.shape, x, projection);
try {
    assert.equal(tape.execution_backend, 'rust_f32_cpu');
    assert.deepEqual([...tape.shape], fixture.shape);
    assert.deepEqual([...tape.projection_shape], [1, 3, 4]);
    equal(tape.weights, fixture.weights);
    equal(tape.output, fixture.output);
    assert(tape.shape instanceof Uint32Array);
    const copy = new Tape(tape.shape, foreignView(fixture.components), foreignView(fixture.projection));
    try {
        equal(copy.output, fixture.output);
        equal(copy.weights, fixture.weights);
        const pull = copy.backward(foreignView(fixture.seed));
        try {
            equal(pull.components, fixture.grad_components);
            equal(pull.projection, fixture.grad_projection);
        } finally {
            pull.free();
        }
    } finally {
        copy.free();
    }
    x[0] = projection[0] = 99;
    tape.weights[0] = 99;
    equal(tape.weights, fixture.weights);
    for (const seed of [[], [0], Array(12).fill(Infinity)]) {
        assert.throws(() => tape.backward(floats(seed)));
    }
    for (let i = 0; i < 2; i++) {
        const grad = tape.backward(floats(fixture.seed));
        try {
            assert(grad instanceof ProjectedQueryGradients);
            equal(grad.components, fixture.grad_components);
            equal(grad.projection, fixture.grad_projection);
        } finally {
            grad.free();
        }
    }
    const zero = tape.backward(new Float32Array(12));
    try {
        equal(zero.projection, Array(12).fill(0));
    } finally {
        zero.free();
    }
} finally {
    tape.free();
}
// Every group sees the same scores, but only batch 1, head 0, query 1
// has nonuniform weights and receives a seed. Its projection row differs.
function checkThreeWay(sample) {
    const [batch, heads, queries, keys, channels] = sample.shape;
    const rows = batch * heads * queries;
    const active = sample.logical_row;
    const projected = sample.projection_row;
    const logits = new Float32Array(rows * channels);
    logits.set(sample.logits, projected * channels);
    const seed = new Float32Array(rows * keys);
    seed.set(sample.seed, active * keys);
    const scores = floats(Array(rows).fill(sample.scores_per_row).flat());
    const check = (values, selected, expected, other) => {
        const width = expected.length;
        assert(values instanceof Float32Array);
        assert.equal(values.length, rows * width);
        values.forEach((value, i) => {
            const row = Math.floor(i / width);
            const target = (row === selected ? expected : other)[i % width];
            assert(Math.abs(value - target) <= (target === 0 ? 0 : 2e-6), 'wrong value at ' + i);
        });
    };
    const mix = new Tape(sample.shape, scores, logits);
    try {
        check(mix.weights, active, sample.weights, Array(channels).fill(1 / 3));
        check(mix.output, active, sample.output, [4 / 3, 0]);
        const grad = mix.backward(seed);
        try {
            check(grad.components, active, sample.grad_components, Array(keys * channels).fill(0));
            check(grad.projection, projected, sample.grad_projection, Array(channels).fill(0));
        } finally {
            grad.free();
        }
    } finally {
        mix.free();
    }
}
checkThreeWay(fixture.three_way);

function checkShared(sample) {
    const table = foreignView(sample.shared_logits);
    const mix = new Tape(sample.shape, floats(sample.components), floats(sample.projection), table);
    let grad;
    try {
        table[0] = 0;
        equal(mix.output, sample.output);
        grad = mix.backward(floats(sample.seed));
    } finally {
        mix.free();
    }
    try {
        equal(grad.projection, sample.grad_projection);
        grad.sum_for_shared_logits()[0] = 0;
        equal(grad.sum_for_shared_logits(), sample.grad_shared_logits);
    } finally {
        grad.free();
    }

    const args = [[1, 1, 2, 1, 2], floats([0, 4, 0, 4]), new Float32Array(4)];
    for (const offset of [undefined, null, floats([0, 0])]) {
        const tape = new Tape(...args, offset);
        try {
            for (const sign of [1, -1]) {
                const g = tape.backward(floats([1, sign]));
                try {
                    equal(g.sum_for_shared_logits(), sign === 1 ? [-2, 2] : [0, 0]);
                } finally {
                    g.free();
                }
            }
            const large = tape.backward(floats([3e38, 3e38]));
            try {
                assert.throws(() => large.sum_for_shared_logits());
                assert.throws(() => large.sgd_shared_logits(0));
                assert.equal(large.projection.length, 4);
            } finally {
                large.free();
            }
        } finally {
            tape.free();
        }
    }
    for (const bad of [[1, 2], new Float64Array(2), floats([1]), floats([1, 2, 3, 4]), floats([0, NaN])]) {
        assert.throws(() => new Tape(...args, bad));
    }
    assert.throws(() => new Tape(args[0], args[1], new Float32Array(4).fill(3e38), floats([3e38, 0])));
}
checkShared(fixture.shared);

function checkRectangular(sample) {
    const args = [sample.shape, floats(sample.components)];
    const mix = new Tape(...args, floats(sample.projection), floats(sample.shared_logits));
    let reference, grad, expected;
    try {
        reference = new Tape(...args, floats(sample.preadded));
        equal(mix.weights, reference.weights);
        equal(mix.output, reference.output);
        grad = mix.backward(floats(sample.seed));
        expected = reference.backward(floats(sample.seed));
        const local = expected.projection;
        equal(grad.projection, local);
        equal(grad.sum_for_shared_logits(), local.slice(0, 6).map((x, i) => x + local[i + 6]));
    } finally {
        expected?.free();
        grad?.free();
        reference?.free();
        mix.free();
    }
}
checkRectangular(fixture.rectangular);

function checkCausal(sample) {
    const q = floats(sample.query);
    const k = floats(sample.key);
    const v = floats(sample.value);
    const mix = new Tape(sample.shape, floats(sample.components), floats(sample.projection));
    let read;
    try {
        const first = mix.causal_attention(q, k, v, 1);
        try {
            assert.equal(first.output[0], 0);
        } finally {
            first.free();
        }
        const unlagged = mix.causal_attention(q, k, v, 1, 1);
        try {
            assert(unlagged.output[0] < 1);
        } finally {
            unlagged.free();
        }
        for (const args of [[0], [0.5], [1, 2], [1, 1, true], [1, -1], [2**20], [2**32 + 1]]) {
            assert.throws(() => mix.causal_attention(q, k, v, ...args));
        }
        assert.throws(() => mix.causal_attention(q, k, new Float64Array(3), 1));
        assert.throws(() => mix.causal_attention(q, k, v.subarray(1), 1));
        read = mix.causal_attention(foreignView(q), k, v, 1, 1, 1);
    } finally {
        mix.free();
    }
    let grad;
    try {
        assert(read instanceof ProjectedQueryAttention);
        v[1] = read.output[0] = 999;
        assert.equal(read.output[0], 2);
        assert(Math.abs(read.output[1] - 16 / 3) < 1e-6);
        for (const seed of [floats([1]), floats([1, NaN]), [1, 0]]) {
            assert.throws(() => read.backward_router(seed));
            assert.throws(() => read.backward(seed));
        }
        let joint = read.backward(foreignView(floats([1, 0])));
        let router;
        try {
            assert(joint instanceof ProjectedQueryAttentionGradients);
            equal(joint.query, [0, 0]);
            equal(joint.key, [0, 0, 0]);
            equal(joint.value, [0.5, 0.5, 0]);
            router = joint.intoRouter();
            joint = undefined;
            equal(router.components, sample.grad_components);
            equal(router.projection, sample.grad_projection);
            equal(router.sgd_shared_logits(0.125), sample.next_table);
        } finally {
            joint?.free();
            router?.free();
        }
        const second = read.backward(floats([0, 1]));
        try {
            second.query[1] = second.key[0] = second.value[2] = 999;
            equal(second.query, [0, Math.fround(-40 / 9)]);
            equal(second.key, [Math.fround(-20 / 9), Math.fround(20 / 9), 0]);
            equal(second.value, Array(3).fill(Math.fround(1 / 3)));
        } finally {
            second.free();
        }
        grad = read.backward_router(floats([read.output[0] - 1, 0]));
    } finally {
        read.free();
    }
    let table;
    try {
        equal(grad.components, sample.grad_components);
        equal(grad.projection, sample.grad_projection);
        equal(grad.sum_for_shared_logits(), [-2, 2]);
        for (const rate of [true, '1', -1, NaN, 1e-70, 3e38]) {
            assert.throws(() => grad.sgd_shared_logits(rate));
        }
        grad.sgd_shared_logits(0.125)[0] = 999;
        table = grad.sgd_shared_logits(0.125);
        equal(table, sample.next_table);
    } finally {
        grad.free();
    }
    const cached = new Tape([1, 1, 1, 3, 2], floats(sample.components.slice(0, 6)), floats([0, 0]), table);
    let next, nextGrad;
    try {
        next = cached.causal_attention(floats([1]), k, floats(sample.value), 1, 1, 1);
        assert(Math.abs(next.output[0] - 1) < 0.1);
        nextGrad = next.backward_router(floats([1]));
        equal(nextGrad.sgd_shared_logits(0), table);
    } finally {
        nextGrad?.free();
        next?.free();
        cached.free();
    }
}
checkCausal(fixture.causal_read);

for (const keys of [[40, 0], [1, 0, -3]]) {
    const count = keys.length;
    const scores = floats(Array(count).fill([2, -2]).flat());
    const shifted = new Tape([1, 1, 1, count, 2], scores, floats([0, 0]));
    let peakRead, peakGrad;
    try {
        const values = new Float32Array(count);
        values[0] = 1;
        peakRead = shifted.causal_attention(floats([1]), floats(keys), values, 1, count - 1);
        peakGrad = peakRead.backward_router(floats([1e18]));
        const components = peakGrad.components;
        assert(components[0] > 2);
        if (count === 2) assert.equal(components[0], -components[2]);
        equal(peakGrad.sgd_shared_logits(0.125), [0, 0]);
    } finally {
        peakGrad?.free();
        peakRead?.free();
        shifted.free();
    }
}

const shape = [1, 1, 1, 1, 2];
const pair = floats([1, 3]);
// A tail too small for f64 to retain at the midpoint still breaks the tie.
{
    const mix = new Tape([1, 1, 1, 5, 2], floats([4, 0, 4, 0, 4, 0, 4, 0, 4, 0]), floats([0, 0]));
    try {
        for (const tail of [-(2 ** -100), 0, 2 ** -100]) {
            const grad = mix.backward(floats([2 ** 100, 1, 2 ** -24, tail, -(2 ** 100)]));
            const expected = tail > 0 ? 1 + 2 ** -23 : 1;
            try { equal(grad.projection, [expected, -expected]); }
            finally { grad.free(); }
        }
    } finally { mix.free(); }
}
// Opt in only on hosts that can reserve a large virtual ArrayBuffer.
if (process.env.ST_TEST_WIDE_VIEW === '1') {
    const offset = 2 ** 32;
    const scores = new Float32Array(new ArrayBuffer(offset + 8), offset, 2);
    scores.set([0, 4]);
    const mix = new Tape(shape, scores, floats([0, 0]));
    try {
        equal(mix.output, [2]);
        const grad = mix.backward(scores.subarray(1));
        try { equal(grad.projection, [-4, 4]); }
        finally { grad.free(); }
    } finally { mix.free(); }
}
const foreignShape = vm.runInNewContext('Uint32Array.of(7, ...axes).subarray(1)', {axes: shape});
const other = new Tape(foreignShape, pair, pair);
try {
    assert.deepEqual([...other.shape], shape);
} finally {
    other.free();
}
assert.deepEqual(
    JSON.parse(scoreTokenLogitsJsonF32(foreignView([1, 3]), 1)),
    JSON.parse(scoreTokenLogitsJsonF32(pair, 1)),
);
const tooLong = Object.defineProperty(floats([1, 3, 5]), 'length', {value: 2});
assert.throws(() => new Tape(shape, tooLong, pair), /length/);
const wrongRank = Object.defineProperty(Uint32Array.of(...shape, 1), 'length', {value: 5});
assert.throws(() => new Tape(wrongRank, pair, pair));
const spoof = Object.defineProperty(Uint32Array.of(1, 2), Symbol.toStringTag, {value: 'Float32Array'});
assert.throws(() => new Tape(shape, spoof, pair), /Float32Array/);
assert.throws(() => scoreTokenLogitsJsonF32(spoof, 1), /Float32Array/);
assert.throws(() => new Tape([1, 1, 1, 524289, 2], pair, pair), /budget/);
for (const bad of [shape.slice(1), [true, 1, 1, 1, 2], [1, 1, 0, 1, 2], [1, 1, 1, 1, 1],
    [1, 1, 1.5, 1, 2], [1, 1, 1, 1, 2 ** 32 + 2], floats(shape)]) {
    assert.throws(() => new Tape(bad, pair, pair));
}
for (const bad of [[1, 3], floats([1]), floats([0, 1, 2]), floats([0, NaN])]) {
    assert.throws(() => new Tape(shape, bad, pair));
    assert.throws(() => new Tape(shape, pair, bad));
}
