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

// The Python contract independently recomputes these 1-D derivatives
// with a high-precision central difference of endpoint primitives.
function checkMetricDerivatives() {
    const bits = n => new Uint32Array(Float32Array.of(n).buffer)[0];
    for (const {args: [x,y,g,k], expected} of require('../../fixtures/metric_pair_vjp.json')) {
        let mix, local, metric;
        try {
            mix = Tape.from_metric_pair([1,1,2,1], floats([x,y]), floats([g]), k, floats([100,-100,100,-100]));
            equal(mix.weights, [1,0,1,0]);
            local = mix.backward(floats([0,0,1,0]));
            metric = local.metric_gradients();
            local.free();
            local = undefined;
            const got = [...metric.coordinates, ...metric.raw_gain, metric.curvature];
            assert.equal(got.length, 4);
            got.forEach((v, i) => assert(v === expected[i] || Math.abs(bits(v) - bits(expected[i])) <= 2));
        } finally {
            for (const h of [metric, local, mix]) h?.free();
        }
    }
}

checkMetricDerivatives();

function learnMetric(model, c, windows, labels, grad, before) {
    const metric = grad.metric_gradients();
    try {
        assert.equal(metric.coordinates.length, 4);
        assert.equal(metric.raw_gain.length, 3);
        assert(metric.curvature > 0);
        metric.coordinates[0] = metric.raw_gain[0] = 999;
        for (const bad of [true, '0', NaN, -1, 1e-100, 100]) {
            assert.throws(() => metric.sgd(bad, 0, 0));
        }
        for (const rates of [[0,0,0], [1,0,0], [0,1,0], [0,0,1], [1,1,1]]) {
            let p, route, next, prefix, root, tail;
            try {
                p = metric.sgd(...rates);
                p.coordinates[0] = p.raw_gain[0] = 999;
                const x = p.coordinates, gain = p.raw_gain, k = p.curvature;
                assert.equal(x.some((v, i) => v !== c.coordinates[i]), !!rates[0]);
                assert.equal(gain.some((v, i) => v !== c.raw_gain[i]), !!rates[1]);
                assert.equal(k !== c.curvature, !!rates[2]);
                p.free();
                p = undefined;
                const projection = floats(c.projection);
                route = Tape.from_metric_pair(c.shape, x, gain, k, projection);
                next = model.routerLossGradients(c.layer, route, windows, labels);
                if (rates.some(Boolean)) assert(next.loss < before);
                else assert.equal(next.loss, before);
                const logits = model.routerLogits(c.layer, route, windows.slice(0, -1), true);
                prefix = Tape.from_metric_pair([1,3,2,1], x.slice(0,2), gain, k, projection.slice(0,12));
                root = model.routerPrefill(c.layer, prefix, windows.slice(0,2), 68);
                tail = root.withMetricSuffix(windows.slice(2,-1), x.slice(2), projection.slice(12));
                equal(tail.nextLogits(), logits);
            } finally {
                for (const h of [tail, root, prefix, next, route, p]) h?.free();
            }
        }
    } finally {
        metric.free();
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
        learnMetric(model, c, windows, labels, grad, before);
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

function decoderMetricEncoder() {
    const c = require('../../fixtures/lm_metric_encoder.json');
    const f = require('./native_causal_lm_cache_fixture.json');
    const ids = Uint32Array.from(c.transfer);
    const windows = Uint32Array.from(c.windows), labels = Int32Array.from(c.labels);
    const owned = [];
    const keep = h => { owned.push(h); return h; };
    try {
        const model = keep(NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64')));
        const make = (p, g, radius) => keep(model.metricEncoder(c.layer, c.dimension, p, g, c.curvature, radius));
        const enc = make(foreignView(c.parameters), floats(c.raw_gain), c.radius);
        const edge = make(floats(c.parameters), floats(c.raw_gain), 0.99);
        assert.equal(make(edge.parameters, edge.rawGain, edge.radius).radius, 0.99);
        enc.parameters.fill(99);
        enc.rawGain.fill(99);
        equal(enc.parameters, c.parameters);
        equal(enc.rawGain, c.raw_gain);
        const coords = enc.coordinates(ids, 1, 4);
        equal(enc.coordinates(ids.slice(0,2), 1, 2), coords.slice(0,4));
        const route = keep(Tape.from_metric_pair([1,3,4,2], coords, enc.rawGain, enc.curvature, new Float32Array(24)));
        const original = model.routerLogits(enc.layer, route, ids, true);
        equal(enc.logits(ids, 1, 4, true), original);
        assert.equal(enc.logits(ids, 1, 4, false).length, 44);
        const prefix = keep(enc.prefill(ids.slice(0,2), 100));
        const loss = e => keep(e.lossGradients(windows, 1, 5, labels));
        const start = loss(enc);
        assert.equal(start.targetTokens, 2);
        assert.equal(start.gradients.length, 8);
        assert.equal(start.rawGainGradients.length, 3);
        assert.notEqual(start.curvatureGradient, 0);
        const updated = keep(start.sgd(c.rate, 0, 0));
        assert(loss(updated).loss < start.loss);
        equal(updated.rawGain, enc.rawGain);
        assert.equal(updated.curvature, enc.curvature);
        assert.notDeepEqual(updated.coordinates(ids, 1, 4), coords);
        const logits = updated.logits(ids, 1, 4, true);
        assert.notDeepEqual(logits, original);
        const controls = keep(start.sgd(0, c.rate, c.rate));
        equal(controls.parameters, enc.parameters);
        assert.notDeepEqual(controls.rawGain, enc.rawGain);
        assert.notEqual(controls.curvature, enc.curvature);
        for (const [root, expected] of [[prefix, original], [keep(updated.prefill(ids.slice(0,2),100)), logits]]) {
            const branch = keep(root.withSuffix(ids.slice(2)));
            assert.equal(root.tokenCount, 2);
            assert.equal(branch.tokenCount, 4);
            const cached = branch.nextLogits();
            assert.equal(cached.length, expected.length);
            expected.forEach((v, i) => assert(Math.abs(cached[i] - v) < 2e-6));
            assert.throws(() => keep(enc.prefill(ids, branch.cacheValues - 1)));
        }
        assert.throws(() => make(c.parameters, floats(c.raw_gain), c.radius));
        assert.throws(() => make(floats(c.parameters), floats(c.raw_gain), 0.990000001));
        assert.throws(() => keep(enc.lossGradients(windows,1,5,windows)));
        assert.throws(() => keep(start.sgd(1,true,1)));
        assert.throws(() => keep(prefix.withSuffix(Uint32Array.of(11))));
    } finally {
        for (const h of owned.reverse()) h.free();
    }
}

function decoderMetricPolicy() {
    const c = require('../../fixtures/lm_metric_encoder.json');
    const q = require('../../fixtures/query_geometry.json');
    const f = require('./native_causal_lm_cache_fixture.json');
    const ids = Uint32Array.from(c.transfer);
    const windows = Uint32Array.from(q.windows), labels = Int32Array.from(q.labels);
    const owned = [];
    const keep = h => { owned.push(h); return h; };
    try {
        const model = keep(NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64')));
        const enc = keep(model.metricEncoder(c.layer, c.dimension, floats(c.parameters), floats(c.raw_gain), c.curvature, c.radius));
        const loss = e => keep(e.lossGradients(windows, 2, 5, labels));
        const read = e => keep(e.forward(ids, 1, 4, true));
        assert.equal(enc.chartSource, 'combined');
        {
            const hide = Uint32Array.of(10, 9);
            const masked = keep(enc.withMaskedChartTokens(hide));
            hide.fill(0);
            masked.maskedChartTokens.fill(0);
            assert.deepEqual([...masked.maskedChartTokens], [9, 10]);
            assert.deepEqual([...enc.maskedChartTokens], []);
            const direct = enc.coordinates(ids, 1, 4);
            const pos = keep(enc.withChartSource('position')).coordinates(ids, 1, 4);
            equal(masked.coordinates(ids, 1, 4), [...pos.slice(0, 2), ...direct.slice(2, 4),
                ...pos.slice(4, 6), ...direct.slice(6)]);
            equal(keep(masked.withMaskedChartTokens(new Uint32Array())).coordinates(ids, 1, 4), direct);
            const token = keep(masked.withChartSource('token'));
            const x = token.coordinates(ids, 1, 4);
            equal(x.slice(0, 2), x.slice(4, 6));
            const updated = keep(loss(token).sgd(1, 0, 0));
            assert.deepEqual([...updated.maskedChartTokens], [9, 10]);
            const root = keep(updated.prefill(ids.slice(0, 2), 256));
            const child = keep(root.withSuffix(ids.slice(2)));
            const logits = read(updated).logits;
            child.nextLogits().forEach((v, i) => assert(Math.abs(v - logits[i]) < 2e-6));
            assert.throws(() => keep(updated.prefill(ids, child.cacheValues - 1)));
            const foreign = vm.runInNewContext('Uint32Array.of(0)');
            assert.deepEqual([...keep(masked.withMaskedChartTokens(foreign)).maskedChartTokens], [0]);
            for (const bad of [Uint32Array.of(1, 1), Uint32Array.of(11), new Uint32Array(12),
                [1], null, Int32Array.of(1), new Uint32Array(new SharedArrayBuffer(4))]) {
                assert.throws(() => keep(enc.withMaskedChartTokens(bad)));
            }
        }
        for (const key of ['Combined', 'positions', '', 'token\0', null, 0]) {
            assert.throws(() => keep(enc.withChartSource(key)));
        }
        for (const key of ['position', 'token']) {
            const branch = keep(enc.withChartSource(key));
            assert.equal(branch.chartSource, key);
            assert.notDeepEqual(branch.coordinates(ids, 1, 4), enc.coordinates(ids, 1, 4));
            assert.equal(keep(loss(branch).sgd(1,0,0)).chartSource, key);
            const restored = keep(branch.withChartSource('combined'));
            equal(read(restored).logits, read(enc).logits);
            assert.throws(() => branch.coordinates(Uint32Array.of(11), 1, 1));
        }
        assert.equal(enc.chartSource, 'combined');
        assert.equal(enc.policyParameters, undefined);
        assert.equal(loss(enc).policyGradients, undefined);
        assert.throws(() => keep(loss(enc).sgdJoint(0, 0, 0, 1)));
        assert.throws(() => keep(loss(enc).sgdPolicy(0, 0)));
        assert.throws(() => keep(enc.forward(ids, 1, 4, 1)));
        equal(read(enc).weights, new Float32Array(24).fill(0.5));
        for (const energy of [false, true]) {
            const method = energy ? 'queryEnergy' : 'queryGeometry';
            const gate = model[method](q.layer, floats(q.parameters), q.curvature, q.radius, q.raw_gain, q.decay);
            let e, expected;
            try {
                expected = read(gate).weights;
                e = keep(enc.withQueryPolicy(gate));
            } finally {
                gate.free();
            }
            assert.equal(e.policyUsesEnergy, energy);
            assert.equal(e.policyDecay, q.decay);
            e.policyParameters.fill(0);
            equal(e.policyParameters, q.parameters);
            equal(read(e).weights, expected);
            const position = keep(e.withChartSource('position'));
            const token = keep(keep(model.metricEncoder(0, 1, floats([0.125, -2, 3, 1]),
                floats(c.raw_gain), -0.625, 0.9375)).withChartSource('token'));
            assert.throws(() => keep(enc.product(token)));
            assert.throws(() => keep(position.product(e)));
            const pair = keep(position.product(token));
            if (!energy) {
                // Match test_metric_bank_ranked_refinement in the Python binding.
                const combined = keep(e.product(keep(enc.withChartSource('token'))));
                const bank = keep(keep(combined.policyBank(1, 3, true)).step(windows, 2, 5, 0.25, 2));
                const ref = Uint32Array.of(8, 2, 3, 4);
                const guarded = retain => keep(bank.refineChartRanked(windows, 2, 5, ref, 1, 4, 0.125, retain));
                const half = guarded(0.9982);
                const template = keep(combined.policyBank(1, 3, true));
                const learned = keep(half.bank);
                const saved = keep(learned.checkpoint());
                const corrupted = saved.payload;
                corrupted[0] ^= 1;
                assert.throws(() => template.restoreCheckpoint(corrupted, saved.id));
                assert.throws(() => template.restoreCheckpoint(new Uint32Array(2), saved.id));
                assert.throws(() => learned.restoreCheckpoint(saved.payload, saved.id));
                const loaded = keep(template.restoreCheckpoint(saved.payload, saved.id));
                assert.equal(keep(loaded.checkpoint()).id, saved.id);
                assert.deepEqual(keep(loaded.prefill(ref, 512)).nextLogits(),
                    keep(learned.prefill(ref, 512)).nextLogits());
                assert.equal(template.contexts, 0);
                assert.equal(half.appliedRadius, 0.0625);
                assert.equal(half.trials, 2);
                assert.equal(half.rankRejections, 1);
                assert.ok(half.retainedMargin >= 0.9982 && half.proposal < half.before);
                const refused = guarded(1);
                assert.equal(refused.appliedRadius, 0);
                assert.equal(refused.trials, 5);
                assert.equal(refused.rankRejections, 5);
                const weights = b => b.recall(ref).map(keep)[1].parameters;
                assert.deepEqual(weights(keep(refused.bank)), weights(bank));
                assert.equal(half.referenceRank, undefined);
                assert.equal(half.visibleFraction, undefined);
                assert.equal(half.unseenNorm, undefined);
                assert.equal(half.visibilityRejections, 0);

                const steer = strength => keep(bank.refineChartRanked(
                    windows, 2, 5, ref, 1, 4, 0.125, 0, undefined, undefined, undefined, undefined, strength));
                const plain = guarded(0), zero = steer(0), guided = steer(0.5);
                const before = weights(bank), after = keep(guided.bank);
                assert.deepEqual(weights(keep(plain.bank)), weights(keep(zero.bank)));
                for (const result of [plain, zero]) {
                    assert.equal(result.marginGradientNorm, undefined);
                    assert.equal(result.marginCosine, undefined);
                    assert.equal(keep(result.bank).forwardPasses - bank.forwardPasses, 4);
                }
                assert.equal(after.forwardPasses - bank.forwardPasses, 5);
                assert.ok(guided.marginGradientNorm > 0);
                assert.ok(-1 < guided.marginCosine && guided.marginCosine < 0);
                const expected = plain.gradientNorm * Math.sqrt(1 - 0.75 * guided.marginCosine ** 2);
                assert.ok(Math.abs(guided.gradientNorm - expected) < 1e-12);
                assert.notDeepEqual(weights(keep(plain.bank)), weights(after));
                for (const result of [plain, guided]) {
                    const delta = Array.from(weights(keep(result.bank)), (x, i) => x - before[i]);
                    assert.ok(Math.abs(Math.hypot(...delta) - 0.125) < 1e-6);
                    assert.equal(result.appliedRadius, 0.125);
                    assert.ok(result.proposal < result.before);
                }
                assert.ok(guided.retainedMargin > plain.retainedMargin);
                for (const bad of [true, null, NaN, Infinity, -1, 1.01, '1']) {
                    assert.throws(() => steer(bad));
                }
                const byRow = (ids, scope, strength = 0.5, retain = 0, maxSteps) => keep(bank.refineChartRanked(
                    windows, 2, 5, Uint32Array.from(ids), ids.length / 4, 4, 0.125, retain,
                    undefined, undefined, undefined, undefined, strength, scope, maxSteps));
                const other = [1, 2, 3, 4], both = [...ref, ...other];
                const singles = [guided, byRow(other, 'mean')];
                const worst = singles.reduce((a, b) => a.marginCosine < b.marginCosine ? a : b);
                assert.equal(worst.marginConflicts, undefined);
                const batch = byRow(both, 'per_prompt');
                assert.equal(batch.marginConflicts, singles.filter(x => x.marginCosine < 0).length);
                assert.ok(Math.abs(batch.marginCosine - worst.marginCosine) < 1e-6);
                assert.ok(Math.abs(batch.marginGradientNorm - worst.marginGradientNorm) < 1e-9);
                assert.equal(keep(batch.bank).forwardPasses - bank.forwardPasses, 3 + 2 * batch.trials);
                assert.ok(batch.applied);
                const reversed = byRow([...other, ...ref], 'per_prompt');
                assert.deepEqual(weights(keep(batch.bank)), weights(keep(reversed.bank)));
                const duplicated = byRow([...ref, ...ref], 'per_prompt');
                assert.equal(duplicated.marginConflicts, 2);
                assert.deepEqual(weights(keep(duplicated.bank)), weights(after));
                const off = byRow(both, 'per_prompt', 0);
                assert.equal(off.marginConflicts, undefined);
                assert.equal(keep(off.bank).forwardPasses - bank.forwardPasses, 2 + 2 * off.trials);
                assert.equal(off.appliedMarginScope, undefined);
                const average = byRow(both, 'mean'), paired = byRow(both, 'paired');
                assert.ok(average.retainedMargin > batch.retainedMargin);
                assert.equal(paired.appliedMarginScope, 'mean');
                assert.equal(paired.radiiTried, 1);
                assert.equal(paired.trials, 2);
                assert.equal(keep(paired.bank).forwardPasses - bank.forwardPasses, 8);
                assert.deepEqual(weights(keep(paired.bank)), weights(keep(average.bank)));
                for (const key of ['proposal', 'retainedMargin', 'gradientNorm', 'marginCosine',
                    'marginGradientNorm', 'marginConflicts', 'appliedRadius']) {
                    assert.equal(paired[key], average[key]);
                }
                const between = (average.retainedMargin + batch.retainedMargin) / 2;
                const one = byRow(both, 'paired', 0.5, between);
                assert.equal(one.rankRejections, 1);
                assert.deepEqual(weights(keep(one.bank)), weights(keep(average.bank)));
                const smaller = byRow(both, 'paired', 0.5, 0.995);
                assert.equal(smaller.appliedRadius, 0.0625);
                assert.equal(smaller.radiiTried, 2);
                assert.equal(smaller.trials, 4);
                const none = byRow(both, 'paired', 0.5, 1);
                assert.equal(none.appliedMarginScope, undefined);
                assert.equal(none.radiiTried, 5);
                assert.equal(none.trials, 10);
                assert.equal(none.rankRejections, 10);
                assert.equal(keep(none.bank).forwardPasses - bank.forwardPasses, 24);
                assert.deepEqual(weights(keep(none.bank)), before);
                assert.equal(byRow([...ref, ...ref], 'paired').trials, 1);
                const oldSnapshot = keep(bank.prefill(ref, 512));
                const series = byRow(both, 'paired', 0.5, 0.995, 2);
                const refined = keep(series.bank);
                assert.equal(series.appliedSteps, 2);
                assert.equal(series.initialLoss, smaller.before);
                assert.ok(series.finalLoss < smaller.proposal);
                assert.ok(series.committedMargin >= 0.995);
                assert.ok(series.appliedRadius < smaller.appliedRadius);
                assert.equal(refined.forwardPasses - bank.forwardPasses, 7 + 2 * (smaller.trials + series.trials));
                const fresh = keep(refined.prefill(ref, 512));
                assert.notDeepEqual(fresh.nextLogits(), oldSnapshot.nextLogits());
                for (const [state, ctx] of [[bank, oldSnapshot], [refined, fresh]]) {
                    const [a, b] = state.recall(ref).map(keep);
                    const direct = keep(keep(a.product(b)).prefill(ref, 512));
                    const tail = Uint32Array.of(7);
                    assert.deepEqual(ctx.nextLogits(), direct.nextLogits());
                    assert.deepEqual(keep(ctx.withSuffix(tail)).nextLogits(), keep(direct.withSuffix(tail)).nextLogits());
                }
                const rankStop = byRow(both, 'paired', 0.5, paired.committedMargin, 16);
                assert.equal(rankStop.applied, false);
                assert.equal(rankStop.appliedSteps, 1);
                assert.equal(keep(rankStop.bank).refinements, 2);
                assert.equal(rankStop.committedMargin, paired.committedMargin);
                assert.ok(rankStop.retainedMargin < rankStop.committedMargin);
                assert.equal(rankStop.finalLoss, paired.proposal);
                for (const invalid of [true, null, 0, -1, 1.5, 17, 2 ** 32 + 1, '1']) {
                    assert.throws(() => byRow(both, 'paired', 0.5, 0, invalid));
                }
                assert.throws(() => bank.prefill(ref, 1));
                {
                    const start = (ids, retain) => keep(bank.rankedChartSession(
                        ids, 2, 4, 0.125, retain, undefined, undefined, undefined, undefined, 0.5, 'paired'));
                    const refs = Uint32Array.from(both);
                    const session = start(refs, 0.995);
                    refs.fill(0);
                    assert.equal(session.last, undefined);
                    assert.equal(session.remainingSteps, 16);
                    assert.equal(session.committedMargin, 1);
                    assert.equal(keep(session.bank).forwardPasses - bank.forwardPasses, 1);
                    const first = keep(session.advance(windows, 2, 5));
                    const repeated = keep(first.advance(windows, 2, 5));
                    assert.deepEqual(weights(keep(repeated.bank)), weights(refined));
                    assert.equal(repeated.committedMargin, series.committedMargin);
                    const changed = keep(first.advance(Uint32Array.of(2, 1, 2, 3, 4, 5), 1, 6));
                    const report = keep(changed.last);
                    assert.ok(report.applied && report.finalLoss < report.initialLoss);
                    assert.ok(changed.committedMargin >= 0.995);
                    assert.notEqual(report.before, keep(repeated.last).before);
                    assert.equal(changed.appliedSteps, 2);
                    assert.equal(changed.remainingSteps, 14);
                    assert.equal(first.appliedSteps, 1);
                    assert.equal(session.appliedSteps, 0);
                    const closed = keep(start(Uint32Array.from(both), 1).advance(windows, 2, 5));
                    assert.equal(closed.remainingSteps, 0);
                    assert.equal(closed.committedMargin, 1);
                    assert.throws(() => closed.advance(windows, 2, 5));
                    assert.throws(() => first.advance(Uint32Array.of(1, 2, 3, 5, 4), 1, 5));
                    assert.throws(() => first.advance(windows, 1, 5));
                    assert.throws(() => first.advance(new Int32Array(windows), 2, 5));
                    assert.throws(() => start(new Float32Array(both), 0.995));
                    assert.throws(() => start(ref, 0.995));
                }
                for (const bad of ['', 'MEAN', 'per_prompt ', null, true, 1, { toString: () => 'mean' }]) {
                    assert.throws(() => byRow(both, bad, 0));
                }

                // A one-token prompt keeps its gap even when other directions move.
                const single = keep(keep(combined.policyBank(1, 1, true)).step(windows, 2, 5, 0.25, 2));
                const measure = (limit, radius = 0.125) => keep(single.refineChartRanked(
                    windows, 2, 5, Uint32Array.of(4), 1, 1, radius, 1,
                    undefined, undefined, undefined, limit));
                const measured = measure(2);
                assert.equal(measured.referenceRank, 1);
                assert.equal(measured.trials, 1);
                assert.ok(measured.unseenNorm > 0);
                assert.ok(measured.visibleFraction >= 0 && measured.visibleFraction < 1);
                assert.equal(measure(measured.unseenNorm).appliedRadius, 0.125);
                assert.deepEqual(weights(keep(measured.bank)), weights(keep(measure().bank)));
                const limit = 0.75 * measured.unseenNorm;
                const cut = measure(limit);
                assert.equal(cut.appliedRadius, 0.0625);
                assert.equal(cut.trials, 2);
                assert.equal(cut.rankRejections, 0);
                assert.equal(cut.visibilityRejections, 1);
                assert.ok(cut.unseenNorm <= limit);
                assert.equal(cut.retainedMargin, 1);
                assert.deepEqual(weights(keep(cut.bank)), weights(keep(measure(undefined, 0.0625).bank)));
                const stopped = measure(0);
                assert.equal(stopped.applied, false);
                assert.equal(stopped.visibilityRejections, 5);
                assert.ok(stopped.unseenNorm > 0);
                assert.deepEqual(weights(keep(stopped.bank)), weights(single));
                for (const bad of [true, NaN, Infinity, -1, '0', null]) {
                    assert.throws(() => measure(bad));
                }
            }
            const original = read(pair);
            equal(original.weights, expected);
            assert.notDeepEqual(original.logits, read(position).logits);
            assert.equal(position.productMetric, 'poincare');
            for (const bad of ['', 'fisher', 'Fisher_Rao', 'fisher_rao ', 'poincare\0', 0, null]) {
                assert.throws(() => keep(position.withProductMetric(bad)));
            }
            assert.throws(() => keep(token.withProductMetric('fisher_rao')));
            assert.throws(() => keep(token.withProductMetric('complex_projective')));
            const rays = keep(position.withProductMetric('complex_projective'));
            equal(read(rays).logits, read(position).logits);
            const projected = keep(rays.product(token));
            equal(read(projected).weights, expected);
            assert.notDeepEqual(read(projected).logits, original.logits);
            const [pa, pb] = projected.lossGradients(windows, 2, 5, labels).map(keep);
            assert.equal(pa.loss, pb.loss);
            assert(pa.gradients.some(x => x !== 0));
            const nextRays = keep(pa.sgdJoint(8, 1, 1, 16));
            assert.equal(nextRays.productMetric, 'complex_projective');
            const nextProjected = keep(nextRays.product(keep(pb.sgd(8, 1, 1))));
            const affine = [...c.parameters, 1, -2, 0, 3, 0.25, 2, 1, -4];
            const four = keep(model.metricEncoder(0, 4, floats(affine), floats(c.raw_gain),
                c.curvature, c.radius));
            const source = keep(four.withProductMetric('complex_projective'));
            const tilted = keep(source.rotatedProjectivePlane(1, 3, 0.5));
            equal(source.parameters, affine);
            assert.notDeepEqual(tilted.parameters, source.parameters);
            const planes = keep(position.product(tilted));
            const [other, plane] = planes.lossGradients(windows, 2, 5, labels).map(keep);
            const probe = planes.probeProjectivePlane(windows, 2, 5, 1, 1, 3, 0.25, labels);
            let selected, angle;
            try {
                selected = keep(probe.encoder);
                angle = probe.angle;
                probe.losses.fill(0);
                const [minus, center, plus] = probe.losses;
                assert.equal(center, plane.loss);
                assert.equal(probe.targetTokens, plane.targetTokens);
                assert.equal(probe.angularCurvature, (minus + plus - 2 * center) / 0.25**2);
            } finally {
                probe.free();
            }
            equal(selected.parameters, keep(tilted.rotatedProjectivePlane(1, 3, angle)).parameters);
            for (const bad of [true, NaN, 0, '0.25', Infinity, 0.8]) {
                assert.throws(() => keep(planes.probeProjectivePlane(windows, 2, 5, 1, 1, 3, bad)));
            }
            assert.throws(() => keep(planes.probeProjectivePlane(windows, 2, 5, 1.5, 1, 3, 0.25)));
            assert.throws(() => keep(planes.probeProjectivePlane(windows, 2, 5, 1, 1, 3, 0.25, windows)));
            const angular = plane.projectivePlaneGradient(1, 3);
            const [rayLeft, rayRight, ray] = planes.searchProjectiveTangent(windows, 2, 5, 1, 0.25, labels);
            keep(rayLeft);
            keep(rayRight);
            let rayChart;
            try {
                rayChart = keep(ray.encoder);
                ray.lengths.fill(NaN);
                ray.losses.fill(NaN);
                assert.equal(ray.lengths[0], 0);
                assert.equal(ray.losses[0], plane.loss);
                assert.equal(ray.losses[ray.selected], rayRight.loss);
                assert.equal(ray.targetTokens, plane.targetTokens);
                const replay = ray.selected > 0 && ray.selected < ray.lengths.length - 1;
                assert.equal(ray.forwardPasses, ray.lengths.length + Number(replay));
                assert.equal(ray.backwardPasses, 1 + Number(ray.selected !== 0));
                assert(Math.abs(ray.gradientNorm - Math.hypot(...plane.projectiveTangentGradients())) < 1e-10);
            } finally {
                ray.free();
            }
            const freshRay = keep(position.product(rayChart)).lossGradients(windows, 2, 5, labels).map(keep);
            equal(freshRay[0].policyGradients, rayLeft.policyGradients);
            equal(freshRay[1].gradients, rayRight.gradients);
            for (const [factor, radius] of [[0, 0.25], [1.5, 0.25], [1, true], [1, 0], [1, 1.1]]) {
                assert.throws(() => planes.searchProjectiveTangent(windows, 2, 5, factor, radius));
            }
            assert.throws(() => planes.searchProjectiveTangent(windows, 2, 5, 1, 0.25, windows));
            const [sa, sb, selectedPlane] = planes.selectProjectiveGradients(
                windows, 2, 5, 1, 0.25, 2, labels
            );
            keep(sa);
            keep(sb);
            let chosenAxes, chosenProbe;
            try {
                selectedPlane.axes.fill(0);
                chosenAxes = [...selectedPlane.axes];
                assert.equal(selectedPlane.candidates, 2);
                assert.equal(selectedPlane.initialGradient, plane.projectivePlaneGradient(...chosenAxes));
                chosenProbe = selectedPlane.probe;
                if (chosenProbe) keep(chosenProbe);
            } finally {
                selectedPlane.free();
            }
            const [ma, mb, manual] = planes.adaptiveProjectiveGradients(
                windows, 2, 5, 1, ...chosenAxes, 0.25, labels
            ).map(x => x === null ? null : keep(x));
            assert.equal(chosenProbe === undefined, manual === null);
            if (chosenProbe) equal(chosenProbe.losses, manual.losses);
            equal(sa.policyGradients, ma.policyGradients);
            equal(sb.gradients, mb.gradients);
            for (const limit of [true, 1, 1.5, 33]) {
                assert.throws(() => planes.selectProjectiveGradients(windows, 2, 5, 1, 0.25, limit, labels));
            }
            assert.throws(() => planes.selectProjectiveGradients(windows, 2, 5, 1, 0.25, 2, windows));
            const [da, db, trial] = planes.adaptiveProjectiveGradients(
                windows, 2, 5, 1, 1, 3, 0.25, labels
            ).map(x => x === null ? null : keep(x));
            assert.equal(trial === null, Math.abs(angular) * 0.25 > 8 * 2**-23 * Math.max(1, Math.abs(plane.loss)));
            if (trial !== null) {
                assert.equal(trial.angle, angle);
                assert.equal(trial.losses[1], plane.loss);
            }
            const [ea, eb] = trial === null ? [other, plane]
                : keep(position.product(selected)).lossGradients(windows, 2, 5, labels).map(keep);
            equal(da.policyGradients, ea.policyGradients);
            equal(db.gradients, eb.gradients);
            assert.equal(da.loss, db.loss);
            assert.throws(() => planes.adaptiveProjectiveGradients(windows, 2, 5, true, 1, 3, 0.25));
            assert.throws(() => planes.adaptiveProjectiveGradients(windows, 2, 5, 1, 1, 3, 0.25, windows));
            assert(Number.isFinite(angular));
            assert(angular === -plane.projectivePlaneGradient(3, 1));
            const tangent = plane.projectiveTangentGradients();
            assert.equal(tangent.length, 2);
            assert(Math.abs(tangent[1] - (angular - plane.projectivePlaneGradient(0, 2))/2) < 1e-6);
            tangent.fill(NaN);
            assert(plane.projectiveTangentGradients().every(Number.isFinite));
            equal(keep(plane.sgdProjectiveTangent(0, 0.25)).parameters, tilted.parameters);
            const jointRotation = keep(plane.sgdProjectiveTangent(16, 0.25));
            assert.equal(jointRotation.productMetric, 'complex_projective');
            equal(jointRotation.rawGain, tilted.rawGain);
            for (const bad of [true, '0.25', 0, -1, Infinity, NaN, 1.01]) {
                assert.throws(() => keep(plane.sgdProjectiveTangent(16, bad)));
            }
            equal(keep(plane.sgdProjectivePlane(1, 3, 0)).parameters, tilted.parameters);
            equal(keep(plane.sgdProjectivePlane(1, 3, 16)).parameters,
                keep(tilted.rotatedProjectivePlane(1, 3, -16 * angular)).parameters);
            const alone = keep(tilted.lossGradients(windows, 2, 5, labels));
            for (const invalid of [other, alone]) {
                assert.throws(() => invalid.projectiveTangentGradients());
                assert.throws(() => keep(invalid.sgdProjectiveTangent(0, 0.25)));
                assert.throws(() => invalid.projectivePlaneGradient(1, 3));
            }
            for (const bad of [true, -1, 1.5, 2, 3, 4, 2**32, '1']) {
                assert.throws(() => plane.projectivePlaneGradient(bad, 3));
            }
            for (const bad of [true, -1, Infinity, NaN, 1e-100]) {
                assert.throws(() => keep(plane.sgdProjectivePlane(1, 3, bad)));
            }
            const fisher = keep(position.withProductMetric('fisher_rao'));
            equal(fisher.coordinates(ids, 1, 4), position.coordinates(ids, 1, 4));
            equal(read(fisher).logits, read(position).logits);
            const mixed = keep(fisher.product(token));
            equal(read(mixed).weights, expected);
            assert.notDeepEqual(read(mixed).logits, original.logits);
            const [fa, fb] = mixed.lossGradients(windows, 2, 5, labels).map(keep);
            const nextLeft = keep(fa.sgdJoint(8, 1, 1, 16));
            const nextRight = keep(fb.sgd(8, 1, 1));
            assert.equal(nextLeft.productMetric, 'fisher_rao');
            assert.equal(nextRight.productMetric, 'poincare');
            const reverted = keep(keep(fisher.withProductMetric('poincare')).product(token));
            equal(read(reverted).logits, original.logits);
            const [a, b] = pair.lossGradients(windows, 2, 5, labels).map(keep);
            assert.equal(a.loss, b.loss);
            assert.equal(a.targetTokens, 5);
            const [bestA, bestB, choice] = pair.selectMetricGradients(windows, 2, 5, 0, labels);
            keep(bestA);
            keep(bestB);
            let picked;
            try {
                choice.metrics.length = 0;
                choice.losses.fill(NaN);
                assert.deepEqual(choice.metrics, ['poincare', 'fisher_rao', 'complex_projective']);
                assert.deepEqual([...choice.losses], [a.loss, fa.loss, pa.loss]);
                assert.equal(choice.targetTokens, 5);
                assert.equal(choice.forwardPasses, choice.selected === 2 ? 3 : 4);
                assert.equal(bestA.loss, choice.losses[choice.selected]);
                assert(bestA.loss <= a.loss);
                picked = keep(choice.encoder);
                assert.equal(picked.productMetric, choice.metrics[choice.selected]);
                const [x,y] = [[a,b], [fa,fb], [pa,pb]][choice.selected];
                equal(bestA.gradients, x.gradients);
                equal(bestB.gradients, y.gradients);
                equal(bestA.policyGradients, x.policyGradients);
            } finally {
                choice.free();
            }
            const fit = pair.fitMetricPolicy(windows, 2, 5, 0, 2, 0.25, 2, labels);
            let fittedLeft, fittedRight;
            try {
                fit.trace.fill(NaN);
                fit.losses.fill(NaN);
                fit.metrics.length = 0;
                assert.deepEqual(fit.metrics, ['poincare', 'fisher_rao', 'complex_projective']);
                assert.deepEqual([fit.steps, fit.targetTokens, fit.forwardPasses, fit.backwardPasses],
                    [2, 5, 9, 6]);
                const trace = [], policies = [];
                for (const encoder of [position, fisher, rays]) {
                    let current = encoder;
                    for (let step = 0; step <= 2; ++step) {
                        const [loss] = keep(current.product(token)).lossGradients(windows, 2, 5, labels).map(keep);
                        trace.push(loss.loss);
                        if (step < 2) current = keep(loss.sgdPolicy(0.25, 2));
                    }
                    policies.push(current.policyParameters);
                }
                assert.deepEqual([...fit.trace], trace);
                assert.deepEqual([...fit.losses], [trace[2], trace[5], trace[8]]);
                assert(fit.losses[fit.selected] <= fit.losses[0]);
                fittedLeft = keep(fit.left);
                fittedRight = keep(fit.right);
                assert.equal(fittedLeft.productMetric, fit.metrics[fit.selected]);
                assert.deepEqual(fittedLeft.policyParameters, policies[fit.selected]);
            } finally {
                fit.free();
            }
            const trainedProduct = keep(fittedLeft.product(fittedRight));
            const bank = keep(pair.policyBank(0, 3, true));
            const bankLabels = Int32Array.of(-100,-100,-100,-100,5,-100,-100,-100,-100,7);
            const [bankGrad, , bankChoice] = pair.selectMetricGradients(windows, 2, 5, 0, bankLabels).map(keep);
            assert.equal(bank.factor, 0);
            assert.equal(bank.suffixLen, 3);
            assert.equal(bank.separateGates, true);
            const learnedBank = bank.step(windows, 2, 5, 0.25, 2);
            let recalled;
            try {
                learnedBank.metrics.length = 0;
                learnedBank.losses.fill(NaN);
                assert.equal(learnedBank.contexts, 1);
                assert.equal(learnedBank.steps, 1);
                const fitChart = learnedBank.refineChart(windows, 2, 5, 0.0625);
                assert.equal(fitChart.metric, learnedBank.metrics[learnedBank.selected]);
                assert.ok(Number.isFinite(fitChart.gradientNorm));
                if (fitChart.applied) assert.ok(fitChart.proposal < fitChart.before);
                const tuned = keep(fitChart.bank);
                assert.equal(fitChart.protectedRank, 0);
                assert.equal(fitChart.anchorDrift, 0);
                assert.equal(fitChart.retainedMargin, undefined);
                fitChart.free();
                const ref = Uint32Array.of(8, 2, 3, 4);
                const readRef = bank => {
                    const [l, r] = bank.recall(ref).map(keep);
                    return keep(keep(l.product(r)).forward(ref, 1, 4, true)).logits;
                };
                const start = readRef(learnedBank);
                const top = start.indexOf(Math.max(...start));
                const gap = z => z[top] - Math.max(...z.filter((_, i) => i !== top));
                assert.ok(gap(start) > 0);
                for (const extra of [[], [windows.slice(0, 1), 1, 1]]) {
                    const fit = keep(learnedBank.refineChartRanked(
                        windows, 2, 5, ref, 1, 4, 0.0625, 0.5, ...extra));
                    const guarded = keep(fit.bank);
                    const after = readRef(guarded);
                    assert.equal(fit.protectedRank, extra.length ? 1 : 0);
                    assert.ok(fit.trials >= 1 && fit.trials <= 5 && fit.rankRejections <= fit.trials);
                    assert.equal(guarded.forwardPasses - learnedBank.forwardPasses, 2 + 2 * fit.trials);
                    assert.ok(gap(after) >= 0.5 * gap(start));
                    if (fit.applied) {
                        assert.equal(fit.retainedMargin, gap(after) / gap(start));
                        assert.equal(fit.appliedRadius, 0.0625 / 2 ** (fit.trials - 1));
                        assert.ok(fit.proposal < fit.before);
                    } else {
                        assert.equal(fit.appliedRadius, 0);
                        assert.deepEqual(after, start);
                    }
                }
                const ranked = (refs, retain, ...extra) =>
                    learnedBank.refineChartRanked(windows, 2, 5, refs, 1, 4, 0.125, retain, ...extra);
                const nullStep = keep(ranked(ref, 1, windows, 2, 5));
                assert.equal(nullStep.trials, 0);
                assert.equal(nullStep.retainedMargin, undefined);
                assert.equal(nullStep.applied, false);
                for (const bad of [false, -1, 1.01, Infinity, NaN]) assert.throws(() => ranked(ref, bad));
                assert.throws(() => ranked(new Float32Array(4), 0));
                assert.throws(() => ranked(new Uint32Array(129), 0));
                assert.throws(() => ranked(Uint32Array.of(8, 2, 3, 5), 0));
                assert.throws(() => ranked(ref, 0, ref, 1));
                assert.throws(() => ranked(ref, 0, undefined, 1, 4));
                assert.throws(() => ranked(ref, 0, new Float32Array(4), 1, 4));
                assert.throws(() => ranked(ref, 0, ref, 1, 3));
                const blocked = learnedBank.refineChartProtected(windows, 2, 5, windows, 2, 5, 0.0625);
                assert.ok(blocked.protectedRank > 0);
                assert.equal(blocked.gradientNorm, 0);
                assert.equal(blocked.applied, false);
                assert.equal(blocked.anchorDrift, 0);
                const blockedBank = keep(blocked.bank);
                blocked.free();
                assert.equal(blockedBank.forwardPasses, learnedBank.forwardPasses + 1);
                assert.throws(() => learnedBank.refineChartProtected(windows, 2, 5, windows, 1, 5, 0.125));
                assert.throws(() => learnedBank.refineChartProtected(windows, 2, 5, new Uint32Array(129), 129, 1, 0.125));
                assert.throws(() => learnedBank.refineChartProtected(windows, 2, 5, new Float32Array(1), 1, 1, 0.125));
                assert.throws(() => learnedBank.refineChartProtected(windows, 2, 5, windows, 2, 5, true));
                assert.equal(tuned.refinements, 1);
                assert.equal(tuned.steps, 1);
                assert.equal(learnedBank.refinements, 0);
                assert.throws(() => bank.refineChart(windows, 2, 5, 0.125));
                assert.throws(() => learnedBank.refineChart(windows.slice(1), 2, 5, 0.125));
                for (const bad of [true, '1', NaN, Infinity, 0, -1, 1.001]) {
                    assert.throws(() => learnedBank.refineChart(windows, 2, 5, bad));
                }
                assert.deepEqual(learnedBank.metrics, bankChoice.metrics);
                assert.deepEqual(learnedBank.losses, bankChoice.losses);
                assert.equal(learnedBank.selected, bankChoice.selected);
                assert.equal(learnedBank.forwardPasses, bankChoice.forwardPasses);
                recalled = learnedBank.recall(Uint32Array.of(8,2,3,4)).map(keep);
                const match = keep(learnedBank.recallNearby(Uint32Array.of(2,3,4), recalled[1], 0, 0));
                assert.equal(match.source, 'exact');
                assert.equal(match.nearestSquared, undefined);
                const byPosition = keep(recalled[1].withChartSource('position'));
                const trainingAlias = Uint32Array.of(8,3,4), anchor = Uint32Array.of(2,3,4);
                const alignment = learnedBank.alignChart(byPosition, trainingAlias, anchor, 0.25);
                assert.equal(alignment.applied, false);
                assert.equal(alignment.beforeSquared, 0);
                assert.equal(alignment.proposalSquared, 0);
                assert.equal(alignment.anchorDrift, 0);
                assert.equal(alignment.pairedTokens, 3);
                assert.ok(alignment.protectedRank <= 3);
                const restoredChart = keep(alignment.chart);
                alignment.free();
                assert.deepEqual(restoredChart.parameters, byPosition.parameters);
                for (const bad of [false, '1', NaN, Infinity, 0, -1]) {
                    assert.throws(() => learnedBank.alignChart(byPosition, trainingAlias, anchor, bad));
                }
                assert.throws(() => learnedBank.alignChart(byPosition, anchor, anchor, 1));
                assert.throws(() => learnedBank.alignChart(byPosition, trainingAlias, anchor.slice(1), 1));
                assert.throws(() => learnedBank.alignChart(byPosition, trainingAlias, new Int32Array(anchor), 1));
                assert.throws(() => learnedBank.alignChart(byPosition, new Uint32Array(129), new Uint32Array(129), 1));
                const otherView = Uint32Array.of(7,3,4);
                const views = learnedBank.alignViews(byPosition, trainingAlias, otherView, 0.25);
                assert.equal(views.applied, false);
                assert.equal(views.pairedTokens, 3);
                const viewChart = keep(views.chart);
                views.free();
                assert.deepEqual(viewChart.parameters, byPosition.parameters);
                for (const bad of [anchor, trainingAlias, otherView.slice(1), new Int32Array(otherView)]) {
                    assert.throws(() => learnedBank.alignViews(byPosition, trainingAlias, bad, 1));
                }
                assert.throws(() => learnedBank.alignViews(byPosition, trainingAlias, otherView, 0));
                const near = learnedBank.recallNearby(Uint32Array.of(8,3,4), byPosition, 0, 0);
                const inherited = keep(near.left);
                assert.equal(near.source, 'neighbor');
                assert.equal(near.nearestSquared, 0);
                assert.equal(near.rivalSquared, undefined);
                near.free();
                assert.deepEqual(inherited.policyParameters, recalled[0].policyParameters);
                for (const bad of [false, '1', NaN, Infinity, -1]) {
                    assert.throws(() => learnedBank.recallNearby(Uint32Array.of(2,3,4), byPosition, bad, 0));
                    assert.throws(() => learnedBank.recallNearby(Uint32Array.of(2,3,4), byPosition, 1, bad));
                }
            } finally {
                learnedBank.free();
            }
            assert.equal(recalled[0].productMetric, bankChoice.metrics[bankChoice.selected]);
            assert.deepEqual(recalled[0].policyParameters, keep(bankGrad.sgdPolicy(0.25, 2)).policyParameters);
            assert.equal(bank.contexts, 0);
            assert.throws(() => bank.recall(Uint32Array.of(2,3)));
            assert.throws(() => bank.step(Uint32Array.of(1,2,3,4,5,6,2,3,5,7), 2, 5, 0.25, 2));
            assert.throws(() => bank.step(windows, 2, 5, 0.25, -1));
            assert.throws(() => pair.policyBank(0, 1, 'false'));
            assert.throws(() => pair.policyBank(0, 9, false));
            const tracker = pair.trackMetricPolicy(0, 0);
            let tracked;
            try {
                assert.equal(tracker.steps, 0);
                assert.equal(tracker.factor, 0);
                assert.equal(tracker.switchCost, 0);
                assert.deepEqual([...tracker.losses], []);
                tracked = keep(tracker.step(windows, 2, 5, 0.25, 2, labels));
                assert.throws(() => tracker.step(windows, 2, 5, -1, 0, labels));
                assert.throws(() => tracker.step(windows, 2, 5, 0, 1, windows));
                const fork = keep(tracker.step(windows, 2, 5, 0.25, 2, labels));
                assert.deepEqual(fork.losses, tracked.losses);
                assert.equal(tracker.steps, 0);
            } finally {
                tracker.free();
            }
            tracked.credit.fill(NaN);
            tracked.losses.fill(NaN);
            tracked.metrics.length = 0;
            assert.deepEqual([...tracked.losses], [a.loss, fa.loss, pa.loss]);
            assert.deepEqual([...tracked.credit], [0,0,0]);
            assert.equal(tracked.metrics[tracked.selected], picked.productMetric);
            assert.equal(tracked.steps, 1);
            assert.equal(tracked.switches, Number(tracked.selected !== 0));
            assert.equal(tracked.targetTokens, a.targetTokens);
            assert.equal(tracked.forwardPasses, tracked.selected === 2 ? 3 : 4);
            assert.deepEqual(keep(tracked.left).policyParameters, keep(bestA.sgdPolicy(0.25, 2)).policyParameters);
            const locked = keep(pair.trackMetricPolicy(0, 1000));
            assert.equal(keep(locked.step(windows, 2, 5, 0.25, 2, labels)).selected, 0);
            for (const bad of [true, -1, NaN, Infinity, '0']) {
                assert.throws(() => pair.trackMetricPolicy(0, bad));
            }
            const budget = pair.budgetMetricPolicy(windows, 2, 5, 0, 16, 0.25, 2, labels);
            let decision, finalGate, frozen, tail;
            try {
                decision = keep(budget.search);
                finalGate = keep(budget.left);
                frozen = keep(budget.right);
                budget.continuation.fill(NaN);
                budget.horizons.fill(0);
                tail = budget.continuation;
                const n = decision.updates[decision.selected];
                assert.equal(budget.horizons.length, n + 1);
                assert.equal(budget.horizons[0], 5);
                assert.equal(budget.reusedEndpoint, n < budget.horizons[n]);
                assert.equal(budget.forwardPasses, 19 - Number(budget.reusedEndpoint));
                assert.equal(budget.backwardPasses, 16);
                assert.equal(tail.length + decision.backwardPasses, 16);
            } finally {
                budget.free();
            }
            let controlGate = keep(decision.left);
            for (const ce of tail) {
                const model = keep(controlGate.product(frozen));
                const loss = model.lossGradients(windows, 2, 5, labels).map(keep)[0];
                assert.equal(loss.loss, ce);
                controlGate = keep(loss.sgdPolicy(0.25, 2));
            }
            assert.deepEqual(finalGate.policyParameters, controlGate.policyParameters);
            for (const bad of [true, 0, 2, 25, 3.5, '3', 2**32]) {
                assert.throws(() => pair.budgetMetricPolicy(windows, 2, 5, 0, bad, 0, 1, labels));
            }
            const referenceFit = keep(pair.fitMetricPolicy(windows, 2, 5, 0, 4, 0.25, 2, labels));
            const race = pair.raceMetricPolicy(windows, 2, 5, 0, 4, 0.25, 2, labels);
            let raceLeft, raceRight, raceLoss;
            try {
                race.metrics.length = 0;
                race.trace.fill(NaN);
                race.updates.fill(0);
                assert.deepEqual(race.metrics, referenceFit.metrics);
                assert.equal(race.targetTokens, referenceFit.targetTokens);
                assert.equal(race.updates[race.selected], 4);
                assert.equal(race.backwardPasses, race.updates.reduce((s,n) => s+n, 0));
                assert.equal(race.forwardPasses, race.backwardPasses + race.metrics.length);
                const expectedTrace = [];
                race.updates.forEach((n, i) => {
                    assert(n >= 1 && n <= 4);
                    expectedTrace.push(...referenceFit.trace.slice(5*i, 5*i+n+1));
                });
                assert.deepEqual([...race.trace], expectedTrace);
                raceLoss = referenceFit.losses[race.selected];
                raceLeft = keep(race.left);
                raceRight = keep(race.right);
                assert.equal(raceLeft.productMetric, race.metrics[race.selected]);
            } finally {
                race.free();
            }
            const raced = keep(raceLeft.product(raceRight));
            assert.equal(raced.lossGradients(windows, 2, 5, labels).map(keep)[0].loss, raceLoss);
            const singleRace = keep(pair.raceMetricPolicy(windows, 2, 5, 1, 3, 0, 1));
            assert.deepEqual([...singleRace.updates], [3]);
            assert.throws(() => pair.raceMetricPolicy(windows, 2, 5, 0, 3, 0, 1, windows));
            const frozenFit = keep(pair.fitMetricPolicy(windows, 2, 5, 1, 1, 0, 0));
            assert.deepEqual(frozenFit.metrics, ['poincare']);
            assert.equal(frozenFit.trace[0], frozenFit.trace[1]);
            for (const bad of [true, -1, 0, 9, 0.5, '2', 2**32]) {
                assert.throws(() => pair.fitMetricPolicy(windows, 2, 5, 0, bad, 0, 1, labels));
                assert.throws(() => pair.raceMetricPolicy(windows, 2, 5, 0, bad, 0, 1, labels));
            }
            for (const bad of [true, -1, Infinity, NaN, 1e-100, '1']) {
                assert.throws(() => pair.fitMetricPolicy(windows, 2, 5, 0, 2, bad, 1, labels));
                assert.throws(() => pair.raceMetricPolicy(windows, 2, 5, 0, 2, bad, 1, labels));
            }
            assert.throws(() => pair.fitMetricPolicy(windows, 2, 5, 0, 2, 0, 1, windows));
            const chosenEncoder = keep(bestA.sgdJoint(8, 1, 1, 16));
            assert.equal(chosenEncoder.productMetric, picked.productMetric);
            const chosenProduct = keep(chosenEncoder.product(keep(bestB.sgd(8, 1, 1))));
            const [, , only] = pair.selectMetricGradients(windows, 2, 5, 1).map(keep);
            assert.deepEqual(only.metrics, ['poincare']);
            assert.equal(only.forwardPasses, 1);
            for (const bad of [true, -1, 2, 0.5, '0', 2**32]) {
                assert.throws(() => pair.selectMetricGradients(windows, 2, 5, bad, labels));
            }
            assert.throws(() => pair.selectMetricGradients(windows, 2, 5, 0, windows));
            assert.equal(b.targetTokens, 5);
            assert(a.policyGradients.some(x => x !== 0));
            assert.equal(b.policyGradients, undefined);
            assert.equal(a.gradients.length, 8);
            assert.equal(b.gradients.length, 4);
            const updatedPair = keep(keep(a.sgdJoint(8, 1, 1, 16)).product(keep(b.sgd(8, 1, 1))));
            equal(read(pair).logits, original.logits);
            for (const current of [pair, updatedPair, chosenProduct, trainedProduct, raced, mixed, keep(nextLeft.product(nextRight)),
                projected, nextProjected]) {
                const {logits, weights} = read(current);
                const prefix = keep(current.prefill(ids.slice(0,2), 256));
                const tail = keep(prefix.withSuffix(ids.slice(2)));
                equal(tail.lastWeights, [...weights.slice(6,8), ...weights.slice(14,16), ...weights.slice(22)]);
                assert.equal(prefix.tokenCount, 2);
                const cached = tail.nextLogits();
                assert.equal(cached.length, logits.length);
                logits.forEach((v, i) => assert(Math.abs(cached[i] - v) < 2e-6));
                assert.throws(() => keep(current.prefill(ids, tail.cacheValues - 1)));
            }
            equal(read(keep(e.withoutQueryPolicy())).logits, read(enc).logits);
            equal(e.coordinates(ids, 1, 4), enc.coordinates(ids, 1, 4));
            assert.notDeepEqual(read(e).logits, read(enc).logits);
            const root = keep(e.prefill(ids.slice(0, 2), 128));
            const g = loss(e);
            assert.equal(g.targetTokens, 5);
            assert(g.policyGradients.some((x, i) => i % 2 && x !== 0));
            assert.throws(() => keep(g.sgdJoint(0, 0, 0, true)));
            equal(keep(g.sgd(1, 1, 1)).policyParameters, q.parameters);
            const gateOnly = keep(g.sgdJoint(0, 0, 0, q.rate));
            for (const rates of [[true, 1], [1, false], [1, 1e-100], [NaN, 1]]) {
                assert.throws(() => keep(g.sgdPolicy(...rates)));
            }
            const bias = keep(g.sgdPolicy(q.rate, 0));
            const slopes = keep(g.sgdPolicy(0, q.rate));
            const learned = gateOnly.policyParameters;
            equal(bias.policyParameters, q.parameters.map((v, i) => i % 2 ? v : learned[i]));
            equal(slopes.policyParameters, q.parameters.map((v, i) => i % 2 ? learned[i] : v));
            equal(slopes.parameters, e.parameters);
            assert.notDeepEqual(gateOnly.policyParameters, e.policyParameters);
            equal(gateOnly.coordinates(ids, 1, 4), enc.coordinates(ids, 1, 4));
            const joint = keep(g.sgdJoint(1, 1, 1, q.rate));
            equal(joint.policyParameters, gateOnly.policyParameters);
            assert.notDeepEqual(joint.parameters, e.parameters);
            assert(loss(joint).loss < g.loss);
            for (const [snapshot, prefix] of [[e, root], [joint, keep(joint.prefill(ids.slice(0, 2), 128))]]) {
                const {logits, weights} = read(snapshot);
                const tail = keep(prefix.withSuffix(ids.slice(2)));
                equal(tail.lastWeights, [...weights.slice(6,8), ...weights.slice(14,16), ...weights.slice(22)]);
                const cached = tail.nextLogits();
                assert.equal(cached.length, logits.length);
                logits.forEach((v, i) => assert(Math.abs(cached[i] - v) < 2e-6));
                assert.throws(() => keep(snapshot.prefill(ids, tail.cacheValues - 1)));
            }
        }
    } finally {
        for (const handle of owned.reverse()) handle.free();
    }
}

decoderMetricPolicy();
decoderMetricEncoder();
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
        assert.throws(() => grad.metric_gradients(), /metric pair/);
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
