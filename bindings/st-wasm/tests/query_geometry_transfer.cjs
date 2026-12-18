// Node peer of bindings/st-py/tests/query_geometry_transfer.py.
'use strict';
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const fs = require('node:fs');
const {NativeCausalLm} = require(process.argv[2]);
const c = require('../../fixtures/query_geometry.json');
const f = require('./native_causal_lm_cache_fixture.json');
const model = () => NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64'));
const x = Uint32Array.from(c.windows);
const y = Int32Array.from(c.labels);

function run(base, {energy, basis, bytes, pin, adamw, paired, gain, split, train_self}, restore) {
    function pairedStep(loss) {
        if (train_self) return loss.stepWithGainAndSelfAtDistance(0.125);
        if (split) return loss.stepSplitGainAtDistance(0.125, 0.25);
        return gain ? loss.stepWithGainAtDistance(0.125) : loss.sgd(c.rate);
    }
    const owned = [];
    const keep = value => { owned.push(value); return value; };
    const step = gate => keep(paired ? gate.pairedLossGradients(x, 2, 5, 0.5) : gate.qkvLossGradients(x, 2, 5, y));
    function observe(gate) {
        const s = step(gate);
        assert.equal(s.targetTokens, paired ? 2 : 5);
        if (paired) assert.equal(s.qkvGradients, undefined);
        const ctx = keep(gate.prefill(x.slice(0, 2), 4096));
        const cached = keep(ctx.withSuffix(x.slice(2, 4))).nextLogits();
        const read = keep(gate.forward(x.slice(0, 4), 1, 4, true));
        return [s, {
            parameters: [...gate.parameters], weights: [...gate.qkvWeights],
            gain: [gate.rawGain, s.rawGainGradient],
            diagonal: [gate.selfBias, s.selfBiasGradient],
            loss: [s.loss], gradient: [...s.gradients], qkv: paired ? [] : [...s.qkvGradients],
            logits: [...read.logits], cached: [...cached],
        }];
    }
    try {
        let state, opt;
        if (restore) {
            const raw = Buffer.from(bytes, 'base64');
            if (adamw) opt = keep(base.restoreQueryAdamW(raw, pin));
            else state = keep(base.restoreQueryGeometry(raw, pin));
        } else {
            const bind = energy ? 'queryEnergy' : 'queryGeometry';
            const root = keep(base[bind](c.layer, Float32Array.from(c.parameters),
                c.curvature, c.radius, c.raw_gain, c.decay));
            const gate = keep(root.withScoreBasis(basis));
            if (adamw) {
                opt = keep(gate.adamw(0.9, 0.999, 1e-5));
                opt = keep(opt.step(step(gate), 1 / 256, 1 / 512, 0, 0.01));
                opt = keep(opt.step(step(keep(opt.router())), 1 / 256, 0, 0, 0.01));
            } else if (paired) {
                const first = step(gate);
                state = keep(pairedStep(first));
                assert.deepEqual(state.qkvWeights, gate.qkvWeights);
            } else state = keep(step(gate).sgdJoint(0.125, 0.125));
        }
        if (adamw) {
            assert.deepEqual([...opt.steps], [2, 1]);
            assert.equal(opt.revision, 2);
            state = keep(opt.router());
        }
        assert.equal(state.usesInnovationEnergy, energy);
        assert.equal(state.scoreBasis, basis);
        const saved = keep((adamw ? opt : state).checkpoint());
        const data = Buffer.from(saved.payload);
        assert.equal(saved.id, 'sha256:' + createHash('sha256').update(data).digest('hex'));
        if (restore) {
            assert.equal(data.toString('base64'), bytes);
            assert.equal(saved.id, pin);
        }
        const [gradient, before] = observe(state);
        let next;
        if (adamw) {
            const advanced = keep(opt.step(gradient, 1 / 256, 1 / 512, 0, 0.01));
            assert.deepEqual([...advanced.steps], [3, 2]);
            assert.equal(advanced.revision, 3);
            next = keep(advanced.router());
        } else if (paired) {
            next = keep(pairedStep(gradient));
            assert.deepEqual(next.qkvWeights, state.qkvWeights);
            assert.notDeepEqual(next.parameters, state.parameters);
            if (train_self) {
                assert.notEqual(state.selfBias, 0);
                assert.notEqual(next.selfBias, state.selfBias);
            }
        } else next = keep(gradient.sgdJoint(0.125, 0.125));
        const [, after] = observe(next);
        return {energy, basis, adamw, paired, gain, split, train_self, bytes: data.toString('base64'), pin: saved.id, before, after};
    } finally {
        for (const value of owned.reverse()) value.free();
    }
}

const requests = JSON.parse(fs.readFileSync(0, 'utf8'));
const bases = [
    'metric', 'axis:0', 'energy', 'signed_cosine',
    'signed_tangent', 'signed_poincare', 'odd_poincare', 'odd_past',
];
for (const energy of [false, true]) {
    const seen = requests.filter(r => r.energy === energy).map(r => r.basis);
    assert.deepEqual(seen.sort(), [...bases].sort());
}
assert.equal(requests.length, 2 * bases.length);
const original = model();
const fresh = model();
try {
    process.stdout.write(JSON.stringify(requests.map(request => ({
        restored: run(fresh, request, true),
        native: run(original, request, false),
    }))));
} finally {
    original.free();
    fresh.free();
}
