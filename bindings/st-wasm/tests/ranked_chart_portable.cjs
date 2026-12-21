// Compare the Python fixture output to a Node-target portable-host-lm build.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const c = require('../../fixtures/lm_metric_encoder.json');
const q = require('../../fixtures/query_geometry.json');
const f = require('./native_causal_lm_cache_fixture.json');

if (![4, 5].includes(process.argv.length)) {
    throw Error('usage: node ranked_chart_portable.cjs package.js python.json [return.json]');
}
const {NativeCausalLm} = require(path.resolve(process.argv[2]));
const peer = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const refs = Uint32Array.of(8, 2, 3, 4, 1, 2, 3, 4);
const windows = Uint32Array.from(q.windows);
const floats = values => Float32Array.from(values);
const owned = [];
const keep = value => { owned.push(value); return value; };

function read(bank, ids) {
    const [left, right] = bank.recall(ids).map(keep);
    return [...keep(keep(left.product(right)).forward(ids, 1, 4, true)).logits];
}

function describe(bank, session, steps) {
    const report = keep(session.last);
    const state = keep(session.bank);
    assert.equal(session.appliedSteps, steps);
    assert.ok(report.applied && report.finalLoss < report.initialLoss);
    const ratios = [], logits = [], tail = [];
    for (const start of [0, 4]) {
        const ids = refs.slice(start, start + 4);
        const before = read(bank, ids), after = read(state, ids);
        const winner = before.indexOf(Math.max(...before));
        const gap = row => row[winner] - Math.max(...row.filter((_, j) => j !== winner));
        assert.ok(gap(before) > 0);
        ratios.push(gap(after) / gap(before));
        const cache = keep(state.prefill(ids, 512));
        assert.deepEqual([...cache.nextLogits()], after);
        logits.push(...after);
        tail.push(...keep(cache.withSuffix(Uint32Array.of(7))).nextLogits());
    }
    assert.equal(Math.min(...ratios), session.committedMargin);
    assert.ok(session.committedMargin >= 0.995);
    return {
        selected: report.appliedMarginScope, steps: session.appliedSteps,
        radius: report.appliedRadius, trials: report.trials,
        passes: state.forwardPasses - bank.forwardPasses,
        initial: report.initialLoss, final: report.finalLoss,
        margin: session.committedMargin, ratios,
        weights: [...state.recall(refs.slice(0, 4)).map(keep)[1].parameters],
        logits, tail,
    };
}

function compare(name, actual) {
    const expected = peer[name];
    const errors = {};
    for (const field of ['selected', 'steps', 'radius', 'trials', 'passes']) {
        assert.equal(actual[field], expected[field], name + '.' + field);
    }
    for (const field of ['initial', 'final', 'margin', 'ratios', 'weights', 'logits', 'tail']) {
        const label = name + '.' + field;
        assert.equal(Array.isArray(actual[field]), Array.isArray(expected[field]), label);
        const x = [].concat(actual[field]), y = [].concat(expected[field]);
        assert.equal(x.length, y.length, label);
        assert.ok(x.length && x.every(Number.isFinite) && y.every(Number.isFinite), label);
        const error = Math.max(...x.map((v, i) => Math.abs(v - y[i])));
        assert.ok(error <= 2e-6, label + ' max absolute difference: ' + error);
        errors[field] = error;
    }
    console.log(name, 'retained', actual.margin, 'max absolute differences', JSON.stringify(errors));
}

try {
    const model = keep(NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64')));
    const profile = [model.hostAttentionExp, model.hostGeluTanh];
    assert.deepEqual(profile, ['portable_libm_exp_f64.v1', 'portable_libm_tanh_f32.v1'],
        'build WASM with portable-host-lm');
    assert.deepEqual(peer.profile, profile);
    const gate = keep(model.queryGeometry(0, floats(q.parameters), q.curvature,
        q.radius, q.raw_gain, q.decay));
    const chart = keep(model.metricEncoder(0, 2, floats(c.parameters), floats(c.raw_gain),
        c.curvature, c.radius));
    const pair = keep(keep(chart.withQueryPolicy(gate)).product(keep(chart.withChartSource('token'))));
    const template = keep(pair.policyBank(1, 3, true));
    const step = state => keep(state.step(windows, 2, 5, 0.25, 2));
    const bank = step(template);
    const root = keep(bank.rankedChartSession(refs, 2, 4, 0.125, 0.995,
        undefined, undefined, undefined, undefined, 0.5, 'paired'));
    const first = keep(root.advance(windows, 2, 5));
    const fixed = keep(first.advance(windows, 2, 5));
    const changed = keep(first.advance(Uint32Array.of(2, 1, 2, 3, 4, 5), 1, 6));
    compare('first', describe(bank, first, 1));
    compare('fixed', describe(bank, fixed, 2));
    compare('changed', describe(bank, changed, 2));

    // Load Python's actual payload, not a reconstruction from the local sessions.
    const raw = Uint8Array.from(Buffer.from(peer.fixed_bank.payload, 'base64'));
    const loaded = keep(template.restoreCheckpoint(raw, peer.fixed_bank.id));
    const local = keep(keep(fixed.bank).checkpoint());
    assert.deepEqual(local.payload, raw);
    assert.equal(local.id, peer.fixed_bank.id);
    const control = keep(loaded.step(windows, 2, 5, 0, 0));
    const updated = step(loaded);
    assert.deepEqual(keep(loaded.checkpoint()).payload, raw);
    assert.equal(updated.steps, loaded.steps + 1);
    assert.equal(updated.refinements, loaded.refinements);
    for (const field of ['metrics', 'selected', 'losses', 'steps', 'refinements']) {
        assert.deepEqual(updated[field], control[field], field);
    }
    const prompt = refs.slice(0, 4);
    const [frozen, before] = control.recall(prompt).map(keep);
    const [trained, after] = updated.recall(prompt).map(keep);
    assert.equal(before.productMetric, control.metrics[control.selected]);
    assert.equal(after.productMetric, before.productMetric);
    assert.deepEqual(after.parameters, before.parameters);
    assert.deepEqual([...trained.policyParameters], peer.next_gate);
    assert.notDeepEqual(trained.policyParameters, frozen.policyParameters);
    const logits = [...keep(updated.prefill(prompt, 512)).nextLogits()];
    assert.deepEqual(logits, peer.next_logits);
    assert.notDeepEqual(logits, [...keep(control.prefill(prompt, 512)).nextLogits()]);
    const saved = keep(updated.checkpoint());
    assert.equal(saved.id, peer.next_bank_id);
    assert.equal(template.contexts, 0);
    if (process.argv[4]) {
        const payload = Buffer.from(saved.payload).toString('base64');
        fs.writeFileSync(process.argv[4], JSON.stringify({payload, id: saved.id}), {flag: 'wx'});
    }
    console.log('Python bank restored and advanced in WASM:', saved.id);
} finally {
    for (const handle of owned.reverse()) handle.free();
}
