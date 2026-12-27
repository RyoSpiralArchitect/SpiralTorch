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
} = typeof mod.default === 'object' ? mod.default : mod;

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
    assert.equal(JSON.parse(choiceOrbitPenaltyJson(JSON.stringify(request))).logit_gradient[0][1], 0);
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
console.log('Choice orbit: checked rotations, abstention, supervised and dispersion gradients, input guards.');
