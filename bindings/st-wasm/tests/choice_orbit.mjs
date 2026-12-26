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
const { choiceOrbitOrders, zspaceChoiceOrbitObject: evaluate, zspaceChoiceOrbitJson } =
    typeof mod.default === 'object' ? mod.default : mod;

const orders = choiceOrbitOrders(3);
assert.deepEqual(orders, [[0, 1, 2], [1, 2, 0], [2, 0, 1]]);
const first = [[1, 0, 0], [1, 0, 0], [1, 0, 0]];
const split = evaluate({ rows: first });
assert.deepEqual(split, JSON.parse(zspaceChoiceOrbitJson(JSON.stringify({ rows: first }))));
assert.equal(split.semantic_owner, 'st-core::inference::choice_orbit');
assert.equal(split.balanced, true);
assert.equal(split.selected, null);
assert.equal(split.arithmetic_selected, null);
assert.equal(split.logit_gradient, null);
assert.ok(Math.abs(split.dispersion - 2 / 3) < 1e-14);
const repeated = evaluate({ rows: first, orders: Array(3).fill(orders[0]) });
assert.equal(repeated.balanced, false);
assert.equal(repeated.selected, 0);
const aligned = evaluate({ rows: [[0, 1, 0], [1, 0, 0], [0, 0, 1]] });
assert.deepEqual(aligned.probabilities, [0, 1, 0]);
assert.equal(aligned.selected, 1);
assert.equal(aligned.dispersion, 0);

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
console.log('Choice orbit: checked rotations, abstention, pullback and input guards.');
