// SPDX-License-Identifier: AGPL-3.0-or-later
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { pathToFileURL } from 'node:url';

const glue = pathToFileURL(process.argv[2]);
const entry = await import(glue.href);
const st = typeof entry.default === 'object' ? entry.default : entry;
if (typeof entry.default === 'function') {
    const raw = await entry.default({
        module_or_path: readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm'))),
    });
    test('a second coordinate matrix survives growth during the first copy', () => {
        const ptr = raw.__wbindgen_malloc(8, 4);
        const v = new Float32Array(raw.memory.buffer, ptr, 2);
        v.set([.25, 0]);
        try {
            const x = new Float32Array(262144);
            const d = st.poincareDistances(x, v, 2, -1);
            assert.equal(v.byteLength, 0, 'test requires a fresh instance which grows');
            assert.equal(d.length, 131072);
            const expected = 2 * Math.atanh(.25);
            assert.ok(d.every(t => Math.abs(t - expected) < 1e-12));
        } finally {
            raw.__wbindgen_free(ptr, 8, 4);
        }
    });
}

test('implicit loss of limits cannot turn infeasibility into a valid question', () => {
    const ids = [0, 1, 2];
    const request = {
        left: [3, 2, 2], right: [2, 3, 2],
        event: ids.map(i => ids.map(j => i !== j)),
        threshold: 5, questions: ids.map(i => ({row: i, column: i, at_least: 1})),
    };
    const limits = [{row: 0, column: 2, lower: 4}];
    assert.equal(st.choiceEventQuestionObject({...request, limits}).reason, 'infeasible');
    assert.deepEqual(st.choiceEventQuestionObject(request).before, {
        minimum: 1, maximum: 7, decision: null,
    });
    const hidden = Object.defineProperty({...request}, 'limits', {value: limits});
    assert.throws(() => st.choiceEventQuestionObject(hidden));
    const inherited = Object.assign(Object.create({limits}), request);
    assert.throws(() => st.choiceEventQuestionObject(inherited));
});

for (const key of ['lower', 'upper']) {
    for (const inherited of [false, true]) {
        test(key + ' must not disappear inside a cell limit (inherited=' + inherited + ')', () => {
            const ids = [0, 1, 2];
            const event = {
                left: [3, 2, 2], right: [2, 3, 2],
                event: ids.map(i => ids.map(j => i !== j)),
            };
            const question = {threshold: 5, questions: [{row: 0, column: 0, at_least: 1}]};
            const bound = key === 'lower' ? 2 : 0;
            const other = key === 'lower' ? {upper: 2} : {lower: 0};
            const cell = {row: 0, column: 2, ...other};
            const limits = [cell, {row: 1, column: 2, lower: 1}];
            if (key === 'lower') {
                assert.equal(st.choiceEventQuestionObject({
                    ...event, ...question, limits: [{...cell, lower: bound}, limits[1]],
                }).reason, 'infeasible');
                assert.deepEqual(st.choiceEventQuestionObject({...event, ...question, limits}).before,
                                 {minimum: 3, maximum: 7, decision: null});
            }
            if (inherited) Object.setPrototypeOf(cell, {[key]: bound});
            else Object.defineProperty(cell, key, {value: bound});
            assert.throws(() => st.choiceEventQuestionObject({...event, ...question, limits}));
            assert.throws(() => st.choiceLimitedEventBoundsObject({...event, limits}));
        });
    }
}

test('a hidden score interpretation is not an implicit weights request', () => {
    const rows = [[1, 0], [0, 1]];
    assert.equal(st.zspaceChoiceOrbitObject({rows}).input, 'weights');
    assert.equal(st.zspaceChoiceOrbitObject({rows, input: 'logits'}).input, 'logits');
    assert.throws(() => st.zspaceChoiceOrbitObject(
        Object.defineProperty({rows}, 'input', {value: 'logits'})));
    assert.throws(() => st.zspaceChoiceOrbitObject(Object.assign(Object.create({input: 'logits'}), {rows})));
});

test('tensor loss cannot accept a second hidden logit source', () => {
    const z = new st.AutogradTensor(2, 2, new Float32Array(4), true);
    try {
        const plan = {move_weight: 1, keep_weight: 1, transitions: [[1, 0]]};
        z.choiceTransportLoss(plan).free();
        const rejected = Object.defineProperty(plan, 'logits', {value: [[0, 0], [1, 1]]});
        assert.throws(() => z.choiceTransportLoss(rejected), /invalid object|logits must be an enumerable own field/);
        const inherited = Object.assign(Object.create({logits: rejected.logits}), plan);
        assert.throws(() => z.choiceTransportLoss(inherited), /invalid object|logits must be an enumerable own field/);
    } finally {
        z.free();
    }
});

for (const key of ['write_mask', 'event_mask', 'geometry']) {
    test('a supplied ' + key + ' must not be lost or reinterpreted', () => {
        const x = new st.AutogradTensor(1, 2, Float32Array.of(3, -1), true);
        const r = new st.AutogradTensor(1, 1, Float32Array.of(0), true);
        const ledger = new st.ChoiceLedger(x, {write_mask: [true]});
        const plan = {candidates: [[1, 0]], geometry: 'root'};
        const apply = obj => key === 'event_mask' ? ledger.advance(r, obj) : x.choicePatch(r, obj);
        try {
            if (key === 'geometry') {
                assert.throws(() => apply({...plan, geometry: {root: null}}));
                assert.throws(() => ledger.advance(r, {...plan, geometry: {root: null}}));
            } else {
                const hidden = Object.defineProperty({...plan}, key, {value: [false]});
                assert.throws(() => apply(hidden));
                const inherited = Object.assign(Object.create({[key]: [false]}), plan);
                assert.throws(() => apply(inherited));
            }
            assert.deepEqual([...x.values()], [3, -1]);
        } finally {
            ledger.free();
            r.free();
            x.free();
        }
    });
}
