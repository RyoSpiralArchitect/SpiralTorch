// SPDX-License-Identifier: AGPL-3.0-or-later
// Project saved synthetic logits, never run the model.
'use strict';
const fs = require('node:fs');
const assert = require('node:assert/strict');
const {NativeCausalLm} = require(process.argv[2]);
const {plan, groups} = JSON.parse(fs.readFileSync(0, 'utf8'));
const model = NativeCausalLm.fromGpt2(JSON.stringify(plan.config), Buffer.from(plan.archive));
const a = Uint32Array.from(plan.maps.coverage);
const c = Uint32Array.from(plan.maps.controlled);
const anchor = plan.anchor;
const policy = model.restoreQueryBlend(Buffer.from(anchor.checkpoint), anchor.id);
const row = values => {
    const logits = new Float32Array(178);
    logits.set(values);
    return logits;
};
try {
    const out = Buffer.alloc(3 * 2 * 3072 * 4 * 8 * 4);
    let pos = 0;
    for (const group of groups.orders) {
        for (const split of ['conflict', 'agree']) {
            const raw = group[split];
            for (let i=0; i<3072; i++) {
                const parent = row(raw.parent[i]);
                const x = row(raw['coverage/raw'][i]);
                const y = row(raw['controlled/raw'][i]);
                const left = policy.pairMassLogits(parent, x, a);
                const right = policy.pairMassLogits(parent, y, c);
                for (const v of [left, right, policy.composePairMassLogits(1, parent, x, a, y, c),
                                 policy.composePairMassLogits(1, parent, y, c, x, a)]) {
                    assert.equal(v.length, 178);
                    assert.ok(v.subarray(8).every(z => z === 0));
                    for (const z of v.subarray(0, 8)) pos = out.writeFloatLE(z, pos);
                }
            }
        }
    }
    assert.equal(pos, out.length);
    process.stdout.write(out);
} finally {
    policy.free();
    model.free();
}
