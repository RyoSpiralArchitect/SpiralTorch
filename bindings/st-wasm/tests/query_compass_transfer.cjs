// Node peer of bindings/st-py/tests/query_compass_transfer.py.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {NativeCausalLm} = require(process.argv[2]);
const {archive, config, prompts, requests} = JSON.parse(fs.readFileSync(0, 'utf8'));
const model = NativeCausalLm.fromGpt2(config, Buffer.from(archive));

function replay({id, basis, checkpoint, read_basis, self_bias, reset}) {
    const owned = [];
    const keep = value => { owned.push(value); return value; };
    try {
        const raw = Buffer.from(checkpoint);
        const gate = keep(model.restoreQueryGeometry(raw, id));
        assert.equal(gate.scoreBasis, basis);
        assert.equal(gate.selfBias, self_bias);
        const saved = keep(gate.checkpoint());
        assert.equal(saved.id, id);
        assert.deepEqual(Buffer.from(saved.payload), raw);
        const reader = reset ? keep(gate.withSelfBias(0)) :
            basis === read_basis ? gate : keep(gate.withScoreBasis(read_basis));
        assert.equal(reader.scoreBasis, read_basis);
        const reads = prompts.map(prompt => {
            const x = Uint32Array.from(prompt);
            const start = owned.length;
            try {
                const full = keep(reader.forward(x, 1, x.length, true));
                const prefix = keep(reader.prefill(x.slice(0, 2), 4096));
                const cached = keep(prefix.withSuffix(x.slice(2)));
                return [[...full.logits], [...cached.nextLogits()]];
            } finally {
                while (owned.length > start) owned.pop().free();
            }
        });
        return {id, read_basis: reader.scoreBasis, self_bias: reader.selfBias, reads};
    } finally {
        for (const value of owned.reverse()) value.free();
    }
}

try {
    process.stdout.write(JSON.stringify(requests.map(replay)));
} finally {
    model.free();
}
