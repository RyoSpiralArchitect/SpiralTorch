// Node peer of bindings/st-py/tests/query_switch_transfer.py.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {NativeCausalLm} = require(process.argv[2]);
const {config, archive, prompts, requests, fit} = JSON.parse(fs.readFileSync(0, 'utf8'));
const model = NativeCausalLm.fromGpt2(config, Buffer.from(archive));

function compact(logits, weights) {
    assert.equal(logits.length, 178);
    assert.ok(logits.subarray(8).every(x => x === 0));
    assert.ok(weights.length === 3 || weights.length === 12);
    return [...logits.slice(0, 8), ...weights.slice(-3)];
}

function inferDirections({anchor, ids}) {
    const start = model.restoreQueryBlend(Buffer.from(anchor.checkpoint), anchor.id);
    try {
        const fitted = start.fitQueryDirections(Uint32Array.from(ids), 64, 5, 0.5);
        try {
            assert.deepEqual(fitted.parameters, new Float32Array(6));
            return [...fitted.queryDirections];
        } finally {
            fitted.free();
        }
    } finally {
        start.free();
    }
}

function replay({id, checkpoint, axis, directions, kind, parent, frozen_parent, pairs}) {
    const owned = [];
    const keep = x => { owned.push(x); return x; };
    try {
        const raw = Buffer.from(checkpoint);
        if (parent) {
            const source = keep(model.restoreQueryBlend(Buffer.from(parent.checkpoint), parent.id));
            const mapped = keep(kind === 'query_value_amplitude'
                ? source.withoutAmplitudeInteraction()
                : source.withAmplitudeProxy(1, -8));
            const folded = keep(mapped.checkpoint());
            assert.equal(folded.id, id);
            assert.deepEqual(Buffer.from(folded.payload), raw);
        }
        const blend = keep(model.restoreQueryBlend(raw, id));
        let stripped;
        const vocabPairs = pairs && Uint32Array.from(pairs);
        if (frozen_parent) {
            stripped = keep(blend.withoutAmplitudeInteraction());
            const original = keep(stripped.checkpoint());
            assert.equal(original.id, frozen_parent.id);
            assert.deepEqual(Buffer.from(original.payload), Buffer.from(frozen_parent.checkpoint));
        }
        assert.equal(blend.queryAxis ?? null, axis);
        assert.equal(blend.featureKind, kind);
        assert.deepEqual(blend.queryDirections, directions ? Float32Array.from(directions) : undefined);
        const saved = keep(blend.checkpoint());
        assert.equal(saved.id, id);
        assert.deepEqual(Buffer.from(saved.payload), raw);
        const reads = prompts.map(prompt => {
            const x = Uint32Array.from(prompt);
            const start = owned.length;
            try {
                const full = keep(blend.forward(x, 1, 4, true));
                const prefix = keep(blend.prefill(x.slice(0, 2), 4096));
                const cached = keep(prefix.withSuffix(x.slice(2)));
                let direct = full.logits, suffix = cached.nextLogits();
                if (vocabPairs) {
                    const prior = keep(stripped.forward(x, 1, 4, true));
                    const root = keep(stripped.prefill(x.slice(0, 2), 4096));
                    const branch = keep(root.withSuffix(x.slice(2)));
                    direct = blend.pairMassLogits(prior.logits, direct, vocabPairs);
                    suffix = blend.pairMassLogits(branch.nextLogits(), suffix, vocabPairs);
                }
                return [compact(direct, full.weights), compact(suffix, cached.lastWeights)];
            } finally {
                while (owned.length > start) owned.pop().free();
            }
        });
        return {id, reads};
    } finally {
        for (const value of owned.reverse()) value.free();
    }
}

try {
    const directions = fit ? inferDirections(fit) : null;
    process.stdout.write(JSON.stringify({directions, predictions: requests.map(replay)}));
} finally {
    model.free();
}
