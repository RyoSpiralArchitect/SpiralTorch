// Node, using the public web-target glue; no GPU adapter or device required.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

const glue = pathToFileURL(process.argv[2]);
const M = await import(glue);
const wasm = M.initSync({
    module: readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm'))),
});

// Reading a large host array can detach both later views into module memory.
// The nonzero projection and table cancel; neither is optional in this test.
const keys = 1 << 19;
const scores = new Float32Array(keys * 2);
scores[1] = 4;
const ptr = wasm.__wbindgen_malloc(16, 4);
let mix;
try {
    const view = new Float32Array(wasm.memory.buffer, ptr, 4);
    view.set([2, -2, -2, 2]);
    mix = new M.ProjectedQueryMixture(
        [1, 1, 1, keys, 2], scores, view.subarray(0, 2), view.subarray(2),
    );
    assert.equal(view.byteLength, 0, 'expected memory growth in a fresh instance');
    assert.equal(mix.output[0], 2);
    const seedPtr = wasm.__wbindgen_malloc(keys * 4, 4);
    try {
        const seed = new Float32Array(wasm.memory.buffer, seedPtr, keys);
        seed.fill(0);
        seed[0] = 1;
        const grad = mix.backward(seed);
        try {
            assert.deepEqual([...grad.projection], [-1, 1]);
        } finally {
            grad.free();
        }
    } finally {
        wasm.__wbindgen_free(seedPtr, keys * 4, 4);
    }
} finally {
    mix?.free();
    wasm.__wbindgen_free(ptr, 16, 4);
}

// Use nonzero offsets in the module's own buffer for both simultaneous
// views. Neither the bound map nor its loss may retain caller storage.
const fixture = name => JSON.parse(readFileSync(new URL(name, import.meta.url), 'utf8'));
const c = fixture('../../fixtures/lm_metric_encoder.json');
const f = fixture('./native_causal_lm_cache_fixture.json');
const model = M.NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64'));
const offset = wasm.__wbindgen_malloc(48, 4);
let encoder, loss;
try {
    const inputs = new Float32Array(wasm.memory.buffer, offset + 4, 11);
    inputs.set([...c.parameters, ...c.raw_gain]);
    encoder = model.metricEncoder(c.layer, c.dimension, inputs.subarray(0,8), inputs.subarray(8), c.curvature, c.radius);
    const mask = new Uint32Array(wasm.memory.buffer, offset + 8, 2);
    mask.set([3, 0]);
    const masked = encoder.withMaskedChartTokens(mask);
    try {
        new Uint32Array(wasm.memory.buffer, offset + 8, 2).fill(9);
        assert.deepEqual([...masked.maskedChartTokens], [0, 3]);
    } finally {
        masked.free();
    }
    const windows = new Uint32Array(wasm.memory.buffer, offset + 4, 5);
    const labels = new Int32Array(wasm.memory.buffer, offset + 24, 5);
    windows.set(c.windows);
    labels.set(c.labels);
    loss = encoder.lossGradients(windows, 1, 5, labels);
    const before = loss.gradients;
    new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
    assert.deepEqual([...encoder.parameters], c.parameters);
    assert.deepEqual([...encoder.rawGain], c.raw_gain);
    assert.equal(loss.targetTokens, 2);
    assert(before.some(x => x !== 0));
    assert.deepEqual(loss.gradients, before);
} finally {
    loss?.free();
    encoder?.free();
    model.free();
    wasm.__wbindgen_free(offset, 48, 4);
}
