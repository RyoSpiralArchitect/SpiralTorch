// Run in Node with a fresh --target web package built with the nn feature.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const glue = pathToFileURL(resolve(process.argv[2]));
const M = await import(glue);
const wasm = await M.default({
    module_or_path: readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm'))),
});
const ptr = wasm.__wbindgen_malloc(7 * 4, 4);
const view = new Float32Array(wasm.memory.buffer, ptr, 7);
view.set([0.5, 0, 0, 0, 0, 0.25, -0.25]);
const coords = new Float32Array(2 * 262144);
coords[0] = 0.5;
let mix;
try {
    mix = M.ProjectedQueryMixture.from_metric_pair(
        [1, 1, 2, 262144], coords, view.subarray(0, 1), -1,
        view.subarray(1, 5), view.subarray(5),
    );
    assert.equal(view.byteLength, 0, 'expected memory growth during this fresh-instance test');
    const control = M.ProjectedQueryMixture.from_metric_pair(
        [1, 1, 2, 1], Float32Array.of(0.5, 0), Float32Array.of(0.5),
        -1, new Float32Array(4), Float32Array.of(0.25, -0.25),
    );
    try {
        assert.deepEqual(mix.output, control.output);
        assert.deepEqual(mix.weights, control.weights);
    } finally {
        control.free();
    }
} finally {
    mix?.free();
    wasm.__wbindgen_free(ptr, 7 * 4, 4);
}

// Grow a fresh instance while consuming *three* views into its own memory.
const N = await import(glue.href + '?suffix');
const instance = await N.default({
    module_or_path: readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm'))),
});
const fixture = JSON.parse(readFileSync(new URL('./native_causal_lm_cache_fixture.json', import.meta.url)));
const lm = N.NativeCausalLm.fromGpt2(fixture.cases[0].config, Buffer.from(fixture.weights, 'base64'));
const d = 262144;
const prefix = N.ProjectedQueryMixture.from_metric_pair(
    [1,3,1,d], new Float32Array(d), Float32Array.of(0,0,0), -1, new Float32Array(6),
);
const root = lm.routerPrefill(0, prefix, Uint32Array.of(1), 1 << 20);
prefix.free();
lm.free();
const bytes = 4 * (d + 7);
const address = instance.__wbindgen_malloc(bytes, 4);
let child, reference;
try {
    const buffer = instance.memory.buffer;
    const ids = new Uint32Array(buffer, address, 1);
    const x = new Float32Array(buffer, address + 4, d);
    const projection = new Float32Array(buffer, address + 4 + 4*d, 6);
    ids[0] = 2;
    x.fill(0);
    x[d-1] = 0.625;
    projection.set([1,0,-1,0,0,1]);
    const host = [ids.slice(), x.slice(), projection.slice()];
    child = root.withMetricSuffix(ids, x, projection);
    assert.equal(buffer.byteLength, 0, 'expected memory growth during cached routing');
    reference = root.withMetricSuffix(...host);
    assert.deepEqual(child.lastWeights, reference.lastWeights);
    assert.deepEqual(child.nextLogits(), reference.nextLogits());
} finally {
    child?.free();
    reference?.free();
    root.free();
    instance.__wbindgen_free(address, bytes, 4);
}

// Copying the first input must not detach the second before it is read.
const S = await import(glue.href + '?switch');
const sw = await S.default({
    module_or_path: readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm'))),
});
const c = JSON.parse(readFileSync(new URL('../../fixtures/query_geometry.json', import.meta.url)));
const model = S.NativeCausalLm.fromGpt2(fixture.cases[0].config, Buffer.from(fixture.weights, 'base64'));
const gate = model.queryGeometry(c.layer, Float32Array.from(c.parameters),
    c.curvature, c.radius, c.raw_gain, c.decay);
const blend = gate.blend(gate, gate, new Float32Array(18));
const batch = 32768, count = 11 * batch;
const start = sw.__wbindgen_malloc(count * 4, 4);
try {
    const candidate = new Float32Array(sw.memory.buffer, start, count);
    candidate.fill(0);
    const baseline = new Float32Array(count);
    assert.deepEqual(blend.switchGateLogits(batch, baseline, candidate, 0), baseline);
    assert.equal(candidate.byteLength, 0, 'expected memory growth during switch selection');
} finally {
    sw.__wbindgen_free(start, count * 4, 4);
    blend.free();
    gate.free();
    model.free();
}

// Leave less than one 256-row source vector of free memory. The readout has no
// boundary, so the *same* domain error as for host views must survive growth.
async function directionGrowth(label, invoke) {
    const D = await import(glue.href + '?' + label);
    const raw = await D.default({
        module_or_path: readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm'))),
    });
    const owned = [], blocks = [];
    const keep = handle => { owned.push(handle); return handle; };
    const storage = raw.__wbindgen_malloc(13 * 4, 4);
    try {
        const lm = keep(D.NativeCausalLm.fromGpt2(fixture.cases[0].config, Buffer.from(fixture.weights, 'base64')));
        const g = keep(lm.queryGeometry(c.layer, Float32Array.from(c.parameters),
            c.curvature, c.radius, c.raw_gain, c.decay));
        const axis = keep(keep(g.blend(g, g, new Float32Array(18))).withQueryAxis(0));
        const pairs = Uint32Array.of(0,1,2,3);
        const ids = Uint32Array.of(2,1,0,3,2,6,0,3);
        const fitted = axis.fitMatchedBindingAttention(ids, 2, 4, Uint32Array.of(0,2), pairs, 1);
        const readout = keep(axis.calibrateBindingReadout(
            Uint32Array.of(3,1,0,2,3,6,0,2), 2, 4, Uint32Array.of(0,2), pairs, 1, fitted));
        const sources = Uint32Array.from({length: 5 * 256}, (_, i) => [1,2,7,3,8][i % 5]);
        const host = Uint32Array.of(...ids, 0,6, 1,4,5);
        const run = view => invoke(readout, sources, view.subarray(0,8), view.subarray(8,10), view.subarray(10));
        assert.throws(() => run(host), /requires a fitted boundary/);
        while (blocks.length < 1024) {
            const block = raw.__wbindgen_malloc(2048, 4);
            blocks.push(block);
            if (raw.memory.buffer.byteLength - block - 2048 < 3072) break;
        }
        const view = new Uint32Array(raw.memory.buffer, storage, host.length);
        view.set(host);
        assert.throws(() => run(view), /requires a fitted boundary/);
        assert.equal(view.byteLength, 0, 'expected memory growth during ' + label);
    } finally {
        for (const block of blocks.reverse()) raw.__wbindgen_free(block, 2048, 4);
        raw.__wbindgen_free(storage, 13 * 4, 4);
        for (const h of owned.reverse()) h.free();
    }
}
await directionGrowth('resolve', (r, s, ids, y, contrast) => r.resolveRecordDirections(s, contrast));
await directionGrowth('calibrate', (r, s, ids, y, contrast) =>
    r.calibrateNearbyRecordDirection(ids, 2, 4, y, 2, s, contrast, 0));
