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
