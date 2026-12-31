// python3 .../wave_attention.py | node .../wave_attention_memory.mjs WEB_GLUE_JS
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const glue = pathToFileURL(process.argv[2]);
const st = await import(glue);
const wasm = st.initSync({
  module: readFileSync(new URL(glue.href.replace(/\.js$/, "_bg.wasm"))),
});
const r = JSON.parse(readFileSync(0, "utf8"));
const bytes = s => Buffer.from(s, "base64");
const model = st.NativeCausalLm.fromGpt2(r.model, bytes(r.weights));
const ids = Uint32Array.from(r.ids), labels = Int32Array.from(r.labels);
const restore = () => model.restoreWaveAttention(bytes(r.trained.bytes), r.trained.id);
const step = (q, x, y) => q.stepWindowsJson(x, 2, 5, y, .05, .25, .001, .01);
function snapshot(q) {
  const state = q.checkpoint();
  try {
    return {bytes: Buffer.from(state.payload).toString("base64"), id: state.id};
  } finally {
    state.free();
  }
}

const size = ids.byteLength + labels.byteLength + 8;
const ptr = wasm.__wbindgen_malloc(size, 4);
function views(overlap) {
  // Always re-read memory.buffer after calls that may grow module memory.
  const x = new Uint32Array(wasm.memory.buffer, ptr + 4, ids.length);
  const y = new Int32Array(wasm.memory.buffer, ptr + 4 + (overlap ? 0 : ids.byteLength), ids.length);
  x.set(ids);
  if (!overlap) y.set(labels);
  return [x, y];
}
try {
  for (const overlap of [false, true]) {
    const a = restore(), b = restore();
    try {
      const bad = views(overlap);
      bad[1][2] = -101;
      assert.throws(() => step(b, ...bad));
      assert.deepEqual(snapshot(b), r.trained);
      const ref = step(a, ids, overlap ? Int32Array.from(ids) : labels);
      assert.equal(step(b, ...views(overlap)), ref);
      assert.deepEqual(snapshot(b), snapshot(a));
    } finally {
      a.free();
      b.free();
    }
  }
  const prompt = ids.slice(0, 5);
  const x = restore(), y = restore();
  try {
    const shared = new Uint32Array(new SharedArrayBuffer(prompt.byteLength));
    shared.set(prompt);
    assert.throws(() => y.probeAtlas(shared, 10, 7));
    assert.throws(() => y.indexedGradients(shared, 10, 7));
    assert.throws(() => y.stepIndexedJson(shared, 10, 7, .5, .001, 0));
    assert.deepEqual(snapshot(y), r.trained);
    const inMemory = () => views(false)[0].subarray(0, 5);
    const resizable = new Uint32Array(new ArrayBuffer(prompt.byteLength, {maxByteLength: 64}));
    resizable.set(prompt);
    for (const get of [inMemory, () => resizable]) {
      const expected = x.probeAtlas(prompt, 10, 7), actual = y.probeAtlas(get(), 10, 7);
      const a = x.indexedGradients(prompt, 10, 7), b = y.indexedGradients(get(), 10, 7);
      try {
        assert.equal(actual.reportJson(), expected.reportJson());
        assert.deepEqual(b.geometryGradient, a.geometryGradient);
        assert.deepEqual(b.qkvGradient, a.qkvGradient);
      } finally {
        expected.free(); actual.free(); a.free(); b.free();
      }
      assert.equal(y.stepIndexedJson(get(), 10, 7, .5, 0, 0),
                   x.stepIndexedJson(prompt, 10, 7, .5, 0, 0));
      assert.deepEqual(snapshot(y), snapshot(x));
    }
  } finally {
    x.free(); y.free();
  }
} finally {
  wasm.__wbindgen_free(ptr, size, 4);
  model.free();
}
console.log("wave attention: disjoint and overlapping views match, invalid calls atomic");
