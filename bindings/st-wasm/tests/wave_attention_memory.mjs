// python3 .../wave_attention.py | node .../wave_attention_memory.mjs WEB_GLUE_JS
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const glue = pathToFileURL(process.argv[2]);
const st = await import(glue);
// Instrument only this test instance, not the shipped JS or WASM. At the second
// pin both arguments must survive detachment, before Rust copies either slice.
let afterPin;
function instantiate() {
  const module = new WebAssembly.Module(readFileSync(new URL(glue.href.replace(/\.js$/, "_bg.wasm"))));
  const pins = WebAssembly.Module.imports(module).filter(i => i.name.includes("causalLmStableIds"));
  assert.equal(pins.length, 1);
  const [{module: namespace, name}] = pins;
  const Original = WebAssembly.Instance;
  try {
    WebAssembly.Instance = new Proxy(Original, {
      construct(ctor, args) {
        const imports = args[1][namespace];
        const pin = imports[name];
        imports[name] = (...values) => {
          const result = pin(...values);
          afterPin?.();
          return result;
        };
        return Reflect.construct(ctor, args);
      },
    });
    return st.initSync({module});
  } finally {
    WebAssembly.Instance = Original;
  }
}
const wasm = instantiate();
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
    assert.throws(() => y.indexedRowGradients(shared, 10, 7, 1, 4));
    assert.throws(() => y.indexedPartitionGradients(shared, 10, 7, prompt));
    assert.throws(() => y.indexedPartitionGradients(prompt, 10, 7, shared));
    assert.throws(() => y.stepIndexedJson(shared, 10, 7, .5, .001, 0));
    assert.deepEqual(snapshot(y), r.trained);
    const inMemory = () => views(false)[0].subarray(0, 5);
    assert.throws(() => y.prefill(shared, 1 << 20));
    const resizable = new Uint32Array(new ArrayBuffer(prompt.byteLength, {maxByteLength: 64}));
    resizable.set(prompt);
    for (const get of [inMemory, () => resizable]) {
      const prefix = y.prefill(get().subarray(0, 2), 1 << 20);
      let branch;
      try {
        assert.throws(() => prefix.withSuffix(shared));
        assert.throws(() => prefix.probeSuffixAtlas(shared, 10, 7));
        const plain = prefix.probeSuffixAtlas(prompt.subarray(2), 10, 7);
        let aliased;
        try {
          aliased = prefix.probeSuffixAtlas(get().subarray(2), 10, 7);
          assert.equal(plain.reportJson(), aliased.reportJson());
        } finally {
          plain.free();
          aliased?.free();
        }
        branch = prefix.withSuffix(get().subarray(2));
        assert.deepEqual(prefix.tokenIds, prompt.subarray(0, 2));
        assert.deepEqual(branch.nextLogits(), y.logits(prompt, 1, 5, true));
      } finally {
        branch?.free();
        prefix.free();
      }
      // The fixture uses IDs 1..5. Its last two entries are also valid ends.
      assert.deepEqual(prompt.slice(3), Uint32Array.of(4, 5));
      const regular = x.indexedPartitionGradients(prompt, 10, 7, prompt.slice(3));
      let aliased;
      try {
        const same = get();
        const ends = same.subarray(3);
        let pins = 0;
        afterPin = () => {
          if (++pins !== 2) return;
          if (get === inMemory) wasm.memory.grow(1);
          else same.buffer.resize(0);
        };
        try {
          aliased = y.indexedPartitionGradients(same, 10, 7, ends);
        } finally {
          afterPin = undefined;
        }
        assert.equal(pins, 2);
        assert.equal(same.byteLength, 0);
        assert.equal(ends.byteLength, 0);
        if (get !== inMemory) {
          same.buffer.resize(prompt.byteLength);
          same.set(prompt);
        }
        assert.deepEqual(aliased.rowEnds, regular.rowEnds);
        assert.deepEqual(aliased.spanGeometryGradients, regular.spanGeometryGradients);
        assert.deepEqual(aliased.geometryGradient, regular.geometryGradient);
        assert.deepEqual(aliased.qkvGradient, regular.qkvGradient);
      } finally {
        regular.free();
        aliased?.free();
      }
      const piece = x.indexedRowGradients(prompt, 10, 7, 1, 4);
      let actualPiece;
      try {
        actualPiece = y.indexedRowGradients(get(), 10, 7, 1, 4);
        assert.deepEqual(actualPiece.geometryGradient, piece.geometryGradient);
        assert.deepEqual(actualPiece.qkvGradient, piece.qkvGradient);
      } finally {
        piece.free();
        actualPiece?.free();
      }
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
  const g = r.guarded;
  const tiny = st.NativeCausalLm.fromGpt2(g.model, bytes(g.weights));
  const left = tiny.waveAttention(0, g.config), right = tiny.waveAttention(0, g.config);
  try {
    const run = (w, xs) => w.stepGuardedIndexedJson(xs[0], 6, 7, xs[1], 7, 6, xs[2], g.rate, 0, 0, 0);
    const raw = [g.edit[0], g.control[0], [0]].map(x => Uint32Array.from(x));
    const saved = snapshot(right);
    for (let k = 0; k < raw.length; k++) {
      const bad = raw.slice();
      bad[k] = new Uint32Array(new SharedArrayBuffer(raw[k].byteLength));
      bad[k].set(raw[k]);
      assert.throws(() => run(right, bad));
      assert.deepEqual(snapshot(right), saved);
    }
    // Both prompts alias, and the head index is also the first edit ID.
    // The pair is reversed on the same input so this proposal must fail.
    const same = raw[0];
    const reference = run(left, [same, same.slice(), same.slice(0, 1)]);
    const view = new Uint32Array(wasm.memory.buffer, ptr, same.length);
    view.set(same);
    assert.equal(run(right, [view, view.subarray(), view.subarray(0, 1)]), reference);
    assert.equal(JSON.parse(reference).accepted, false);
    assert.deepEqual(snapshot(right), saved);
    const expected = run(left, raw);
    let at = ptr;
    const wrapped = raw.map(x => {
      const view = new Uint32Array(wasm.memory.buffer, at, x.length);
      view.set(x);
      at += x.byteLength;
      return view;
    });
    const report = run(right, wrapped);
    assert.equal(report, expected);
    assert.equal(JSON.parse(report).accepted, true);
    assert.deepEqual(snapshot(left), snapshot(right));
  } finally {
    left.free(); right.free(); tiny.free();
  }
} finally {
  wasm.__wbindgen_free(ptr, size, 4);
  model.free();
}
console.log("wave attention: disjoint and overlapping views match, invalid calls atomic");
