// Validate JavaScript ingress against the real generated WASM, not a mock ABI.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const { test } = require("node:test");
const modulePath = resolve(process.argv[2]);
const st = require(modulePath);
const U32_MAX = 2 ** 32 - 1;
const I32_MIN = -(2 ** 31);
const I32_MAX = 2 ** 31 - 1;
const invalidNumbers = [NaN, Infinity, -Infinity, -0.5, 0.5, Number.MIN_VALUE];
const nonNumbers = ["0", "1", "", false, true, [], {}, new Number(0), 0n, Symbol("index")];
const invalidU32 = [...invalidNumbers, -1, 2 ** 32, 2 ** 32 + 1, Number.MAX_SAFE_INTEGER,
  ...nonNumbers, null, undefined];
const invalidI32 = [...invalidNumbers, -100.5, 0.9, I32_MIN - 1, I32_MAX + 1,
  2 ** 32 - 100, ...nonNumbers];
const record = { rows_min: 1, rows_max: 32, cols_min: 1, cols_max: 128,
  k_min: 1, k_max: 32, wg: 64, tile_cols: 32, radix: 2, segments: 1 };

function withHandles(body) {
  const owned = [];
  const errors = [];
  const keep = value => { owned.push(value); return value; };
  try {
    body(keep);
  } catch (error) {
    errors.push(error);
  }
  for (const value of owned.reverse()) {
    try { value.free(); } catch (error) { errors.push(error); }
  }
  if (errors.length === 1) throw errors[0];
  if (errors.length > 1) throw new AggregateError(errors, "WASM test/cleanup failed");
}

test("Mellin keeps a half-subnormal endpoint through scaling and training", () => withHandles(keep => {
  const grid = keep(new st.WasmMellinLogGrid(-64, 1, Float32Array.of(2 ** -149, 0, 0, 0)));
  for (const n of invalidU32) {
    assert.throws(() => st.WasmMellinLogGrid.expDecay(0, 1, n, "rectangular", true), /Mellin length/);
    assert.throws(() => st.WasmMellinLogGrid.expDecayScaled(0, 1, n, 2, "rectangular", true), /Mellin length/);
    assert.throws(() => st.mellin_exp_decay_samples(0, 1, n), /Mellin length/);
    assert.throws(() => st.mellin_exp_decay_samples_scaled(0, 1, n, 1), /Mellin length/);
  }
  assert.equal(st.mellin_exp_decay_samples(0, 1, 2).length, 4);
  assert.equal(st.mellin_exp_decay_samples_scaled(0, 1, 2, 1).length, 4);
  for (const n of [220_000_000, 2 ** 28]) {
    assert.throws(() => st.WasmMellinLogGrid.expDecay(0, 1, n, "rectangular", true), /fit in memory/);
    assert.throws(() => st.WasmMellinLogGrid.expDecayScaled(0, 1, n, 2, "rectangular", true), /fit in memory/);
  }
  for (const side of [10000, 11000, 16384]) {
    const axis = new Float32Array(side);
    assert.throws(() => grid.planMesh(axis, axis), /fit in memory/);
    assert.throws(() => grid.evaluateMesh(axis, axis), /fit in memory/);
  }
  const rows = new Float32Array(5461), cols = new Float32Array(16385);
  assert.throws(() => st.WasmMellinEvalPlan.mesh(0, 1, rows, cols), /fit in memory/);
  assert.throws(() => grid.planMesh(rows, cols), /fit in memory/);
  // A plan alone fits the wasm32 accounting budget. The live grid
  // pushes it over; reject before touching the first (invalid) point.
  const dense = keep(new st.WasmMellinLogGrid(0, 1, new Float32Array(2 * 16384)));
  const wide = new Float32Array(8192), tall = new Float32Array(10922);
  wide[0] = NaN;
  assert.throws(() => dense.evaluateMeshMagnitude(wide, tall), /fit in memory/);
  assert.throws(() => dense.evaluateMeshLogMagnitude(wide, tall, 1), /fit in memory/);
  // Cross two full transfer blocks and a partial one with distinct components.
  const data = Float32Array.from({ length: 2050 }, (_, i) => (i % 2 ? -i : i) / 2048);
  const large = keep(new st.WasmMellinLogGrid(0, 1 / 256, data));
  assert.deepEqual(large.samples(), data);
  let constructions = 0;
  class Signal extends Float32Array {
    constructor(...args) {
      super(...args);
      this[0] *= 0.5;
      constructions++;
    }
  }
  const backing = new Float32Array(data.length + 2).fill(2);
  const x = new Signal(backing.buffer, 4, data.length);
  const before = backing.slice();
  const copy = keep(new st.WasmMellinLogGrid(0, 1 / 256, x));
  assert.equal(constructions, 1);
  assert.deepEqual(backing, before);
  assert.deepEqual(copy.samples(), before.slice(1, -1));
  assert.throws(() => grid.evaluate(new Uint32Array(2)), /Float32Array/);
  const plan = keep(grid.planVerticalLine(-2, Float32Array.of(0)));
  const many = keep(grid.planMany(Float32Array.of(-2, 0)));
  assert.deepEqual(grid.evaluatePlanWithDerivativeStable(many),
                   grid.evaluatePlanWithDerivativeStable(plan));
  assert.throws(() => grid.planMany(Float32Array.of(-2)), /interleaved/);
  const standalone = keep(st.WasmMellinEvalPlan.many(-64, 1, Float32Array.of(-2, 0)));
  assert.deepEqual(grid.evaluatePlanWithDerivativeStable(standalone),
                   grid.evaluatePlanWithDerivativeStable(many));
  assert.throws(() => st.WasmMellinEvalPlan.many(0, 1, Float32Array.of(1)), /interleaved/);
  const m = Math.fround(Math.exp(128) * 2 ** -150);
  assert.deepEqual(grid.weightedSeries(), new Float32Array(4));
  assert.equal(grid.evaluate(Float32Array.of(-2, 0))[0], m);
  const [values, slopes] = grid.evaluatePlanWithDerivativeStable(plan);
  assert.equal(values[0], m);
  assert.equal(slopes[0], -64 * m);
  assert.throws(() => grid.evaluateStable(Float32Array.of(-4, 0)), /Mellin value\[0\]/);
  const zero = keep(new st.WasmMellinLogGrid(-64, 1, new Float32Array(4)));
  const initial = grid.samples();
  const valid = keep(grid.planVerticalLine(0, new Float32Array()));
  assert.equal(grid.trainStepMatchGridPlan(valid, zero, 0.125), 0);
  const old = Float32Array.of(0);
  const moved = structuredClone(old, { transfer: [old.buffer] });
  old.values = () => { throw new Error("called a shadowed method"); };
  assert.throws(() => keep(grid.planVerticalLine(0, old)), /detached|bounds/);
  if (typeof ArrayBuffer.prototype.resize === "function") {
    const shrink = new ArrayBuffer(16, { maxByteLength: 32 });
    const stale = new Float32Array(shrink, 8, 2);
    shrink.resize(4);
    assert.throws(() => keep(grid.planMany(stale)), /detached|bounds/);
    const tracking = keep(grid.planVerticalLine(0, new Float32Array(shrink, 4)));
    assert.equal(grid.trainStepMatchGridPlan(tracking, zero, 0.125), 0);
  }
  assert.deepEqual(grid.samples(), initial);
  const fit = keep(grid.planVerticalLine(-1, moved));
  const expected = Math.fround((Math.exp(64) * 2 ** -150) ** 2);
  assert.equal(grid.trainStepMatchGridPlan(fit, zero, 2 ** -100), expected);
}));

test("Mellin update preserves the sign after cancellation across the grid", () => withHandles(keep => {
  const x = new Float32Array(2 * 129);
  const y = new Float32Array(x.length);
  const big = 2 ** 114;
  const small = 2 ** 54;
  x[3] = small;
  x[4] = big;
  x[128] = -small;
  x[252] = -big;
  x[254] = -0.5;
  y[4] = -small;
  y[128] = -1;
  y[252] = 1;
  const grid = keep(new st.WasmMellinLogGrid(0, 1, x));
  const target = keep(new st.WasmMellinLogGrid(0, 1, y));
  const plan = keep(grid.planVerticalLine(0, Float32Array.of(0)));
  // Aliasing used to leave the generated WASM handle permanently borrowed.
  const shifted = keep(new st.WasmMellinLogGrid(1, 1, x));
  const otherPlan = keep(shifted.planVerticalLine(0, Float32Array.of(0)));
  assert.equal(grid.trainStepMatchGridPlan(plan, grid, 1), 0);
  assert.throws(() => grid.trainStepMatchGridPlan(plan, grid, NaN), /learning rate/);
  assert.throws(() => grid.trainStepMatchGridPlan(otherPlan, grid, 1), /lattices/);
  assert.deepEqual(grid.samples(), x);
  assert.equal(grid.trainStepMatchGridPlan(plan, target, 0.25), small ** 2);
  assert.deepEqual(grid.samples().slice(6, 8), Float32Array.of(0.25, -0.5 * small));
  assert.deepEqual(target.samples(), y);
}));

test("stable Mellin value and slope ignore trailing zero samples", () => withHandles(keep => {
  for (const size of [3, 100]) {
    const samples = new Float32Array(2 * size);
    samples[2] = 1;
    const grid = keep(new st.WasmMellinLogGrid(0, 1, samples));
    const plan = keep(grid.planVerticalLine(1, Float32Array.of(0)));
    const expected = Float32Array.of(Math.E, 0);
    assert.deepEqual(grid.weightedSeries(), samples);
    assert.deepEqual(grid.evaluatePlanStable(plan), expected);
    assert.deepEqual(grid.evaluatePlanWithDerivativeStable(plan), [expected, expected]);
  }
}));

test("Mellin scaling distinguishes the last finite f32 from overflow", () => withHandles(keep => {
  for (const rate of [2 ** -126, 2 ** -128]) {
    const decay = keep(st.WasmMellinLogGrid.expDecayScaled(89, 1, 2, rate, "rectangular", true));
    const expected = [89, 90].reduce((sum, t) => sum + Math.exp(t - rate * Math.exp(t)), 0) / 2;
    const value = decay.evaluate(Float32Array.of(1, 0));
    assert.ok(Math.abs(value[0] / expected - 1) < 2e-7);
    assert.deepEqual(decay.evaluateStable(Float32Array.of(1, 0)), value);
  }
  const u = 2 ** 98;
  const largest = (2 ** 24 - 1) * 2 ** 104;
  const grid = keep(new st.WasmMellinLogGrid(0, 25,
    Float32Array.of(2 * u, 0, u, 0, 85_899_336 * u, 0)));
  const plan = keep(grid.planVerticalLine(0, Float32Array.of(0)));
  assert.equal(grid.evaluatePlanStable(plan)[0], largest);
  for (const [a, b, finite] of [[97_612_880, 5, true], [97_612_864, 20, false]]) {
    const samples = new Float32Array(12);
    samples[0] = 2 * a * u;
    samples[10] = 2 * b * u;
    const g = keep(new st.WasmMellinLogGrid(11, 1, samples));
    const p = keep(g.planVerticalLine(0, Float32Array.of(0)));
    if (finite) {
      assert.equal(g.evaluatePlanWithDerivativeStable(p)[1][0], largest);
    } else {
      assert.throws(() => g.evaluatePlanWithDerivativeStable(p), /Mellin derivative\[0\]/);
    }
  }
}));

test("autograd dimensions reject coercion before tensor construction", () => withHandles(keep => {
  for (const dimension of [0, 1]) {
    for (const invalid of invalidU32) {
      const shape = [1, 1];
      shape[dimension] = invalid;
      assert.throws(() => keep(new st.AutogradTensor(...shape, new Float32Array(), true)),
        /autograd (rows|cols) must be/);
    }
  }
  for (const shape of [[0, 1], [1, 0], [-0, 1], [U32_MAX, 0], [0, U32_MAX]]) {
    const tensor = keep(new st.AutogradTensor(...shape, new Float32Array(), true));
    assert.equal(tensor.rows(), shape[0] === 0 ? 0 : shape[0]);
    assert.equal(tensor.cols(), shape[1]);
  }
  const valid = keep(new st.AutogradTensor(1, 1, new Float32Array([3]), true));
  assert.deepEqual(Array.from(valid.values()), [3]);
}));

test("ignore_index rejects lossy conversions without changing gradients", () => withHandles(keep => {
  const logits = keep(new st.AutogradTensor(2, 2, new Float32Array(4), true));
  const labels = new Int32Array([0, 1]);
  keep(logits.crossEntropyWithLogits(labels)).backward();
  const expected = [-0.25, 0.25, 0.25, -0.25];
  assert.deepEqual(Array.from(logits.gradientValues()), expected);
  const summary = logits.graphSummary();
  for (const invalid of invalidI32) {
    assert.throws(() => keep(logits.crossEntropyWithLogits(labels, undefined, invalid)),
      /autograd ignore_index must be/);
    assert.deepEqual(Array.from(logits.gradientValues()), expected);
    assert.deepEqual(logits.graphSummary(), summary);
  }
  // null/undefined keep the documented default; signed sentinels remain exact.
  for (const sentinel of [undefined, null, -100, I32_MIN, I32_MAX]) {
    logits.zeroGrad();
    keep(logits.crossEntropyWithLogits(labels, undefined, sentinel)).backward();
    assert.deepEqual(Array.from(logits.gradientValues()), expected);
  }
  for (const sentinel of [I32_MIN, I32_MAX, -100, 0]) {
    logits.zeroGrad();
    keep(logits.crossEntropyWithLogits(new Int32Array([sentinel, 1]), "mean", sentinel)).backward();
    assert.deepEqual(Array.from(logits.gradientValues()), [0, 0, 0.5, -0.5]);
  }
}));

test("optimizer indices reject non-numbers as well as malformed numbers", () => withHandles(keep => {
  const parameter = keep(new st.AutogradTensor(1, 1, new Float32Array([2]), true));
  const optimizer = keep(new st.AutogradSgd(0.1));
  optimizer.addParameter(parameter);
  for (const invalid of invalidU32) {
    assert.throws(() => keep(optimizer.parameter(invalid)), /parameter index must be/);
    assert.equal(optimizer.parameterCount(), 1);
    assert.equal(keep(optimizer.parameter(0)).id(), parameter.id());
  }
  assert.equal(keep(optimizer.parameter(-0)).id(), parameter.id());
  for (const index of [1, U32_MAX]) {
    assert.throws(() => keep(optimizer.parameter(index)), /out of bounds/);
  }
}));

test("numeric transport never invokes user coercion hooks", () => withHandles(keep => {
  let coercions = 0;
  const object = { [Symbol.toPrimitive]() { coercions++; return 0; } };
  const parameter = keep(new st.AutogradTensor(1, 1, new Float32Array([2]), true));
  const optimizer = keep(new st.AutogradSgd(0.1));
  optimizer.addParameter(parameter);
  const tuner = keep(new st.WasmTuner(JSON.stringify([record])));
  assert.throws(() => keep(optimizer.parameter(object)), /parameter index must be a number/);
  assert.throws(() => tuner.removeIndex(object), /record index must be a number/);
  assert.throws(() => keep(parameter.crossEntropyWithLogits(new Int32Array([0]), undefined, object)),
    /ignore_index must be a number/);
  assert.equal(coercions, 0);
  assert.equal(tuner.len(), 1);
}));

test("tuner index mutations reject invalid input before touching records", () => withHandles(keep => {
  const tuner = keep(new st.WasmTuner(JSON.stringify([record])));
  const before = tuner.to_json();
  for (const method of ["recordAt", "removeIndex", "replaceIndex"]) {
    for (const invalid of invalidU32) {
      assert.throws(() => tuner[method](invalid, { ...record, wg: 128 }), /record index must be/);
      assert.equal(tuner.to_json(), before);
    }
  }
  let recordReads = 0;
  const unreadRecord = { get cols_min() { recordReads++; return 1; } };
  assert.throws(() => tuner.replaceIndex(NaN, unreadRecord), /record index must be/);
  assert.equal(recordReads, 0, "invalid indices must fail before record deserialization");
  assert.equal(tuner.to_json(), before);
  for (const index of [1, U32_MAX]) {
    assert.equal(tuner.recordAt(index), undefined);
    assert.equal(tuner.removeIndex(index), undefined);
    assert.equal(tuner.replaceIndex(index, record), false);
    assert.equal(tuner.to_json(), before);
  }
  assert.equal(tuner.recordAt(-0).wg, 64);
  assert.equal(tuner.replaceIndex(0, { ...record, wg: 128 }), true);
  assert.equal(tuner.removeIndex(0).wg, 128);
  assert.equal(tuner.len(), 0);
}));

const workloadMethods = ["findRecord", "removeRecord", "choose", "planFft", "planFftJson",
  "planFftObject", "planFftWithFallback", "planFftWithFallbackJson", "planFftWithFallbackObject",
  "planFftResolution", "planFftResolutionJson", "planFftResolutionObject", "planFftReport"];

test("every tuner workload route validates all three dimensions", () => withHandles(keep => {
  const tuner = keep(new st.WasmTuner(JSON.stringify([record])));
  const before = tuner.to_json();
  for (const method of [...workloadMethods, "baseChoice"]) {
    for (const dimension of [0, 1, 2]) {
      for (const invalid of invalidU32) {
        const shape = [2, 64, 4, false];
        shape[dimension] = invalid;
        assert.throws(() => {
          const result = method === "baseChoice" ? st.baseChoice(...shape) : tuner[method](...shape);
          if (result && typeof result.free === "function") keep(result);
        }, /tuner (rows|cols|k) must be/);
        assert.equal(tuner.to_json(), before);
      }
    }
  }
}));

test("valid workload wrappers retain matching and fallback behavior", () => withHandles(keep => {
  const tuner = keep(new st.WasmTuner(JSON.stringify([record])));
  const args = [2, 64, 4, false];
  for (const method of workloadMethods.filter(name => name !== "removeRecord")) {
    const result = tuner[method](...args);
    assert.notEqual(result, undefined, method);
    if (result && typeof result.free === "function") keep(result);
  }
  const plan = keep(tuner.planFft(...args));
  assert.deepEqual(JSON.parse(tuner.planFftJson(...args)), JSON.parse(plan.toJson()));
  assert.deepEqual(tuner.planFftObject(...args), plan.toObject());
  const fallback = keep(tuner.planFftWithFallback(...args));
  assert.deepEqual(JSON.parse(tuner.planFftWithFallbackJson(...args)), JSON.parse(fallback.toJson()));
  assert.deepEqual(tuner.planFftWithFallbackObject(...args), fallback.toObject());
  assert.deepEqual(tuner.planFftResolutionObject(...args), tuner.planFftReport(...args));
  for (const args of [[0, 0, 0, false], [U32_MAX, U32_MAX, U32_MAX, true]]) {
    assert.equal(tuner.findRecord(...args), undefined);
    assert.equal(tuner.removeRecord(...args), undefined);
    assert.equal(tuner.choose(...args), undefined);
    assert.equal(tuner.planFft(...args), undefined);
    assert.equal(tuner.planFftJson(...args), undefined);
    assert.equal(tuner.planFftObject(...args), undefined);
    assert.equal(typeof st.baseChoice(...args), "object");
  }
  assert.equal(tuner.removeRecord(...args).wg, 64);
  assert.equal(tuner.len(), 0);
  const originalNow = Date.now;
  let clockReads = 0;
  Date.now = () => { clockReads++; return 1_700_000_000_000; };
  try {
    const defaultPlan = keep(tuner.planFftWithFallback(...args));
    assert.equal(typeof defaultPlan.toObject(), "object");
    assert.ok(clockReads > 0, "shared heuristic telemetry must use the JS host clock");
  } finally {
    Date.now = originalNow;
  }
}));

test("generated TypeScript retains numeric and optional parameter types", () => {
  const declarations = readFileSync(modulePath.replace(/\.js$/, ".d.ts"), "utf8");
  assert.match(declarations, /constructor\(rows: number, cols: number, values: Float32Array, requires_grad: boolean\)/);
  assert.match(declarations, /ignore_index\?: number \| null, label_smoothing\?: number \| null/);
  assert.match(declarations, /parameter\(index: number\)/);
  for (const method of ["expDecay", "expDecayScaled", "mellin_exp_decay_samples", "mellin_exp_decay_samples_scaled"]) {
    assert.match(declarations, new RegExp(`${method}\\(log_start: number, log_step: number, len: number[,)]`));
  }
  for (const method of ["recordAt", "removeIndex", "replaceIndex"]) {
    assert.match(declarations, new RegExp(`${method}\\(index: number[,)]`));
  }
  for (const method of [...workloadMethods, "baseChoice"]) {
    assert.match(declarations, new RegExp(`${method}\\(rows: number, cols: number, k: number, subgroup: boolean\\)`));
  }
});
