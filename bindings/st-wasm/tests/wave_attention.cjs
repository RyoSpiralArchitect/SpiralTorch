// python3 .../wave_attention.py | node .../wave_attention.cjs MODULE | python3 .../wave_attention.py --check
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const wasm = require(path.resolve(process.argv[2]));
const r = JSON.parse(fs.readFileSync(0, "utf8"));
const from64 = x => Buffer.from(x, "base64");
const checks = {};
function compare(name, a, b, tol = 2e-6) {
  assert.equal(a.length, b.length);
  const errors = Array.from(a, (x, i) => Math.abs(x - b[i]));
  assert(errors.every(e => e < tol), name + " max difference: " + Math.max(...errors));
  const prior = checks[name] ?? {n: 0, maxAbs: 0};
  checks[name] = { n: prior.n + errors.length, maxAbs: Math.max(prior.maxAbs, ...errors) };
}
function snapshot(w) {
  const saved = w.checkpoint();
  const data = {bytes: Buffer.from(saved.payload).toString("base64"), id: saved.id};
  saved.free();
  return data;
}

const encoding = wasm.encodeCausalPiecesJson(JSON.stringify(r.pieces), 3, -1, .55);
compare("encoding", encoding, r.encoding);
for (let i = 0; i < r.pieces.length; i++) {
  const suffix = wasm.encodeCausalSuffixJson(JSON.stringify(r.pieces), i, 3, -1, .55);
  assert.deepEqual(suffix, encoding.slice(i * 6));
}
for (const bad of [true, -1, 1.5, 2 ** 32, r.pieces.length]) {
  assert.throws(() => wasm.encodeCausalSuffixJson(JSON.stringify(r.pieces), bad, 3, -1, .55));
}
assert.throws(() => wasm.encodeCausalSuffixJson('["","x"]', 1, 1, -1, .55));
assert.equal(wasm.encodeCausalSuffixJson(JSON.stringify(Array(2049).fill("a")), 2048, 64, -1, .55).length, 128);
// At width 32 the WASM output cap, not Fourier work, is the tighter one.
const rowsAtCap = JSON.stringify(Array(4097).fill("a"));
assert.equal(wasm.encodeCausalSuffixJson(rowsAtCap, 1, 32, -1, .55).length, 262144);
assert.throws(() => wasm.encodeCausalSuffixJson(JSON.stringify(Array(4098).fill("a")), 1, 32, -1, .55));
assert.throws(() => wasm.encodeCausalSuffixJson(JSON.stringify(["a".repeat(1 << 20)]), 0, 1, -1, .55));
const tape = new wasm.Hypergrad(-1, .1, 4, 6);
tape.accumulateVjp(encoding);
assert.deepEqual(tape.gradient(), encoding);
assert(tape.applyProjected(new Float32Array(24)).some(x => x !== 0));
assert(tape.gradient().every(x => x === 0));
tape.free();
assert.throws(() => wasm.encodeCausalPiecesJson(JSON.stringify(Array(2049).fill("a")), 64, -1, .55));
assert.throws(() => wasm.encodeCausalPiecesJson('["x"]null', 1, -1, .55));

const ids = Uint32Array.from(r.ids), labels = Int32Array.from(r.labels);
const model = wasm.NativeCausalLm.fromGpt2(r.model, from64(r.weights));
const init = model.waveAttention(0, r.config);
assert.equal(init.qkvSteps, 0);
assert.deepEqual(init.coefficients, new Float32Array(6));
const zero = model.waveAttention(0, r.config, null);
assert.deepEqual(snapshot(zero), snapshot(init));
zero.free();
init.free();
const q = model.waveAttentionFromQkv(from64(r.qkv.bytes), r.qkv.id, r.config, Float32Array.from(r.coeffs));
assert.deepEqual(snapshot(q), r.initial);
const g = q.gradients(ids, 2, 5, labels, .05);
assert.deepEqual([...g.qkvShape], [12, 4]);
assert.equal(g.targetTokens, 4);
assert.equal(JSON.parse(g.contrastJson()), null);
assert.equal(g.atlasVolume, r.report.atlas_volume);
compare("loss", [g.objectiveLoss], [r.report.objective_loss]);
compare("qkv", g.qkvGradient, r.qkv_gradient);
compare("geometry", g.geometryGradient, r.geometry, 1e-7);
g.free();
const step = JSON.parse(q.stepWindowsJson(ids, 2, 5, labels, .05, .25, .001, .01));
assert.equal(step.qkv_steps, 2);
assert.equal(step.geometry_steps, 1);
compare("independentUpdate", q.logits(ids, 2, 5, false), r.logits, 1e-5);
q.free();

const restore = x => model.restoreWaveAttention(from64(x.bytes), x.id);
const prompt = ids.slice(0, 5);
const learner = restore(r.trained);
assert.throws(() => learner.prefill(Uint32Array.of(1, 2), (1 << 20) + 1));
const prefix = learner.prefill(Uint32Array.of(1, 2), 1 << 20);
assert.equal(learner.servingId, r.cache.serving);
assert.equal(prefix.servingId, learner.servingId);
assert.deepEqual([prefix.geometrySteps, prefix.qkvSteps], r.cache.steps);
assert.equal(prefix.cacheValues, r.cache.size);
assert.equal(prefix.maxCacheValues, 1 << 20);
const branch = prefix.withSuffix(prompt.slice(2));
assert.deepEqual(branch.tokenIds, prompt);
assert.deepEqual(branch.nextLogits(), learner.logits(prompt, 1, prompt.length, true));
compare("cached", branch.nextLogits(), r.cache.last);
for (const token of [true, -1, 1.5, 11, 2 ** 32, NaN]) assert.throws(() => prefix.append(token));
for (const ids of [[], [11], [2, 11]]) assert.throws(() => prefix.withSuffix(Uint32Array.from(ids)));
assert.throws(() => learner.prefill(prompt, branch.cacheValues - 1));
assert.deepEqual(prefix.tokenIds, prompt.slice(0, 2));
const old = branch.nextLogits();
branch.free();
for (const edge of r.edges) {
  const base = wasm.NativeCausalLm.fromGpt2(edge.config, from64(edge.weights));
  const test = base.waveAttention(0, r.config);
  try {
    const saved = snapshot(test);
    const attempt = () => test.stepIndexedJson(prompt, 0, 1, .5, .001, 0);
    if (edge.gap === 103) {
      // JSON carries a round-trippable f32, not necessarily its full f64 expansion.
      assert.equal(Math.fround(JSON.parse(attempt()).objective_loss), 2 ** -149);
      assert.deepEqual([test.geometrySteps, test.qkvSteps], [1, 1]);
    } else {
      assert.throws(attempt, /outside f32 range/);
      assert.deepEqual(snapshot(test), saved);
    }
  } finally {
    test.free(); base.free();
  }
}
const view = learner.probeAtlas(prompt, 10, 7);
const report = JSON.parse(view.reportJson());
const frame = JSON.parse(view.frameJson(3));
assert.equal(report.arms.length, 8);
assert.deepEqual(report.active, r.atlas.active);
assert.equal(report.geometry_steps, r.atlas.geometry_steps);
assert.equal(report.qkv_steps, r.atlas.qkv_steps);
const armScalars = x => x.arms.flatMap(a => [
  a.contrast.target_logit, a.contrast.alternative_logit,
  a.contrast.target_minus_alternative, a.target_nll, a.fisher_rao_from_zero, a.margin_from_zero,
]);
const choices = x => x.arms.map(a => [a.mask, a.target_rank, a.contrast.greedy_id]);
assert.deepEqual(choices(report), choices(r.atlas));
compare("atlas", armScalars(report), armScalars(r.atlas));
compare("contributions", report.margin_contributions, r.atlas.margin_contributions);
assert.deepEqual(frame.notes, r.frame.notes);
assert.equal(frame.timestamp, 3);
assert.equal(r.frame.timestamp, 3);
assert(!frame.notes.some(s => s.includes("target=") || s.includes("alternative=")));
const keys = f => f.metrics.map(m => [m.name, m.district]);
assert.deepEqual(keys(frame), keys(r.frame));
compare("frame", frame.metrics.map(m => m.value), r.frame.metrics.map(m => m.value));
const suffixView = prefix.probeSuffixAtlas(prompt.slice(2), 10, 7);
const localReport = JSON.parse(suffixView.reportJson());
const localFrame = JSON.parse(suffixView.frameJson(3));
assert.deepEqual(localReport.fixed_prefix, {tokens: 2, serving_id: prefix.servingId});
assert.deepEqual(localReport.fixed_prefix, r.cache.suffix.fixed_prefix);
assert.deepEqual(localReport.arms.at(-1).contrast, report.arms.at(-1).contrast);
assert.deepEqual(choices(localReport), choices(r.cache.suffix));
compare("suffixAtlas", armScalars(localReport), armScalars(r.cache.suffix));
compare("suffixContributions", localReport.margin_contributions, r.cache.suffix.margin_contributions);
assert.deepEqual(keys(localFrame), keys(r.cache.suffix_frame));
assert.deepEqual(localFrame.notes, r.cache.suffix_frame.notes);
assert(localFrame.metrics.every(m => m.district === "wave_attention_suffix"));
compare("suffixFrame", localFrame.metrics.map(m => m.value), r.cache.suffix_frame.metrics.map(m => m.value));
for (const ids of [[], [11], [3, 11]]) {
  assert.throws(() => prefix.probeSuffixAtlas(Uint32Array.from(ids), 10, 7));
}
const pair = learner.indexedGradients(prompt, 10, 7);
assert.equal(pair.rowEnds.length, 0);
assert.equal(pair.spanGeometryGradients.length, 0);
const chunks = learner.indexedPartitionGradients(prompt, 10, 7, Uint32Array.of(2, 5));
assert.deepEqual(chunks.rowEnds, Uint32Array.of(2, 5));
assert.deepEqual(chunks.geometryGradient, pair.geometryGradient);
assert.deepEqual(chunks.qkvGradient, pair.qkvGradient);
assert.equal(chunks.contrastJson(), pair.contrastJson());
assert.equal(chunks.objectiveLoss, pair.objectiveLoss);
compare("partitionGradient", chunks.spanGeometryGradients, r.partitions, 1e-7);
for (const ends of [[], [0, 5], [3, 2, 5], [2, 2, 5], [2, 3], [6], [0xffffffff]]) {
  assert.throws(() => learner.indexedPartitionGradients(prompt, 10, 7, Uint32Array.from(ends)));
}
for (const [i, [start, end]] of [[0, 2], [2, 5]].entries()) {
  const piece = learner.indexedRowGradients(prompt, 10, 7, start, end);
  try {
    assert.equal(piece.contrastJson(), pair.contrastJson());
    assert.equal(piece.objectiveLoss, pair.objectiveLoss);
    assert.deepEqual(piece.qkvGradient, pair.qkvGradient);
    assert.deepEqual(piece.geometryGradient, chunks.spanGeometryGradients.slice(6 * i, 6 * (i + 1)));
    compare("queryCredit" + i, piece.geometryGradient, r.credit[i], 1e-7);
  } finally {
    piece.free();
  }
}
chunks.free();
assert.deepEqual(JSON.parse(pair.contrastJson()), report.arms.at(-1).contrast);
compare("indexedLoss", [pair.objectiveLoss], [r.binary.objective_loss]);
compare("indexedGeometry", pair.geometryGradient, r.binary_geometry, 1e-7);
compare("indexedQkv", pair.qkvGradient, r.binary_qkv);
pair.free();
for (const bad of [false, 0, NaN, 1e-50, 1e-9]) assert.throws(() => view.frameJson(bad));
for (const [t, a] of [[7, 7], [10, 11], [true, 7], [-1, 7], [1.5, 2], [2 ** 32, 7], [1, 2 ** 32]]) {
  assert.throws(() => learner.probeAtlas(prompt, t, a));
  assert.throws(() => prefix.probeSuffixAtlas(prompt.slice(2), t, a));
  assert.throws(() => learner.indexedGradients(prompt, t, a));
  assert.throws(() => learner.stepIndexedJson(prompt, t, a, .5, .001, 0));
}
assert.throws(() => learner.stepIndexedJson(prompt, 10, 7, .5, -1e-50, 0));
assert.deepEqual(snapshot(learner), r.trained);
const binary = JSON.parse(learner.stepIndexedJson(prompt, 10, 7, 2, .001, .01));
assert.deepEqual(binary.contrast, report.arms.at(-1).contrast);
assert.deepEqual([binary.geometry_steps, binary.qkv_steps], [2, 3]);
assert.notEqual(learner.servingId, prefix.servingId);
const same = prefix.probeSuffixAtlas(prompt.slice(2), 10, 7);
assert.deepEqual(JSON.parse(same.reportJson()), localReport);
same.free();
for (const id of prompt.slice(2)) prefix.append(id);
assert.deepEqual(prefix.nextLogits(), old);
prefix.free();
assert.deepEqual(JSON.parse(view.reportJson()), report);
compare("indexedUpdate", learner.logits(ids, 2, 5, false), r.binary_logits);
const indexed = snapshot(learner);
const indexed_logits = [...learner.logits(prompt, 1, 5, true)];
view.free();
learner.free();
assert.deepEqual(JSON.parse(suffixView.reportJson()), localReport);
assert.deepEqual(JSON.parse(suffixView.frameJson(3)), localFrame);
suffixView.free();

const trained = restore(r.trained);
assert.deepEqual(snapshot(trained), r.trained);
compare("trained", trained.logits(ids, 2, 5, false), r.logits);
const original = trained.coefficients;
const detached = trained.coefficients;
detached.fill(100);
assert.deepEqual(trained.coefficients, original);
if (typeof SharedArrayBuffer !== "undefined") {
  const shared = new SharedArrayBuffer(40);
  assert.throws(() => trained.gradients(new Uint32Array(shared), 2, 5, labels, 0));
  assert.throws(() => trained.gradients(ids, 2, 5, new Int32Array(shared), 0));
}
for (const value of [-1e-50, 1e-50, 1e100]) {
  for (let i = 0; i < 3; i++) {
    const controls = [1, .01, .001];
    controls[i] = value;
    assert.throws(() => trained.stepWindowsJson(ids, 2, 5, labels, 0, ...controls));
    assert.deepEqual(snapshot(trained), r.trained);
  }
}
assert.deepEqual(trained.logits(ids.slice(0, 3), 1, 3, true), trained.logits(ids, 2, 5, false).slice(22, 33));
assert.throws(() => model.restoreWaveAttention(from64(r.initial.bytes), r.trained.id));
for (const act of [
  () => trained.logits(new Int32Array(10), 2, 5, true),
  () => trained.logits(ids, 2, 5, 1),
  () => trained.gradients(ids, 2, 5, new Int32Array(9), .05),
  () => trained.gradients(ids, 2, 5, ids, .05),
  () => trained.gradients(ids, 2, 5, undefined, .05),
  () => trained.stepWindowsJson(ids, 2, 5, undefined, 0, .5, .001, 0),
  () => trained.stepWindowsJson(ids, 2, 5, labels, 0, true, 0, 0),
  () => trained.stepWindowsJson(ids, 2, 5, labels, 0, -1, 0, 0),
]) assert.throws(act);
assert.deepEqual(snapshot(trained), r.trained);
const copy = restore(r.trained);
for (const w of [trained, copy]) w.stepWindowsJson(ids, 2, 5, null, 0, .5, .001, 0);
const state = snapshot(trained);
assert.deepEqual(snapshot(copy), state);
const logits = [...trained.logits(ids, 2, 5, false)];
const fixture = r.guarded;
const tiny = wasm.NativeCausalLm.fromGpt2(fixture.model, from64(fixture.weights));
let guarded;
const triple = ([xs, a, b]) => [Uint32Array.from(xs), a, b];
const train = triple(fixture.edit), keep = triple(fixture.control);
const scoped = tiny.waveAttention(0, fixture.config);
try {
  const attempt = (...rows) => scoped.stepGuardedIndexedJson(
    ...train, ...keep, Uint32Array.of(0), fixture.rate, 0, 0, 0, ...rows);
  const before = snapshot(scoped);
  for (const bad of [[0], [undefined, 3], [null, 3], [false, 3], [-1, 2], [0, 1.5],
                     [0, 2 ** 32], [2, 1], [1, 1], [0, 4]]) {
    assert.throws(() => scoped.indexedRowGradients(...train, ...bad));
    assert.throws(() => attempt(...bad));
  }
  assert.equal(JSON.parse(attempt(0, 1)).accepted, false);
  assert.deepEqual(snapshot(scoped), before);
  const step = JSON.parse(attempt(2, 3));
  assert.equal(step.accepted, true);
  assert.deepEqual([step.row_start, step.row_end], [2, 3]);
  compare("guardedCredit", step.geometry_gradient, fixture.scoped.step.geometry_gradient);
  compare("guardedCreditWeights", scoped.coefficients, fixture.scoped.weights);
} finally {
  scoped.free();
}
for (const item of fixture.cases) {
  const instance = tiny.waveAttention(0, fixture.config);
  try {
    const initial = snapshot(instance);
    const attempt = (selection, rate, control = keep) => instance.stepGuardedIndexedJson(
      ...train, ...control, selection, rate, 0, 0, 0);
    for (const bad of [[], [0, 0], [1, 0], [2], [0, 1, 2]]) {
      assert.throws(() => attempt(Uint32Array.from(bad), fixture.rate));
    }
    const heads = Uint32Array.from(item.step.heads);
    assert.throws(() => attempt(heads, 1e-50));
    assert.throws(() => attempt(heads, fixture.rate, [keep[0], 2 ** 32, keep[2]]));
    assert.deepEqual(snapshot(instance), initial);
    if (heads.length === 2) {
      // Independent, nonzero limits expose swapped or ignored JS arguments.
      for (const [bounds, expected] of [
        [[8, 4, .001], [false, true, false]],
        [[.1, .2, 4], [true, false, true]],
        [[.1, 4, 4], [true, true, true]],
      ]) {
        const x = JSON.parse(instance.stepGuardedIndexedJson(...train, ...keep,
          heads, fixture.rate, ...bounds));
        assert.deepEqual([x.edit_improved, x.control_margin_kept,
          x.control_distribution_kept], expected);
        assert.equal(x.accepted, false);
        assert.deepEqual(snapshot(instance), initial);
      }
    }
    const report = JSON.parse(attempt(heads, fixture.rate));
    for (const key of ["heads", "accepted", "geometry_steps", "qkv_steps", "control_logits_identical",
                       "edit_improved", "control_order_kept", "control_greedy_kept",
                       "control_distribution_kept", "control_margin_kept"]) {
      assert.deepEqual(report[key], item.step[key], key);
    }
    const metrics = x => [x.edit_gain, x.control_change, x.control_fisher_rao];
    compare("guard-" + heads.join("-"), metrics(report), metrics(item.step), 1e-5);
    compare("weights-" + heads.join("-"), instance.coefficients, item.weights);
    const scores = [train, keep].map((xs) => {
      const probe = instance.probeAtlas(...xs);
      try {
        return JSON.parse(probe.reportJson()).arms.at(-1).contrast.greedy_id;
      } finally {
        probe.free();
      }
    });
    assert.deepEqual(scores, item.scores.map(x => x[0]));
    if (report.accepted) {
      assert.deepEqual(scores, [6, 7]);
      guarded = snapshot(instance);
    } else {
      assert.deepEqual(snapshot(instance), initial);
    }
  } finally {
    instance.free();
  }
}
tiny.free();
assert(guarded);
// Exchange both independently updated checkpoints, including rejected proposals.
// Serialization is lossless; independent floating point readouts have a tolerance.
const memory = wasm.NativeCausalLm.fromGpt2(r.rows.shape, from64(r.rows.weights));
// A rejected edit leaves no trace in the coefficients. Check the proposals
// themselves against an independent enumeration, not only their outcomes.
const conditions = [];
for (const query of [3, 4]) for (const protect of ["repeat", "other"])
  for (const rate of [.01, .05, .1, .2]) for (const [start, end] of [[0, 2], [2, 3], [0, 3]])
    conditions.push([query, protect, rate, start, end]);
assert.equal(r.rows.cases.length, conditions.length);
const rows = r.rows.cases.map(({edit, control, rate, start, end, accepted, state, logits, control_logits}, i) => {
  const [query, protect] = conditions[i];
  assert.deepEqual(edit, [1, 2, query]);
  assert.deepEqual(control, protect === "repeat" ? [1, 1] : [1, 2, 7 - query]);
  assert.deepEqual([query, protect, rate, start, end], conditions[i]);
  const restored = memory.restoreWaveAttention(from64(state.bytes), state.id);
  const native = memory.waveAttention(0, r.rows.config);
  try {
    const ids = Uint32Array.from(edit);
    const guard = Uint32Array.from(control);
    assert.deepEqual(JSON.parse(restored.configJson()), JSON.parse(native.configJson()));
    assert.deepEqual(snapshot(restored), state);
    assert.deepEqual([restored.geometrySteps, restored.qkvSteps], [Number(accepted), 0]);
    compare("rowRestore", restored.logits(ids, 1, 3, true), logits);
    compare("controlRestore", restored.logits(guard, 1, guard.length, true), control_logits);
    const initial = snapshot(native);
    const report = JSON.parse(native.stepGuardedIndexedJson(ids, 6, 7, guard,
      6, 7, Uint32Array.of(0), rate, 0, 0, 0, start, end));
    assert.equal(report.accepted, accepted);
    const live = snapshot(native);
    // Symmetric histories can hide a redistribution between I and W*I
    // even when both sets of logits agree. Check the incoming state too.
    compare("rowCoefficients", restored.coefficients, native.coefficients);
    if (!accepted) {
      assert.deepEqual(live, initial);
      assert.deepEqual(state, initial);
    }
    const read = [...native.logits(ids, 1, 3, true)];
    compare("rowUpdate", read, logits);
    const protectedRead = [...native.logits(guard, 1, guard.length, true)];
    compare("controlUpdate", protectedRead, control_logits);
    return {condition: conditions[i], edit, control, accepted, state: live,
      logits: read, control_logits: protectedRead};
  } finally {
    native.free();
    restored.free();
  }
});
memory.free();
console.log(JSON.stringify({state, logits, checks, indexed, indexed_logits, guarded, rows}));
for (const x of [copy, trained, model]) x.free();
