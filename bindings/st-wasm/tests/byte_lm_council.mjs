// The same host-only checks run against nn and webgpu package exports.
import {assert, rejects} from './byte_lm_boundaries.mjs';

function same(left, right) {
  return left.length === right.length && left.every((b, i) => b === right[i]);
}

export async function councilChecks(M, gpu) {
  if (gpu) {
    for (const name of ['generateWithCouncil', 'nextByteLogits']) {
      assert(typeof M.ResidentByteInference.prototype[name] === 'function', 'missing ' + name);
      assert(!(name in M.ResidentByteServing.prototype), 'unadmitted serving control ' + name);
    }
  }
  const C = M.ByteCouncil;
  const council = new C();
  const window = Uint8Array.of(0, 255, 0);
  const logits = new Float32Array(256).fill(-20);
  logits[0] = logits[255] = 0;
  try {
    const initial = council.toBytes();
    assert(initial.length === 1429 && council.observations === 0, 'unexpected byte council v1 layout');
    const config = JSON.parse(council.configJson());
    const flags = ['roundtable', 'golden', 'desire', 'topos', 'blackcat'];
    assert(flags.every(k => config[k] === true), 'disabled default mechanism');
    const vote = JSON.parse(council.predictJson(window, logits));
    assert(vote.raw_byte === 0 && vote.selected_byte === 255 && vote.logits.length === 256,
      'suffix did not resolve the tie');
    assert(same(initial, council.toBytes()), 'prediction trained the adapter');
    const metrics = JSON.parse(council.observeJson(window, logits, 255));
    assert(metrics.observations === 1 && metrics.selected_byte === vote.selected_byte
      && metrics.raw_byte === vote.raw_byte && council.observations === 1, 'wrong observation');
    const checkpoint = council.toBytes();
    assert(!same(initial, checkpoint), 'missing update');
    const restored = C.fromBytes(checkpoint);
    try {
      assert(same(restored.toBytes(), checkpoint), 'checkpoint bytes changed');
      assert(restored.observeJson(window, logits, 0) === council.observeJson(window, logits, 0),
        'resumed observation mismatch');
      assert(same(restored.toBytes(), council.toBytes()), 'resumed state mismatch');
    } finally { restored.free(); }
    const linear = C.fromConfigJson(JSON.stringify(Object.fromEntries(flags.map(k => [k, false]))));
    try {
      assert(Object.values(JSON.parse(linear.configJson())).every(x => x === false), 'flag coercion');
      assert(linear.observations === 0, 'shared state across adapters');
      const probe = Uint8Array.of(8, 9, 0, 7, 9);
      const scores = new Float32Array(256).fill(-1000);
      scores.set([-0.25, 0]);
      linear.observeJson(probe, scores, 1);
      scores.set([0, 0, -20, -20]);
      linear.observeJson(Uint8Array.of(8, 9, 0, 8, 9, 1, 8, 9, 2, 7, 9), scores, 0);
      const shared = JSON.parse(linear.predictJson(probe, scores));
      assert(shared.selected_byte === 0 && shared.logits[0] > 0, 'shared gate gradient reversed');
    } finally { linear.free(); }
    for (const raw of ['{}', JSON.stringify(flags.map(() => true)),
      JSON.stringify({...config, golden: 1}), JSON.stringify({...config, extra: true}),
      ' '.repeat(256) + council.configJson(), {toString: () => council.configJson()}]) {
      await rejects(() => C.fromConfigJson(raw), 'invalid config');
    }
    const stable = council.toBytes();
    checkpoint[100] ^= 1;
    const fake = Object.defineProperty(new Uint8Array(513), 'length', {value: 1});
    for (const data of [checkpoint, stable.subarray(1), [...stable], new Uint8Array(1430)]) {
      await rejects(() => C.fromBytes(data), 'invalid checkpoint');
    }
    for (const target of [true, null, 0.1, -1, 256, '0', NaN, 2 ** 32, new Number(1)]) {
      await rejects(() => council.observeJson(window, logits, target), 'invalid target');
    }
    for (const row of [fake, new Uint8Array(), new Uint8ClampedArray(3), [...window]]) {
      await rejects(() => council.observeJson(row, logits, 0), 'invalid window');
    }
    for (const values of [new Float64Array(256), logits.subarray(1), new Float32Array(257),
      logits.slice().fill(NaN, 255), logits.slice().fill(Infinity, 255), [...logits]]) {
      await rejects(() => council.observeJson(window, values, 0), 'invalid logits');
    }
    class ShadowScores extends Float32Array {
      get length() { return 256; }
      get buffer() { throw Error('shadowed buffer getter invoked'); }
      get [Symbol.toStringTag]() { return 'Uint8Array'; }
    }
    const offset = new ShadowScores(new ArrayBuffer(1040), 8, 256);
    offset.set(logits);
    const expected = council.predictJson(window, logits);
    assert(council.predictJson(window, offset) === expected, 'offset subclass changed scores');
    await rejects(() => council.observeJson(window, new ShadowScores(257), 0),
      'shadowed score length', /RangeError/);
    const detached = logits.slice();
    structuredClone(detached.buffer, {transfer: [detached.buffer]});
    await rejects(() => council.observeJson(window, detached, 0), 'detached scores');
    if (typeof SharedArrayBuffer !== 'undefined') {
      await rejects(() => council.observeJson(window, new ShadowScores(new SharedArrayBuffer(1024)), 0),
        'shadowed shared scores', /TypeError/);
      await rejects(() => council.observeJson(new Uint8Array(new SharedArrayBuffer(1)), logits, 0),
        'shared window');
      await rejects(() => council.observeJson(window, new Float32Array(new SharedArrayBuffer(1024)), 0),
        'shared scores');
      await rejects(() => C.fromBytes(new Uint8Array(new SharedArrayBuffer(stable.length))),
        'shared checkpoint', /TypeError/);
    }
    council.predictJson(new Uint8Array(512), logits);
    assert(same(stable, council.toBytes()), 'invalid row changed the adapter');
    return 'byte council: frozen prediction, atomic observation, resume and input bounds';
  } finally { council.free(); }
}

// These pins identify the public synthetic standalone models only. They are
// independent of any trained checkpoint supplied to the main browser phase.
const pins = {
  small: 'sha256:4ee06abd0851c54a3644efc23c5f4cfd38d30979129f757d6adcd1111d488d57',
  over_limit: 'sha256:195bdb4ec1916c510db8c00b7ce5c35b584f7525f25c0bd472256b102dd5411e',
};

export function councilArtifact(M, fixtures, key) {
  const item = fixtures[key];
  assert(item.artifact_id === pins[key], 'wrong synthetic council artifact');
  return M.ByteCorpusModelArtifact.fromJson(item.artifact_json, pins[key]);
}

// The first head weight reads token x from [x, -x] after layer norm. All
// residual branches are zero. Different signs AND magnitudes identify every
// (batch, time) cell, even if both generation paths select the same wrong row.
export function checkCouncilRows(logits, scores) {
  const tokens = [-1, 1 / 512, 1, -1 / 512];
  assert(logits.length === 4 * 256 && logits.every(Number.isFinite), 'bad full forward');
  for (const [i, x] of tokens.entries()) {
    const expected = x / Math.sqrt(x * x + 1e-5);
    assert(Math.abs(logits[i * 256] - expected) < 1e-4, 'wrong full forward cell');
  }
  assert(scores instanceof Float32Array && scores.length === 512, 'wrong score shape');
  for (let i = 0; i < scores.length; i++) {
    const last = i < 256 ? 256 : 768;
    assert(Object.is(scores[i], Math.fround(logits[last + i % 256])), 'wrong last-step logit');
  }
}

export const ownerFlags = Object.freeze({
  roundtable: true, golden: false, desire: true, topos: true, blackcat: true,
});

export function labelledCouncil(M) {
  const council = M.ByteCouncil.fromConfigJson(JSON.stringify(ownerFlags));
  council.observeJson(Uint8Array.of(0, 1, 0), new Float32Array(256), 1);
  assert(council.observations === 1, 'missing labelled observation');
  return council;
}

export async function councilOwnerChecks(M, fixtures) {
  for (const key of Object.keys(pins)) {
    const artifact = councilArtifact(M, fixtures, key);
    try {
      assert(artifact.artifactId === pins[key] && artifact.caseName === 'synthetic',
        'synthetic model changed');
    } finally { artifact.free(); }
  }
  const full = new Float32Array(1024);
  full[0] = -0.999995; full[256] = 0.525484; full[512] = 0.999995; full[768] = -0.525484;
  const last = new Float32Array([...full.slice(256, 512), ...full.slice(768)]);
  checkCouncilRows(full, last);
  const council = labelledCouncil(M);
  try {
    const row = JSON.parse(council.predictJson(Uint8Array.of(1, 3), last.subarray(256)));
    assert(row.raw_byte === 1 && row.selected_byte === 2, 'missing corrected decision');
  } finally { council.free(); }
  for (const index of [0, 255, 256, 511]) {
    const changed = last.slice();
    changed[index] = index % 256 === 0 ? -changed[index] : -0;
    await rejects(() => checkCouncilRows(full, changed), 'wrong row or bit', /wrong last-step/);
  }
  await rejects(() => checkCouncilRows(new Float32Array(1024), last), 'flat fixture', /wrong full/);
  return 'byte council: synthetic artifacts and independent last-step oracle';
}
