// Check the geometry of the public fixture, not a simulated decoder result.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';

const read = name => JSON.parse(readFileSync(new URL(name, import.meta.url)));
const primary = read('./native_paired_role_step_case.json');
const guard = read('./native_paired_role_guard_case.json');
const fixture = read('./native_causal_lm_cache_fixture.json');
const config = JSON.parse(fixture.cases.find(x => x.name === 'ordinary/plain').config);

test('the paired role fixture pins readout conditions', () => {
  assert.deepEqual(primary.readout, {
    storage: 'original_packed', accumulator: 'f32', max_cache_values: 256,
  });
  assert.deepEqual(guard.origin_role, [-0, ...primary.role.slice(1)]);
  assert.deepEqual(guard.arithmetic, ['portable_libm_exp_f64.v1', 'portable_libm_tanh_f32.v1']);
});

// No web package or native model: a missing glue file must never be reached.
test('incompatible Python results stop before loading WASM', t => {
  const dir = mkdtempSync(join(tmpdir(), 'role-readout-'));
  t.after(() => rmSync(dir, {recursive: true, force: true}));
  const runner = fileURLToPath(new URL('./run_paired_role_step.mjs', import.meta.url));
  const fixtureBytes = readFileSync(new URL('./native_causal_lm_cache_fixture.json', import.meta.url));
  const fixture_sha256 = createHash('sha256').update(fixtureBytes).digest('hex');
  const oldCase = {...primary};
  delete oldCase.readout;
  const cases = [
    [1, oldCase, {}, /emit a fresh Python result/],
    [1, {...primary, readout: {...primary.readout, max_cache_values: 257}}, {}, /emit a fresh Python result/],
  ];
  if (typeof JSON.rawJSON === 'function') {
    cases.push(
      [2, oldCase, {}, /emit a fresh Python result/],
      [2, primary, {storage: 'auto'}, /Python readout storage differs/],
      [2, primary, {storage: 'original_packed', accumulator: 'f64'}, /Python accumulator differs/],
      [2, primary, {...primary.readout, arithmetic: ['platform_exp', 'platform_tanh']},
        /requires portable arithmetic/],
      [2, primary, {...primary.readout, arithmetic: guard.arithmetic},
        /bank origin or guard fixture differs/, {...guard, origin_role: primary.role}],
      [2, primary, {...primary.readout, arithmetic: guard.arithmetic},
        /bank origin or guard fixture differs/, {...guard, origin_role: [0, ...primary.role.slice(1)]}],
    );
  }
  for (const [i, [version, spec, profile, expected, guard_case]] of cases.entries()) {
    const input = join(dir, i + '.json'), output = input + '.out';
    writeFileSync(input, JSON.stringify({
      schema: 'spiraltorch.paired_role_step_fixture.v' + version,
      client: 'python', case: spec, guard_case, profile: {fixture_sha256, ...profile},
    }), {flag: 'wx'});
    const run = spawnSync(process.execPath, [
      runner, join(dir, 'absent.js'), input, output, ...(version === 2 ? ['--banks'] : []),
    ], {timeout: 5000});
    assert.ifError(run.error);
    assert.equal(run.status, 1);
    const result = JSON.parse(readFileSync(output));
    assert.equal(result.status, 'failed');
    assert.match(result.error, expected);
  }
});

test('the guard changes context and contrast, not the route selector', () => {
  const {position, positive_id, negative_id} = primary.selector;
  for (const {prompts} of [primary, guard]) {
    assert.deepEqual(prompts.map(ids => ids[position]), [positive_id, negative_id]);
    assert.deepEqual(prompts[0].slice(1), prompts[1].slice(1));
    assert(prompts.every(ids => ids.length <= config.n_positions));
  }
  assert.notDeepEqual(guard.prompts[0], primary.prompts[0]);
  assert.equal(new Set([...guard.tokens, ...primary.tokens]).size, 4);
});

test('changing only the marker position reverses both guard signs', () => {
  const control = guard.position_control;
  const {position, positive_id, negative_id} = primary.selector;
  const markers = col => control.prompts.map(ids => ids[col]);
  assert.deepEqual(markers(position), [negative_id, positive_id]);
  assert.deepEqual(markers(control.position), [positive_id, negative_id]);
  assert(control.prompts.every(ids => ids.length <= config.n_positions));
});

function weightRow() {
  const bytes = Buffer.from(fixture.weights, 'base64');
  const start = 8 + Number(bytes.readBigUInt64LE());
  const header = JSON.parse(bytes.subarray(8, start));
  assert.notEqual(config.tie_word_embeddings, false);
  assert(!Object.keys(header).some(key => key.endsWith('lm_head.weight')));
  const embedding = header['wte.weight'];
  assert.equal(embedding.dtype, 'F32');
  assert.deepEqual(embedding.shape, [config.vocab_size, config.n_embd]);
  return (id, k) => {
    assert(Number.isInteger(id) && id >= 0 && id < config.vocab_size);
    return bytes.readFloatLE(start + embedding.data_offsets[0] + 4 * (config.n_embd * id + k));
  };
}

const row = weightRow();
const axis = ([i, j]) => Array.from({length: config.n_embd}, (_, k) => row(i, k) - row(j, k));

test('the normalized step ends at the last in-radius f32 cell of the stored gradient', () => {
  const {axis: ideal, trial, linear_gain} = guard.position_control.normalized;
  const {positive_id, negative_id} = primary.selector;
  assert(axis([positive_id, negative_id]).some(x => x !== 0));
  assert.deepEqual(ideal, axis(primary.tokens));
  const origin = guard.origin_role;
  assert.equal(trial.length, 3);
  assert(trial.every(x => x > 0 && Number.isFinite(x) && Math.fround(x) === x));
  const delta = trial.map((x, k) => x - origin[k]);
  assert(delta.every(x => Math.fround(x) === x));

  // The fixture fits a 2^-37 grid, including the f32 midpoints. Check the
  // rounding cells by integer cross products, independently of Rust's search.
  const grid = x => {
    const units = x * 2 ** 37;
    assert(Number.isSafeInteger(units), `fixture value ${x} is off the 2^-37 grid`);
    return BigInt(units);
  };
  const square = xs => xs.reduce((s, x) => s + grid(x) ** 2n, 0n);
  assert(primary.max_distance > 0);
  const budget = grid(primary.max_distance) ** 2n;
  const neighbour = (x, step) => {
    const bits = new Uint32Array(Float32Array.of(x).buffer);
    bits[0] += step;
    return new Float32Array(bits.buffer)[0];
  };
  const edge = (k, step) => grid((trial[k] + neighbour(trial[k], step)) / 2 - origin[k]);
  const g = ideal.map(Math.fround);
  // Along origin + t*g, coordinate 1 decreases through its lower midpoint
  // at t = numerator / denominator. Neither other coordinate changes there.
  const numerator = -edge(1, -1), denominator = -grid(g[1]);
  assert(numerator > 0n && denominator > 0n);
  for (const k of [0, 2]) {
    const offset = numerator * grid(g[k]);
    assert(edge(k, -1) * denominator < offset && offset < edge(k, 1) * denominator);
  }
  assert(numerator ** 2n * square(g) < budget * denominator ** 2n);
  assert(square(delta) <= budget);
  const next = [...delta];
  next[1] = neighbour(trial[1], -1) - origin[1];
  assert(square(next) > budget);

  // With the ideal f64 axis, coordinate 0 has not yet entered this cell.
  assert(numerator * grid(ideal[0]) < edge(0, -1) * -grid(ideal[1]));
  const effect = delta.reduce((sum, d, k) => sum + grid(d) * grid(ideal[k]), 0n);
  assert(linear_gain > 0 && Number.isInteger(linear_gain * 2 ** 74));
  assert.equal(effect, BigInt(linear_gain * 2 ** 74));
});

test('both unit lanes can ascend together, but a 3:1 centroid hurts the guard', () => {
  // At the normalized site, the two opposite route signs cancel the reversed
  // token order. Each pair therefore supplies two copies of its row difference.
  const a = axis(primary.tokens).map(Math.fround), b = axis(guard.tokens).map(Math.fround);
  const cosine = a.reduce((sum, x, k) => sum + x * b[k], 0) / (Math.hypot(...a) * Math.hypot(...b));
  const bisector = Math.sqrt((1 + cosine) / 2);
  assert(bisector > 0.5);
  assert(1 + 3 * cosine < 0);
});
