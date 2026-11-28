import assert from 'node:assert/strict';
import {existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import test from 'node:test';
import {compareNormalizedContrasts, compareRoleSiteReceipts, unpackContrastReference, validateRoleSiteReceipt} from './role_site_exchange.mjs';
import {requireRoleSiteApi} from './native_role_sites.mjs';

const spec = JSON.parse(readFileSync(new URL('./native_role_site_case.json', import.meta.url)));
const witness = JSON.parse(readFileSync(new URL('./native_normalized_role_witness.json', import.meta.url)));
// Arbitrary numbers for validator tests, never results from either client.
function sample(client = 'python') {
  const neutral = Array.from({length: spec.vocabulary}, (_, i) => i / 8);
  const sites = {};
  for (const site of ['history', 'residual', 'normalized']) {
    const z = [...neutral], [a, b] = spec.tokens.map(i => z[i]);
    sites[site] = {logits: z, gradient: {site, tokens: [...spec.tokens], logits: [a, b], margin: a-b,
      shared_gradient: [0,.015625,-.25], role_gradient: [1,-.5,.25]}};
  }
  return {schema: 'spiraltorch.role_site_exchange.v1', client,
    arithmetic: {attention_exp: 'portable_libm_exp_f64.v1', gelu_tanh: 'portable_libm_tanh_f32.v1'},
    case: structuredClone(spec),
    base_id: spec.base_id, geometry_id: spec.geometry_id,
    route: {...spec.selector, observed_id: 5, scale: -1}, neutral, sites};
}
test('counts full vocabulary, both vectors and margins; accepts small arithmetic differences', () => {
  const a = sample(), b = sample('wasm');
  b.sites.normalized.gradient.role_gradient[0] += 1e-5;
  const r = compareRoleSiteReceipts(a, b, spec);
  assert.equal(r.numbers_compared, 65);
  assert.ok(r.max_absolute_error.role_gradient > 0);
  assert.equal(r.max_absolute_error.shared_gradient, 0);
});
test('rejects a wrong snapshot, route, prompt or token order even if both clients claim it', () => {
  for (const change of [
    r => r.base_id = 'other', r => r.geometry_id = 'other', r => r.route.scale = -.999999,
    r => r.route.observed_id = 2, r => r.case.prompt.reverse(),
    r => r.sites.history.gradient.tokens.reverse(),
    r => r.sites.residual.gradient.site = 'history',
  ]) {
    const a = sample(); change(a);
    assert.throws(() => compareRoleSiteReceipts(a, {...structuredClone(a), client: 'wasm'}, spec), /role site exchange/);
  }
});
test('checks nonselected logits and shared gradients as well as the two selected logits', () => {
  for (const [key, change] of [
    [/history\.logits/, r => r.sites.history.logits[0] += .125],
    [/residual\.shared_gradient/, r => r.sites.residual.gradient.shared_gradient[0] = .00001],
    [/normalized\.role_gradient/, r => r.sites.normalized.gradient.role_gradient[2] = 0],
    [/neutral/, r => r.neutral[0] += .25],
  ]) {
    const b = sample('wasm'); change(b);
    assert.throws(() => compareRoleSiteReceipts(sample(), b, spec), key);
  }
});
test('rejects self-inconsistent logits, wrong shapes, nonfinite numbers and masquerading types', () => {
  for (const change of [
    r => delete r.sites.history, r => r.sites.history.gradient.logits.reverse(),
    r => r.sites.residual.gradient.margin += .125,
    r => r.sites.history.logits.pop(), r => r.sites.residual.gradient.shared_gradient.pop(),
    r => r.sites.normalized.gradient.role_gradient[0] = NaN,
    r => r.neutral[0] = '0', r => r.sites.history.logits[1] = 1/3,
  ]) {
    const b = sample(); change(b);
    assert.throws(() => validateRoleSiteReceipt(b, spec, 'python'), /role site exchange/);
  }
});
test('a second Python report or a different arithmetic policy cannot stand in for WASM', () => {
  assert.throws(() => compareRoleSiteReceipts(sample(), sample(), spec), /client/);
  const b = sample('wasm');
  b.arithmetic.gelu_tanh = 'platform_tanh_f32.v1';
  assert.throws(() => compareRoleSiteReceipts(sample(), b, spec), /arithmetic.gelu_tanh/);
});

function contrastSample() {
  const role_sites = sample(), [i, j] = spec.tokens;
  const arm = role_sites.sites.normalized;
  arm.logits[i] = Math.fround(arm.logits[i] + witness.predicted_margin_change);
  arm.gradient.logits = [arm.logits[i], arm.logits[j]];
  arm.gradient.margin = arm.logits[i] - arm.logits[j];
  const axis_l2 = Math.hypot(...witness.axis), displacement_l2 = Math.hypot(...spec.role);
  return {schema: 'spiraltorch.normalized_role_exchange.v1', role_sites, normalized_contrast: {
    ...structuredClone(witness), tokens: [...spec.tokens], route_scale: spec.expected_route_scale,
    axis_l2, displacement_l2, max_gain_at_same_l2: axis_l2 * displacement_l2,
  }};
}

test('the contrast gate needs a real additional method and cannot accept the old receipt', () => {
  class Legacy { roleCueLogitsAt() {} roleCueMarginGradientAtJson() {} }
  const M = {NativeCausalLmKeyedReadout: Legacy};
  requireRoleSiteApi(M);
  assert.throws(() => requireRoleSiteApi(M, true), /normalizedRoleContrastJson/);
  assert.throws(() => unpackContrastReference(sample(), spec, witness), /contrast envelope/);
  for (const change of [
    x => x.role_sites.client = 'wasm', x => x.schema = 'older',
    x => x.normalized_contrast.tokens.reverse(), x => delete x.normalized_contrast.axis_l2,
    x => x.normalized_contrast.route_scale = 0, x => x.normalized_contrast.axis[0] *= -1,
    x => x.normalized_contrast.displacement_l2 = String(x.normalized_contrast.displacement_l2),
    x => x.normalized_contrast.predicted_margin_change += 1e-10,
    x => x.normalized_contrast.max_gain_at_same_l2 = 0, x => x.role_sites = sample(),
  ]) {
    const x = contrastSample(); change(x);
    assert.throws(() => unpackContrastReference(x, spec, witness), /role site exchange/);
  }
});

test('the seven analytic values must agree even inside the per-client norm tolerance', () => {
  const a = contrastSample(), b = structuredClone(a);
  unpackContrastReference(a, spec, witness);
  assert.equal(compareNormalizedContrasts(a.normalized_contrast, b.normalized_contrast).numbers_compared, 7);
  b.normalized_contrast.axis_l2 += Number.EPSILON * b.normalized_contrast.axis_l2;
  b.normalized_contrast.max_gain_at_same_l2 = b.normalized_contrast.axis_l2 * b.normalized_contrast.displacement_l2;
  unpackContrastReference(b, spec, witness);
  assert.throws(() => compareNormalizedContrasts(a.normalized_contrast, b.normalized_contrast), /contrast parity/);
});

test('runner reserves fresh evidence, keeps the first failure and refuses invalid input before loading WASM', t => {
  const dir = mkdtempSync(join(tmpdir(), 'role-site-exchange-'));
  t.after(() => rmSync(dir, {recursive: true, force: true}));
  const input = join(dir, 'reference.json'), output = join(dir, 'result.json');
  const run = (...flags) => spawnSync(process.execPath, [
    fileURLToPath(new URL('./run_role_site_exchange.mjs', import.meta.url)),
    ...flags, join(dir, 'missing-glue.js'), input, output,
  ], {encoding: 'utf8'});
  writeFileSync(input, JSON.stringify(sample('wasm')));
  const invalid = run();
  assert.notEqual(invalid.status, 0);
  assert.match(invalid.stderr, /role site exchange: client/);
  assert.equal(existsSync(output), false);
  writeFileSync(input, JSON.stringify(sample()));
  const downgrade = run('--with-contrast');
  assert.notEqual(downgrade.status, 0);
  assert.match(downgrade.stderr, /contrast envelope/);
  assert.equal(existsSync(output), false);
  assert.notEqual(run().status, 0);
  const original = readFileSync(output, 'utf8');
  const first = JSON.parse(original);
  assert.equal(first.status, 'failed');
  assert.match(first.error, /missing-glue/);
  assert.match(first.provenance.reference_sha256, /^[a-f0-9]{64}$/);
  assert.notEqual(run().status, 0);
  assert.equal(readFileSync(output, 'utf8'), original);
});
