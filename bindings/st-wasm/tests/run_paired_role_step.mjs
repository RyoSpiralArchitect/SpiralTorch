// Run the same public fixture against two actual bindings at one frozen role radius.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {closeSync, openSync, readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const includeBanks = process.argv.length === 6 && process.argv[5] === '--banks';
if (process.argv.length !== 5 && !includeBanks)
  throw Error('Usage: node run_paired_role_step.mjs GLUE.js PYTHON.json NEW-RESULT.json [--banks]');
if (includeBanks && typeof JSON.rawJSON !== 'function')
  throw Error('--banks needs JSON.rawJSON to preserve signed zero');
const [js, reference, output] = process.argv.slice(2);
const sha = x => createHash('sha256').update(x).digest('hex');
function checkPositionAxes(pairs, spec, expected, shared, origin) {
  const [i, j] = spec.tokens;
  const delta = Float32Array.from(expected.trial, (x, k) => x - origin[k]);
  for (const [a, b, sign] of pairs) {
    const axis = expected.axis.map(x => sign * x);
    for (const [view, first, second, scale] of [[a, i, j, sign], [b, j, i, -sign]]) {
      const contrast = JSON.parse(view.normalizedRoleContrastJson(delta, first, second));
      assert.equal(contrast.route_scale, scale);
      assert.deepEqual(contrast.axis, axis);
      assert.equal(contrast.predicted_margin_change, sign * expected.linear_gain);
      const actual = JSON.parse(view.roleCueMarginGradientAtJson(
        shared, origin, first, second, spec.gain, 'normalized',
      ));
      assert.deepEqual(actual.role_gradient, axis.map(Math.fround));
    }
  }
}

const read = file => readFileSync(new URL(file, import.meta.url));
const spec = JSON.parse(read('./native_paired_role_step_case.json'));
const guardCase = includeBanks ? JSON.parse(read('./native_paired_role_guard_case.json')) : undefined;
const fixtureBytes = read('./native_causal_lm_cache_fixture.json');
const schema = includeBanks ? 'spiraltorch.paired_role_step_fixture.v2' : 'spiraltorch.paired_role_step_fixture.v1';
const fd = openSync(output, 'wx');
const close = [];
const keep = x => (close.push(x), x);
try {
  const pythonBytes = readFileSync(reference);
  const py = JSON.parse(pythonBytes);
  assert.equal(py.schema, schema);
  assert.equal(py.client, 'python');
  assert.deepEqual(py.case, spec, 'paired role case or readout differs; emit a fresh Python result');
  assert.equal(py.profile.fixture_sha256, sha(fixtureBytes));
  if (includeBanks) {
    assert.equal(py.profile.storage, spec.readout.storage, 'Python readout storage differs');
    assert.equal(py.profile.accumulator, spec.readout.accumulator, 'Python accumulator differs');
    assert.deepEqual(py.profile.arithmetic, guardCase.arithmetic, 'Python bank comparison requires portable arithmetic');
    assert.deepEqual(py.guard_case, guardCase, 'bank origin or guard fixture differs; emit a fresh Python result');
    assert.deepEqual(Object.keys(py.banks).sort(), [
      'accepted', 'balanced', 'fixed_guard', 'fixed_joint', 'joint', 'maximin', 'opposed',
      'protected', 'repeated_joint', 'repeated_refused', 'repeated_veto',
      'routed_guard', 'routed_joint', 'skew', 'stationary', 'veto',
    ], 'paired role bank coverage differs; emit a fresh Python result');
  }
  const glue = pathToFileURL(resolve(js));
  const M = await import(glue);
  const binary = readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm')));
  await M.default({module_or_path: binary});
  const fixture = JSON.parse(fixtureBytes);
  const {config} = fixture.cases.find(x => x.name === 'ordinary/plain');
  const base = keep(M.NativeCausalLm.fromGpt2(config, Uint8Array.from(atob(fixture.weights), c => c.charCodeAt(0))));
  const routed = keep(base.withKeyedDampedPrefixTransport(spec.site,
    '{"rotation":"quarter_turn","retention":0.75,"learnable_retention":false}'));
  const m = keep(routed.withForwardReadoutStorage(spec.readout.storage));
  assert.equal(m.forwardReadoutStorage, spec.readout.storage);
  assert.equal(m.readoutAccumulator, spec.readout.accumulator);
  const profile = {
    arithmetic: [m.hostAttentionExp, m.hostGeluTanh],
    base_id: m.baseModelIdentity,
    geometry_id: keep(m.geometryArtifact()).artifactId,
    fixture_sha256: sha(fixtureBytes),
  };
  if (includeBanks) {
    assert.deepEqual(profile.arithmetic, guardCase.arithmetic, 'WASM bank comparison requires portable arithmetic');
    profile.storage = m.forwardReadoutStorage;
    profile.accumulator = m.readoutAccumulator;
  }
  assert.deepEqual(profile, py.profile);
  const {position, positive_id, negative_id} = spec.selector;
  const prepare = (ids, pos = position) => m.prepareTokenRoutedReadout(
    spec.site, Uint32Array.from(ids), spec.readout.max_cache_values, pos, positive_id, negative_id);
  const [a, b] = spec.prompts.map(ids => keep(prepare(ids)));
  const shared = Float32Array.from(spec.shared), role = Float32Array.from(spec.role);
  const [first, second] = spec.tokens, cap = spec.max_distance, gain = spec.gain;
  const sites = {}, matched_distances = {};
  const logits = (v, site) => {
    const [x, y] = [a, b].map(r => r.roleCueLogitsAt(shared, v, gain, site));
    return [[x[first], x[second]], [y[second], y[first]]];
  };
  for (const site of ['history', 'residual', 'normalized']) {
    const before = logits(role, site), reports = {};
    for (const direction of ['common', 'weakest', 'raw_maximin']) {
      const p = JSON.parse(a.proposePairedRoleStepJson(b, shared, role, first, second, gain, site, cap, direction));
      assert.deepEqual(p.before_logits, before);
      assert(p.trial_distance >= 0 && p.trial_distance <= cap);
      if (p.status === 'accepted') {
        assert.deepEqual(logits(Float32Array.from(p.next_role), site), p.trial_logits);
      } else {
        assert.deepEqual(p.next_role, Array.from(role));
      }
      assert.deepEqual(p, py.sites[site][direction]);
      reports[direction] = p;
    }
    const lengths = Object.values(reports).map(report => report.trial_distance);
    matched_distances[site] = lengths.every(x => x > 0) &&
      Math.max(...lengths) - Math.min(...lengths) <= cap * spec.distance_match_relative;
    sites[site] = reports;
  }
  assert.equal(matched_distances.normalized, true, 'normalized policies must exercise a matched nonzero trial');
  // A matching older Python report alone cannot exclude a shared direction alias.
  assert.equal(matched_distances.residual, true, 'residual policies must exercise a matched nonzero trial');
  const {common, raw_maximin: raw, weakest} = sites.residual;
  assert.equal(common.status, 'accepted');
  assert.equal(raw.status, 'accepted');
  assert.equal(weakest.status, 'would_regress');
  assert(Math.min(...raw.margin_gains) > Math.min(...common.margin_gains));
  assert(Math.max(...raw.margin_gains) < Math.max(...common.margin_gains));
  const stored = Float32Array.from([0.1, ...role.slice(1)]);
  const zero = JSON.parse(a.proposePairedRoleStepJson(b, shared, stored, first, second, gain, 'normalized', 0, 'common'));
  assert.deepEqual(zero.next_role, Array.from(stored));
  assert.throws(() => a.proposePairedRoleStepJson(b, shared, role, first, second, gain, 'history', true, 'common'));
  let banks;
  if (includeBanks) {
    const same = keep(new M.NativeCausalLmPairedRoleBank());
    const opposed = keep(new M.NativeCausalLmPairedRoleBank());
    const origin = Float32Array.from(guardCase.origin_role);
    assert.deepEqual(Array.from(origin), guardCase.origin_role);
    const args = [shared, origin, gain, 'normalized'];
    assert.throws(() => same.proposeCommonStepJson(...args, cap));
    same.add(a, b, first, second);
    const mismatch = keep(prepare(spec.prompts[0], position + 1));
    assert.throws(() => same.add(a, mismatch, first, second));
    assert.throws(() => same.add(a, b, first, first));
    assert.throws(() => same.add(a, b, true, second));
    assert.equal(same.pairCount, 1);
    same.add(a, b, first, second);
    // Compare the primary at index 1 to the same nonzero role used by both
    // single-pair clients. The normalized controls alone cannot separate rays.
    for (const [direction, single] of Object.entries(sites.residual)) {
      const bank = JSON.parse(same.proposeStepJson(1, shared, role, gain, 'residual', cap, direction));
      assert.equal(bank.primary_status, single.status);
      assert.equal(bank.status, single.status === 'accepted' ? 'accepted' : 'primary_refused');
      assert.deepEqual(bank.checks.map(c => c.pair_index), single.status === 'accepted' ? [0, 1] : [1]);
      for (const key of ['direction', 'trial_distance', 'next_role']) assert.deepEqual(bank[key], single[key]);
      for (const check of bank.checks) {
        for (const key of ['before_logits', 'trial_logits', 'margin_gains']) assert.deepEqual(check[key], single[key]);
      }
    }
    opposed.add(a, b, first, second);
    opposed.add(a, b, second, first);
    assert.throws(() => same.proposeStepJson(2, ...args, cap, 'common'));
    assert.throws(() => same.proposeStepJson(true, ...args, cap, 'common'));
    assert.throws(() => same.proposeCommonStepJson(...args, true));
    const [c, d] = guardCase.prompts.map(ids => keep(prepare(ids)));
    const distinct = keep(new M.NativeCausalLmPairedRoleBank());
    const skew = keep(new M.NativeCausalLmPairedRoleBank());
    distinct.add(a, b, first, second);
    distinct.add(c, d, ...guardCase.tokens);
    for (let i = 0; i < 3; i++) skew.add(a, b, first, second);
    skew.add(c, d, ...guardCase.tokens);
    const control = guardCase.position_control;
    const [x, y] = control.prompts.map(ids => keep(prepare(ids)));
    const [u, v] = control.prompts.map(ids => keep(prepare(ids, control.position)));
    const fixed = keep(new M.NativeCausalLmPairedRoleBank());
    const local = keep(M.NativeCausalLmPairedRoleBank.withRoutePolicy('pair_local'));
    assert.equal(fixed.routePolicy, 'bank_wide');
    assert.equal(local.routePolicy, 'pair_local');
    assert.throws(() => M.NativeCausalLmPairedRoleBank.withRoutePolicy('lane_local'));
    for (const bank of [fixed, local]) bank.add(a, b, first, second);
    assert.throws(() => fixed.add(u, v, first, second));
    assert.throws(() => local.add(u, y, first, second));
    for (const bank of [fixed, local]) assert.equal(bank.pairCount, 1);
    fixed.add(x, y, first, second);
    local.add(u, v, first, second);
    banks = {
      accepted: JSON.parse(same.proposeStepJson(1, ...args, cap, 'common')),
      maximin: JSON.parse(same.proposeStepJson(1, ...args, cap, 'raw_maximin')),
      veto: JSON.parse(opposed.proposeStepJson(0, ...args, cap, 'common')),
      stationary: JSON.parse(same.proposeStepJson(1, ...args, 0, 'common')),
      joint: JSON.parse(same.proposeCommonStepJson(...args, cap)),
      opposed: JSON.parse(opposed.proposeCommonStepJson(...args, cap)),
      protected: JSON.parse(distinct.proposeStepJson(0, ...args, cap, 'common')),
      balanced: JSON.parse(distinct.proposeCommonStepJson(...args, cap)),
      skew: JSON.parse(skew.proposeCommonStepJson(...args, cap)),
      fixed_guard: JSON.parse(fixed.proposeStepJson(0, ...args, cap, 'common')),
      fixed_joint: JSON.parse(fixed.proposeCommonStepJson(...args, cap)),
      routed_guard: JSON.parse(local.proposeStepJson(0, ...args, cap, 'common')),
      routed_joint: JSON.parse(local.proposeCommonStepJson(...args, cap)),
    };
    assert.equal(banks.accepted.status, 'accepted');
    assert.equal(banks.veto.status, 'bank_would_regress');
    assert.equal(banks.opposed.status, 'hull_near_origin');
    assert.deepEqual(banks.veto.next_role, Array.from(origin));
    assert.equal(banks.protected.status, 'bank_would_regress');
    assert.deepEqual(banks.protected.next_role, Array.from(origin));
    assert(banks.protected.checks[1].margin_gains.every(g => g < 0));
    assert(banks.skew.search_steps > 0);
    assert.equal(banks.fixed_guard.status, 'bank_would_regress');
    assert.equal(banks.fixed_joint.status, 'hull_near_origin');
    const unchanged = keep(M.NativeCausalLmPairedRoleBank.withRoutePolicy('pair_local'));
    unchanged.add(a, b, first, second);
    unchanged.add(x, y, first, second);
    assert.deepEqual(JSON.parse(unchanged.proposeStepJson(0, ...args, cap, 'common')), banks.fixed_guard);
    assert.deepEqual(JSON.parse(unchanged.proposeCommonStepJson(...args, cap)), banks.fixed_joint);
    for (const name of ['accepted', 'joint', 'routed_guard', 'routed_joint']) {
      assert.deepEqual(banks[name].next_role, control.normalized.trial);
    }
    checkPositionAxes([[a, b, 1], [x, y, -1], [u, v, 1]], spec, control.normalized, shared, origin);
    for (const report of [banks.routed_guard, banks.routed_joint]) {
      assert.equal(report.status, 'accepted');
      const trial = Float32Array.from(report.next_role);
      const [left, right] = [u, v].map(r => r.roleCueLogitsAt(shared, trial, gain, 'normalized'));
      assert.deepEqual(report.checks[0].trial_logits, logits(trial, 'normalized'));
      assert.deepEqual(report.checks[1].trial_logits, [
        [left[first], left[second]], [right[second], right[first]],
      ]);
      assert(report.checks.every(check => check.margin_gains.every(g => g > 0)));
    }
    for (const report of [banks.balanced, banks.skew]) {
      assert.equal(report.status, 'accepted');
      const trial = Float32Array.from(report.next_role);
      const [i, j] = guardCase.tokens;
      const [x, y] = [c, d].map(r => r.roleCueLogitsAt(shared, trial, gain, 'normalized'));
      assert.deepEqual(report.checks[0].trial_logits, logits(trial, 'normalized'));
      assert.deepEqual(report.checks.at(-1).trial_logits, [[x[i], x[j]], [y[j], y[i]]]);
      assert(report.checks.every(check => check.margin_gains.every(g => g > 0)));
    }
    assert.deepEqual(logits(Float32Array.from(banks.joint.next_role), 'normalized'), banks.joint.checks[0].trial_logits);

    // Interleave a guard before the primary's second occurrence. Preparing
    // identical prompts again bypasses the Rust pointer-identity shortcut.
    const replay = reuse => {
      const bank = keep(new M.NativeCausalLmPairedRoleBank());
      bank.add(a, b, first, second);
      bank.add(c, d, ...guardCase.tokens);
      for (let n = 0; n < 2; n++) {
        const [left, right] = reuse ? [a, b] : spec.prompts.map(ids => keep(prepare(ids)));
        bank.add(left, right, first, second);
      }
      return [
        JSON.parse(bank.proposeStepJson(2, ...args, cap, 'common')),
        JSON.parse(bank.proposeStepJson(2, ...args, 0, 'common')),
        JSON.parse(bank.proposeCommonStepJson(...args, cap)),
      ];
    };
    const repeated = replay(true);
    assert.deepEqual(repeated, replay(false));
    const [veto, refused, joint] = repeated;
    Object.assign(banks, {repeated_veto: veto, repeated_refused: refused, repeated_joint: joint});
    assert.deepEqual(banks, py.banks, 'paired role bank reports differ');
    assert.equal(veto.status, 'bank_would_regress');
    assert.equal(refused.status, 'primary_refused');
    assert.equal(joint.status, 'accepted');
    assert.equal(joint.active_lanes, 8);
    assert.equal(veto.primary_index, 2);
    assert.equal(refused.primary_index, 2);
    assert.deepEqual(refused.checks.map(row => row.pair_index), [2]);
    for (const report of [veto, joint]) {
      assert.deepEqual(report.checks.map(row => row.pair_index), [0, 1, 2, 3]);
      assert.deepEqual(report.checks.map(row => row.tokens), [spec.tokens, guardCase.tokens, spec.tokens, spec.tokens]);
    }

    // The bank must retain both frozen prefixes even after the JS handles are freed.
    const retained = keep(new M.NativeCausalLmPairedRoleBank());
    const handles = [];
    try {
      for (const ids of spec.prompts) handles.push(prepare(ids));
      for (let i = 0; i < 2; i++) retained.add(...handles, first, second);
    } finally {
      for (const h of handles) h.free();
    }
    assert.deepEqual(JSON.parse(retained.proposeCommonStepJson(...args, cap)), banks.joint);
    for (let i = 2; i < 64; i++) same.add(a, b, first, second);
    assert.throws(() => same.add(a, b, first, second));
    assert.equal(same.pairCount, 64);
  }
  // JSON.stringify normally erases the sign of the refused origin's first coordinate.
  const preserveZero = (_, x) => Object.is(x, -0) ? JSON.rawJSON('-0.0') : x;
  writeFileSync(fd, JSON.stringify({schema, client: 'wasm', status: 'matched', case: spec, guard_case: guardCase, profile, sites, banks,
    matched_distances, all_sites_distance_matched: Object.values(matched_distances).every(Boolean),
    python_receipt_sha256: sha(pythonBytes), wasm_sha256: sha(binary)}, includeBanks ? preserveZero : null, 2) + '\n');
} catch (e) {
  writeFileSync(fd, JSON.stringify({schema, client: 'wasm', status: 'failed', error: String(e)}) + '\n');
  throw e;
} finally {
  for (const x of close.reverse()) x.free();
  closeSync(fd);
}
