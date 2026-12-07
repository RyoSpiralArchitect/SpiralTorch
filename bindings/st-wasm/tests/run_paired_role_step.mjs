// Run the same public fixture against two actual bindings at one frozen role radius.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {closeSync, openSync, readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

if (process.argv.length !== 5)
  throw Error('Usage: node run_paired_role_step.mjs GLUE.js PYTHON.json NEW-RESULT.json');
const [js, reference, output] = process.argv.slice(2);
const sha = x => createHash('sha256').update(x).digest('hex');
const read = file => readFileSync(new URL(file, import.meta.url));
const spec = JSON.parse(read('./native_paired_role_step_case.json'));
const fixtureBytes = read('./native_causal_lm_cache_fixture.json');
const schema = 'spiraltorch.paired_role_step_fixture.v1';
const fd = openSync(output, 'wx');
const close = [];
const keep = x => (close.push(x), x);
try {
  const pythonBytes = readFileSync(reference);
  const py = JSON.parse(pythonBytes);
  assert.equal(py.schema, schema);
  assert.equal(py.client, 'python');
  assert.deepEqual(py.case, spec);
  assert.equal(py.profile.fixture_sha256, sha(fixtureBytes));
  const glue = pathToFileURL(resolve(js));
  const M = await import(glue);
  const binary = readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm')));
  await M.default({module_or_path: binary});
  const fixture = JSON.parse(fixtureBytes);
  const {config} = fixture.cases.find(x => x.name === 'ordinary/plain');
  const base = keep(M.NativeCausalLm.fromGpt2(config, Uint8Array.from(atob(fixture.weights), c => c.charCodeAt(0))));
  const m = keep(base.withKeyedDampedPrefixTransport(spec.site,
    '{"rotation":"quarter_turn","retention":0.75,"learnable_retention":false}'));
  const profile = {
    arithmetic: [m.hostAttentionExp, m.hostGeluTanh],
    base_id: m.baseModelIdentity,
    geometry_id: keep(m.geometryArtifact()).artifactId,
    fixture_sha256: sha(fixtureBytes),
  };
  assert.deepEqual(profile, py.profile);
  const {position, positive_id, negative_id} = spec.selector;
  const [a, b] = spec.prompts.map(ids => keep(m.prepareTokenRoutedReadout(
    spec.site, Uint32Array.from(ids), 256, position, positive_id, negative_id)));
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
  const stored = Float32Array.from([0.1, ...role.slice(1)]);
  const zero = JSON.parse(a.proposePairedRoleStepJson(b, shared, stored, first, second, gain, 'normalized', 0, 'common'));
  assert.deepEqual(zero.next_role, Array.from(stored));
  assert.throws(() => a.proposePairedRoleStepJson(b, shared, role, first, second, gain, 'history', true, 'common'));
  writeFileSync(fd, JSON.stringify({schema, client: 'wasm', status: 'matched', case: spec, profile, sites,
    matched_distances, all_sites_distance_matched: Object.values(matched_distances).every(Boolean),
    python_receipt_sha256: sha(pythonBytes), wasm_sha256: sha(binary)}, null, 2) + '\n');
} catch (e) {
  writeFileSync(fd, JSON.stringify({schema, client: 'wasm', status: 'failed', error: String(e)}) + '\n');
  throw e;
} finally {
  for (const x of close.reverse()) x.free();
  closeSync(fd);
}
