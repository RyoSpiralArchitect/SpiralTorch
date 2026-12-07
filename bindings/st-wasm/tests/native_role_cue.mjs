export function checkRoleCue(M, fixture, python, pythonSites) {
  const site = 'transformer.h.1.mlp',
    held = [];
  const keep = (x) => (held.push(x), x);
  function compare(a, b) {
    if (typeof b === 'number') {
      if (!(typeof a === 'number' && Number.isFinite(a) && Math.abs(a - b) <= 2e-7 + 2e-5 * Math.abs(b)))
        throw Error('role cue: ' + a + ' vs ' + b);
    } else if (b && typeof b === 'object') {
      if (!a || Object.keys(a).sort().join('|') !== Object.keys(b).sort().join('|'))
        throw Error('role cue shape');
      for (const k of Object.keys(b)) compare(a[k], b[k]);
    } else if (a !== b) throw Error('role cue: wrong metadata');
  }
  try {
    const { config } = fixture.cases.find((x) => x.name === 'ordinary/plain');
    const base = keep(
      M.NativeCausalLm.fromGpt2(
        config,
        Uint8Array.from(atob(fixture.weights), (x) => x.charCodeAt(0)),
      ),
    );
    const m = keep(
      base.withKeyedDampedPrefixTransport(
        site,
        '{"rotation":"quarter_turn","retention":0.75,"learnable_retention":false}',
      ),
    );
    const read = (id) =>
      keep(m.prepareTokenRoutedReadout(site, Uint32Array.of(id, 9, 7, 1, 4), 256, 0, 2, 5));
    const a = read(2),
      c = read(5),
      b = Float32Array.of(0.25, -0.375, 0.125),
      d = Float32Array.of(-0.125, 0.625, 0.375);
    const logits = [a, c].map((p) => Array.from(p.roleCueLogits(b, d, 16)));
    const ce = JSON.parse(c.roleCueNllGradientJson(b, d, 4, 16)),
      pairs = {};
    for (const obj of ['rank', 'binary', 'weakest_lane', 'anchored_rank']) {
      const anchor = obj === 'anchored_rank' ? [-0.375, 0.5] : [];
      pairs[obj] = JSON.parse(a.pairedRoleCueGradientJson(c, b, d, 7, 4, 16, obj, ...anchor));
      compare(
        pairs[obj].score.logits,
        logits.map((z) => [z[7], z[4]]),
      );
      if (
        !['role_gradient', 'shared_gradient'].every(
          (k) => pairs[obj][k].length === 3 && Math.hypot(...pairs[obj][k]) > 0,
        )
      )
        throw Error('role cue gradient');
    }
    compare(Array.from(c.roleCueLogits(new Float32Array(3), d, 16)), Array.from(c.logits(d, 16)));
    compare(
      ce.role_gradient,
      ce.shared_gradient.map((x) => -x),
    );
    const weakest = ([x, y]) => Math.min(x[7] - x[4], y[4] - y[7]);
    const paired_sites = {};
    for (const where of ['history', 'residual', 'normalized']) {
      const g = JSON.parse(a.pairedRoleCueGradientJson(c, b, d, 7, 4, 16, 'weakest_lane', undefined, undefined, where));
      const score = v => [a, c].map(p => p.roleCueLogitsAt(b, v, 16, where));
      const before = score(d);
      compare(g.score.logits, before.map(z => [z[7], z[4]]));
      if (where === 'history') compare(g, pairs.weakest_lane);
      const moved = Float32Array.from(d, (x, i) => x - g.role_gradient[i] / 32);
      const after = score(moved);
      if (!(weakest(after) > weakest(before))) throw Error('paired role step did not reach ' + where);
      paired_sites[where] = {step: g, before: before.map(z => Array.from(z)), after: after.map(z => Array.from(z))};
    }
    for (const bad of [
      () => a.roleCueLogits(b.subarray(1), d, 16),
      () => a.roleCueLogits(b, Array.from(d), 16),
      () => a.pairedRoleCueGradientJson(c, b, d, 4, 4, 16, 'rank'),
      () => a.pairedRoleCueGradientJson(c, b, d, 7, 4, 16, 'rank', 0, 1),
      () => a.pairedRoleCueGradientJson(c, b, d, 7, 4, 16, 'rank', undefined, undefined, 'output'),
      () => a.pairedRoleCueGradientJson(c, b, d, 7, 4, 16, 'rank', undefined, undefined, true),
    ]) {
      let threw = false;
      try {
        bad();
      } catch {
        threw = true;
      }
      if (!threw) throw Error('role cue accepted invalid input');
    }
    const result = { logits, ce, pairs };
    if (python !== undefined) compare(result, python);
    if (pythonSites !== undefined) compare(paired_sites, pythonSites);
    return { python_bridge: python !== undefined, ...result, paired_sites };
  } finally {
    for (const p of held.reverse()) p.free();
  }
}
