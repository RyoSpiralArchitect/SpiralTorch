export function checkRoleMargin(M, fixture, python) {
  const site = 'transformer.h.1.mlp',
    owners = [];
  const keep = (x) => (owners.push(x), x);
  function near(a, b) {
    if (!(Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= 2e-7 + 2e-5 * Math.abs(b)))
      throw Error('role margin: ' + a + ' vs ' + b);
  }
  function compare(a, b) {
    if (typeof b === 'number') near(a, b);
    else if (b && typeof b === 'object') {
      if (!a || Object.keys(a).sort().join() !== Object.keys(b).sort().join())
        throw Error('role margin report shape');
      for (const k of Object.keys(b)) compare(a[k], b[k]);
    } else if (a !== b) throw Error('role margin metadata');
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
    const p = keep(m.prepareTokenRoutedReadout(site, Uint32Array.of(0, 9, 7, 1, 4), 256, 0, 2, 5));
    const b = Float32Array.of(0.25, -0.375, 0.125),
      d = Float32Array.of(-0.125, 0.625, 0.375);
    const run = (target, radius) => JSON.parse(p.proposeRoleCueMarginJson(b, d, 7, 4, 16, target, radius));
    const move = run(4, 1 / 16),
      satisfied = run(-4, 1);
    const before = p.roleCueLogits(b, d, 16),
      after = p.roleCueLogits(b, Float32Array.from(move.candidate_role), 16);
    compare(move.before_logits, [before[7], before[4]]);
    compare(move.after_logits, [after[7], after[4]]);
    compare(satisfied.candidate_role, Array.from(d));
    if (!(move.distance > 0 && move.distance <= 1 / 16 && move.measured_gain > 0 && satisfied.meets_target))
      throw Error('role margin move');
    for (const args of [
      [4, -1],
      [4, NaN],
      [true, 1],
      [4, null],
      [4, 1e39],
    ]) {
      let rejected = false;
      try {
        run(...args);
      } catch {
        rejected = true;
      }
      if (!rejected) throw Error('role margin accepted invalid scalar');
    }
    const result = { move, satisfied };
    if (python !== undefined) compare(result, python);
    return { python_bridge: python !== undefined, ...result };
  } finally {
    for (const x of owners.reverse()) x.free();
  }
}
