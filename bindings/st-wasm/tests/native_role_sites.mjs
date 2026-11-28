export function checkRoleSites(M, fixture) {
  const site = 'transformer.h.1.mlp', owners = [];
  const keep = x => (owners.push(x), x);
  function same(a, b) {
    if (a.length !== b.length || !a.every((x, i) => x === b[i]))
      throw Error('role site: mismatched logits or gradient');
  }
  try {
    const {config} = fixture.cases.find(x => x.name === 'ordinary/plain');
    const base = keep(M.NativeCausalLm.fromGpt2(config, Uint8Array.from(atob(fixture.weights), c => c.charCodeAt(0))));
    const m = keep(base.withKeyedDampedPrefixTransport(site,
      '{"rotation":"quarter_turn","retention":0.75,"learnable_retention":false}'));
    const p = keep(m.prepareTokenRoutedReadout(site, Uint32Array.of(5,9,7,1,4), 256, 0, 2, 5));
    const b = Float32Array.of(.25,-.375,.125), d = Float32Array.of(-.125,.0625,.375);
    const zero = new Float32Array(3), neutral = p.roleCueLogits(b, zero, 16);
    const out = {};
    for (const where of ['history', 'residual', 'normalized']) {
      same(p.roleCueLogitsAt(b, zero, 16, where), neutral);
      const score = v => p.roleCueLogitsAt(b, v, 16, where);
      const z = score(d);
      const g = JSON.parse(p.roleCueMarginGradientAtJson(b, d, 7, 4, 16, where));
      same(g.logits, [z[7], z[4]]);
      same(g.tokens, [7,4]);
      if (g.site !== where || g.margin !== z[7]-z[4] || g.role_gradient.length !== 3)
        throw Error('role site: incorrect margin contract');
      const h = 1/512;
      for (let j = 0; j < d.length; j++) {
        const plus = d.slice(), minus = d.slice();
        plus[j] += h; minus[j] -= h;
        const a = score(plus), c = score(minus);
        const fd = ((a[7]-a[4])-(c[7]-c[4]))/(2*h);
        if (!(Math.abs(fd-g.role_gradient[j]) <= 3e-5+.004*Math.abs(fd)))
          throw Error('role site: wrong derivative for ' + where + '/' + j);
      }
      out[where] = g;
    }
    same(out.history.role_gradient,
      JSON.parse(p.proposeRoleCueMarginJson(b,d,7,4,16,0,0)).role_gradient);
    let rejected = false;
    try { p.roleCueLogitsAt(b,d,16,'output'); } catch { rejected = true; }
    if (!rejected) throw Error('role site: unknown site accepted');
    return out;
  } finally {
    for (const x of owners.reverse()) x.free();
  }
}
