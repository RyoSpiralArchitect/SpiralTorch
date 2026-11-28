import {compareRoleSiteReceipts, validateRoleSiteReceipt} from './role_site_exchange.mjs';

export function requireRoleSiteApi(M) {
  for (const name of ['roleCueLogitsAt', 'roleCueMarginGradientAtJson'])
    if (typeof M.NativeCausalLmKeyedReadout?.prototype[name] !== 'function')
      throw Error('WASM has no role-site method: ' + name);
}

export function checkRoleSites(M, fixture, spec, python, contrastWitness) {
  requireRoleSiteApi(M);
  if (python !== undefined) validateRoleSiteReceipt(python, spec, 'python');
  const {site, prompt, cap, selector, gain} = spec, owners = [];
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
    const artifact = m.geometryArtifact();
    if (!artifact) throw Error('missing role site geometry');
    keep(artifact);
    const p = keep(m.prepareTokenRoutedReadout(site, Uint32Array.from(prompt), cap, selector.position,
      selector.positive_id, selector.negative_id));
    const b = Float32Array.from(spec.shared), d = Float32Array.from(spec.role);
    const [i,j] = spec.tokens;
    const zero = new Float32Array(p.width), neutral = p.roleCueLogits(b, zero, gain);
    const out = {};
    for (const where of ['history', 'residual', 'normalized']) {
      same(p.roleCueLogitsAt(b, zero, gain, where), neutral);
      const score = v => p.roleCueLogitsAt(b, v, gain, where);
      const z = score(d);
      const g = JSON.parse(p.roleCueMarginGradientAtJson(b, d, i, j, gain, where));
      same(g.logits, [z[i], z[j]]);
      same(g.tokens, spec.tokens);
      if (g.site !== where || g.margin !== z[i]-z[j] || g.role_gradient.length !== p.width)
        throw Error('role site: incorrect margin contract');
      const h = 1/512;
      for (let k = 0; k < d.length; k++) {
        const plus = d.slice(), minus = d.slice();
        plus[k] += h; minus[k] -= h;
        const a = score(plus), c = score(minus);
        const fd = ((a[i]-a[j])-(c[i]-c[j]))/(2*h);
        if (!(Math.abs(fd-g.role_gradient[k]) <= 3e-5+.004*Math.abs(fd)))
          throw Error('role site: wrong derivative for ' + where + '/' + k);
      }
      out[where] = {logits: Array.from(z), gradient: g};
    }
    same(out.history.gradient.role_gradient,
      JSON.parse(p.proposeRoleCueMarginJson(b,d,i,j,gain,0,0)).role_gradient);
    let rejected = false;
    try { p.roleCueLogitsAt(b,d,gain,'output'); } catch { rejected = true; }
    if (!rejected) throw Error('role site: unknown site accepted');
    const receipt = {schema: 'spiraltorch.role_site_exchange.v1', client: 'wasm',
      arithmetic: {attention_exp: m.hostAttentionExp, gelu_tanh: m.hostGeluTanh},
      case: spec, base_id: m.baseModelIdentity,
      geometry_id: artifact.artifactId, route: JSON.parse(p.cueRouteJson()), neutral: Array.from(neutral), sites: out};
    validateRoleSiteReceipt(receipt, spec, 'wasm');
    const comparison = python === undefined ? null : compareRoleSiteReceipts(python, receipt, spec);
    if (contrastWitness !== undefined) {
      const r = JSON.parse(p.normalizedRoleContrastJson(d, i, j));
      same(r.axis, contrastWitness.axis);
      same(r.tokens, spec.tokens);
      const change = out.normalized.gradient.margin - (neutral[i] - neutral[j]);
      if (r.route_scale !== receipt.route.scale ||
          r.predicted_margin_change !== contrastWitness.predicted_margin_change ||
          !(Math.abs(change - r.predicted_margin_change) <= 2e-7) ||
          !(Math.abs(r.axis_l2 - Math.hypot(...r.axis)) <= 1e-14) ||
          !(Math.abs(r.displacement_l2 - Math.hypot(...d)) <= 1e-14) ||
          r.max_gain_at_same_l2 !== r.axis_l2 * r.displacement_l2)
        throw Error('incorrect normalized role contrast');
      for (const args of [[d, i, i], [d.slice(1), i, j], [d, i, true]]) {
        let rejected = false;
        try { p.normalizedRoleContrastJson(...args); } catch { rejected = true; }
        if (!rejected) throw Error('invalid normalized role contrast accepted');
      }
      return {receipt, comparison, normalized_contrast: r};
    }
    return {receipt, comparison};
  } finally {
    for (const x of owners.reverse()) x.free();
  }
}
