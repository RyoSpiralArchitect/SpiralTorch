// Exact identities and inputs; tolerate platform arithmetic only for computed outputs.
const sites = ['history', 'residual', 'normalized'];
const abs = 2e-7, rel = 2e-5;
function check(ok, key) { if (!ok) throw Error('role site exchange: ' + key); }
function keys(o, expected, key) {
  check(o && typeof o === 'object' && !Array.isArray(o), key);
  const actual = Object.keys(o).sort(), want = [...expected].sort();
  check(actual.length === want.length && want.every((k, i) => actual[i] === k), key);
}
function equal(a, b, key) {
  if (Array.isArray(b)) {
    check(Array.isArray(a) && a.length === b.length, key);
    for (let i = 0; i < b.length; ++i) equal(a[i], b[i], key + '[' + i + ']');
  } else if (b !== null && typeof b === 'object') {
    keys(a, Object.keys(b), key);
    for (const k of Object.keys(b)) equal(a[k], b[k], key + '.' + k);
  } else check(a === b, key);
}
function vector(v, n, key, f32 = false) {
  check(Array.isArray(v) && v.length === n, key);
  for (const x of v) check(Number.isFinite(x) && (!f32 || Math.fround(x) === x), key);
}

export function validateRoleSiteReceipt(r, spec, expectedClient) {
  keys(r, ['schema','client','arithmetic','base_id','geometry_id','case','route','neutral','sites'], 'receipt');
  equal(r.schema, 'spiraltorch.role_site_exchange.v1', 'schema');
  equal(r.client, expectedClient, 'client');
  keys(r.arithmetic, ['attention_exp','gelu_tanh'], 'arithmetic');
  check(['platform_f32_f64.v1','portable_libm_exp_f64.v1'].includes(r.arithmetic.attention_exp), 'attention_exp');
  check(['platform_tanh_f32.v1','portable_libm_tanh_f32.v1'].includes(r.arithmetic.gelu_tanh), 'gelu_tanh');
  equal(r.case, spec, 'case');
  equal(r.base_id, spec.base_id, 'base_id');
  equal(r.geometry_id, spec.geometry_id, 'geometry_id');
  equal(r.route, {...spec.selector, observed_id: spec.prompt[spec.selector.position],
    scale: spec.expected_route_scale}, 'route');
  vector(r.neutral, spec.vocabulary, 'neutral logits', true);
  keys(r.sites, sites, 'sites');
  for (const where of sites) {
    const arm = r.sites[where];
    keys(arm, ['logits','gradient'], where);
    const g = arm.gradient;
    keys(g, ['site','tokens','logits','margin','shared_gradient','role_gradient'], where + '.gradient');
    equal(g.site, where, where + '.site');
    equal(g.tokens, spec.tokens, where + '.tokens');
    vector(arm.logits, spec.vocabulary, where + '.logits', true);
    equal(g.logits, spec.tokens.map(id => arm.logits[id]), where + '.selected');
    equal(g.margin, g.logits[0] - g.logits[1], where + '.margin');
    vector(g.shared_gradient, spec.width, where + '.shared_gradient');
    vector(g.role_gradient, spec.width, where + '.role_gradient');
  }
}

export function compareRoleSiteReceipts(python, wasm, spec) {
  validateRoleSiteReceipt(python, spec, 'python');
  validateRoleSiteReceipt(wasm, spec, 'wasm');
  equal(python.arithmetic, wasm.arithmetic, 'arithmetic');
  let count = 0;
  const maxima = {logits: 0, margin: 0, shared_gradient: 0, role_gradient: 0};
  function near(a, b, kind, key) {
    for (let i = 0; i < a.length; i++) {
      const delta = Math.abs(a[i] - b[i]);
      check(delta <= abs + rel * Math.max(Math.abs(a[i]), Math.abs(b[i])), key + '[' + i + ']');
      maxima[kind] = Math.max(maxima[kind], delta);
      count++;
    }
  }
  near(python.neutral, wasm.neutral, 'logits', 'neutral');
  for (const where of sites) {
    const a = python.sites[where], b = wasm.sites[where];
    near(a.logits, b.logits, 'logits', where + '.logits');
    near([a.gradient.margin], [b.gradient.margin], 'margin', where + '.margin');
    for (const k of ['shared_gradient', 'role_gradient'])
      near(a.gradient[k], b.gradient[k], k, where + '.' + k);
  }
  return {numbers_compared: count, max_absolute_error: maxima, absolute_tolerance: abs, relative_tolerance: rel};
}

// Analytic fields depend only on the two stored rows, displacement and route.
// Only the measured change below goes through the platform's f32 forward path.
export function validateNormalizedContrast(r, sites, spec, witness) {
  keys(r, ['tokens','route_scale','axis','axis_l2','displacement_l2','predicted_margin_change','max_gain_at_same_l2'], 'normalized_contrast');
  equal(r.tokens, spec.tokens, 'contrast.tokens');
  equal(r.route_scale, sites.route.scale, 'contrast.route_scale');
  equal(r.axis, witness.axis, 'contrast.axis');
  equal(r.predicted_margin_change, witness.predicted_margin_change, 'contrast.predicted_margin_change');
  for (const [k, v] of [['axis_l2', r.axis], ['displacement_l2', spec.role]]) {
    const n = Math.hypot(...v);
    check(Number.isFinite(r[k]) && Math.abs(r[k] - n) <= 1e-14 * n, 'contrast.' + k);
  }
  equal(r.max_gain_at_same_l2, r.axis_l2 * r.displacement_l2, 'contrast.max_gain_at_same_l2');
  const [i,j] = spec.tokens;
  const measured = sites.sites.normalized.gradient.margin - (sites.neutral[i] - sites.neutral[j]);
  check(Math.abs(measured - r.predicted_margin_change) <= abs, 'contrast.measured_change');
}

export function unpackContrastReference(envelope, spec, witness) {
  keys(envelope, ['schema','role_sites','normalized_contrast'], 'contrast envelope');
  equal(envelope.schema, 'spiraltorch.normalized_role_exchange.v1', 'contrast schema');
  validateRoleSiteReceipt(envelope.role_sites, spec, 'python');
  validateNormalizedContrast(envelope.normalized_contrast, envelope.role_sites, spec, witness);
  return envelope.role_sites;
}

export function compareNormalizedContrasts(python, wasm) {
  // Called after each side was validated against the public witness.
  equal(wasm, python, 'contrast parity');
  return {numbers_compared: python.axis.length + 4, comparison: 'exact_numeric'};
}
