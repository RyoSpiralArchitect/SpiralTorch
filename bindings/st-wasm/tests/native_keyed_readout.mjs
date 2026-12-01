// Exercise the published WASM API; compute the objective independently from returned logits.
export function checkKeyedReadout(M, fixture, python) {
  const fail = msg => { throw Error('keyed next-token readout: ' + msg); };
  const near = (a, b, tol = 3e-6) => {
    if (!Number.isFinite(a) || !Number.isFinite(b) || Math.abs(a - b) > tol) fail(a + ' vs ' + b);
  };
  const vector = (a, b, tol) => {
    if (a.length !== b.length) fail('vector width');
    for (let i = 0; i < a.length; i++) near(a[i], b[i], tol);
  };
  const reject = fn => {
    try { const value = fn(); value?.free?.(); } catch { return; }
    fail('invalid input accepted');
  };
  const keep = [];
  const own = obj => { keep.push(obj); return obj; };
  const target = 7, gain = 16, site = 'transformer.h.1.mlp';
  const nll = row => {
    const top = Math.max(...row);
    return top - row[target] + Math.log(Array.from(row, v => Math.exp(v - top)).reduce((a,b) => a+b, 0));
  };
  const ids = Uint32Array.of(3,1,9,5,2), zero = new Float32Array(3), q = Float32Array.of(.5,-.75,.375);
  try {
    const {config} = fixture.cases.find(c => c.name === 'ordinary/plain');
    const base = own(M.NativeCausalLm.fromGpt2(config, Uint8Array.from(atob(fixture.weights), c => c.charCodeAt(0))));
    const model = own(base.withKeyedDampedPrefixTransport(site, '{"rotation":"quarter_turn","retention":0.75,"learnable_retention":false}'));
    const ctx = own(model.prefill(ids, 256)), cap = ctx.cacheValues + q.length;
    const p = own(model.prepareKeyedReadout(site, ids, cap));
    if (!(p instanceof M.NativeCausalLmKeyedReadout) || p.tokenCount !== ids.length ||
        p.cacheValues !== cap || p.width !== q.length) fail('state accounting');
    const ordinary = ctx.nextLogits();
    vector(p.logits(zero, gain), ordinary, 0);
    vector(p.logits(q, 0), ordinary, 0);
    vector(JSON.parse(p.tokenNllGradientJson(q, target, 0)).cue_gradient, zero, 0);
    const rows = [];
    for (const v of [zero,q]) {
      const logits = Array.from(p.logits(v,gain));
      const {score, cue_gradient: gradient} = JSON.parse(p.tokenNllGradientJson(v,target,gain));
      near(score.nll, nll(logits), 1e-12);
      if (score.target_id !== target || gradient.length !== p.width || Math.hypot(...gradient) <= 1e-5) fail('gradient or target');
      vector(p.logits(v,gain), logits, 0);
      for (let j=0; j<p.width; j++) {
        const hi=v.slice(), lo=v.slice(), h=1/64;
        hi[j]+=h; lo[j]-=h;
        const fd = (nll(p.logits(hi,gain)) - nll(p.logits(lo,gain))) / (2*h);
        near(fd, gradient[j], 3e-6+.006*Math.abs(fd));
      }
      rows.push({logits, gradient, nll:score.nll});
    }
    if (!rows[1].logits.some((x,i) => x !== ordinary[i])) fail('inactive cue');
    const root = own(model.prepareKeyedReadout(site, ids.subarray(0,3), cap));
    const before = root.logits(q,gain);
    const branch = own(root.withSuffix(ids.subarray(3)));
    const fork = Array.from(branch.logits(q,gain));
    vector(fork,rows[1].logits);
    vector(root.logits(q,gain),before,0);
    const single = own(model.prepareKeyedReadout(site, ids.subarray(0,1), cap));
    vector(single.logits(q,gain),single.logits(zero,gain),0);
    vector(JSON.parse(single.tokenNllGradientJson(q,target,gain)).cue_gradient,zero,0);
    for (const f of [() => p.withSuffix(Uint32Array.of(1)), () => root.withSuffix(new Uint32Array()),
      () => model.prepareKeyedReadout(site, ids, cap-1), () => p.logits([0,0,0],gain),
      () => p.logits(Float32Array.of(NaN,0,0),0), () => p.logits(q,true),
      () => p.tokenNllGradientJson(q,ordinary.length,gain)]) reject(f);
    if (python !== undefined) {
      if (python?.token_count !== ids.length || python.cache_values !== cap || python.rows?.length !== rows.length) fail('Python state');
      vector(fork,python.fork);
      for (const [i,row] of rows.entries()) {
        vector(row.logits,python.rows[i].logits);
        vector(row.gradient,python.rows[i].gradient);
        near(row.nll,python.rows[i].nll);
      }
    }
    return {token_count:p.tokenCount, cache_values:cap, rows, fork, python_bridge:python !== undefined};
  } finally { for (const obj of keep.reverse()) obj.free(); }
}
