// Fit only the cue. The two targets are synthetic reads of the very same history.
function cueSteps(ctx, site, cues, reads) {
  return reads.slice(1).map(target => {
    const dy = Float32Array.from(reads[0], (v, i) => v-target[i]);
    const gradient = ctx.readKeyedPrefixCueVjp(site, cues[0], dy);
    const norm = Math.hypot(...gradient);
    if (!Number.isFinite(norm) || norm === 0 || gradient.length !== cues[0].length) throw Error('invalid cue gradient');
    const loss = row => row.reduce((s,v,i) => s+(v-target[i])**2,0)/2;
    const moved = sign => ctx.readKeyedPrefix(site, Float32Array.from(gradient, g => sign*g/(16*norm)));
    const before = loss(reads[0]), descent = loss(moved(-1)), ascent = loss(moved(1));
    if (!(descent < before && before < ascent)) throw Error('cue-only step did not separate descent from ascent');
    return {gradient, before, descent, ascent};
  });
}

function nonneutralVjps(ctx, site, cues) {
  const dy = Float32Array.of(.25, -.5, 1), h = 1/32;
  return cues.map(q => {
    const grad = ctx.readKeyedPrefixCueVjp(site, q, dy);
    if (grad.length !== q.length) throw Error('wrong nonneutral VJP width');
    for (let i = 0; i < q.length; ++i) {
      const hi = q.slice(), lo = q.slice();
      hi[i] += h; lo[i] -= h;
      const a = ctx.readKeyedPrefix(site, hi), b = ctx.readKeyedPrefix(site, lo);
      const fd = dy.reduce((v, d, j) => v+d*(a[j]-b[j]), 0)/(2*h);
      if (!(Math.abs(grad[i]-fd) <= Math.max(8e-7, .006*Math.max(Math.abs(fd),Math.abs(grad[i])))))
        throw Error('nonneutral VJP differs from forward differences');
    }
    return grad;
  });
}

function checkMenuViews(wasm, model, prompt) {
  const ids = Uint32Array.from(prompt), choices = Uint32Array.of(7, 8);
  const score = (p, c) => model.scoreTokenMenuJson(p, c, 0);
  const grad = (p, c) => {
    const g = model.geometryTokenMenuGradients(p, c, 0, 1);
    try { return g.parameterGradientsJson(); } finally { g.free(); }
  };
  for (const read of [score, grad]) {
    const expected = read(ids, choices);
    const bytes = ids.byteLength + choices.byteLength;
    const ptr = wasm.__wbindgen_malloc(bytes, 4) >>> 0;
    try {
      const p = new Uint32Array(wasm.memory.buffer, ptr, ids.length);
      const c = new Uint32Array(wasm.memory.buffer, ptr + ids.byteLength, choices.length);
      p.set(ids); c.set(choices);
      if (read(p, c) !== expected) throw Error('module-backed inputs changed token menu results');
    } finally { wasm.__wbindgen_free(ptr, bytes, 4); }
  }
}

function checkModuleViews(wasm, ctx, site, q) {
  const dy = Float32Array.of(.25, -.5, 1);
  const expected = ctx.readKeyedPrefixCueVjp(site, q, dy);
  const bytes = q.byteLength + dy.byteLength;
  const ptr = wasm.__wbindgen_malloc(bytes, 4) >>> 0;
  try {
    const cue = new Float32Array(wasm.memory.buffer, ptr, q.length);
    const upstream = new Float32Array(wasm.memory.buffer, ptr+q.byteLength, dy.length);
    cue.set(q); upstream.set(dy);
    const actual = ctx.readKeyedPrefixCueVjp(site, cue, upstream);
    if (actual.length !== expected.length || !expected.every((v,i) => Object.is(v, actual[i])))
      throw Error('module-backed inputs changed the cue gradient');
  } finally { wasm.__wbindgen_free(ptr, bytes, 4); }
}

// Learn, restore and extend the same artificial decoder in Node or the browser.
export function checkDampedPrefixTransport(M, fixture, python, keyed = false, wasm) {
  const need = (ok, why) => { if (!ok) throw Error(why); };
  const rejected = (fn, why) => {
    try { fn()?.free?.(); } catch { return; }
    throw Error(why);
  };
  const {config} = fixture.cases.find(c => c.name === 'ordinary/plain');
  const base = M.NativeCausalLm.fromGpt2(config, Uint8Array.from(atob(fixture.weights), c => c.charCodeAt(0)));
  const attach = (m, path, options) => keyed
    ? m.withKeyedDampedPrefixTransport(path, options) : m.withDampedPrefixTransport(path, options);
  const stateWords = keyed ? 34 : 8;
  const site = 'transformer.h.1.mlp';
  const prompt = [3, 1, 9, 5, 2, 10];
  const suffix = [...prompt, 7];
  const score = (m, ids = prompt) => m.nextLogits(JSON.stringify(ids));
  let cases = 0, maxCache = 0, maxPython = 0, exactTrainedIds = 0, fixedReferences = 0, exactFixedIds = 0;
  let menuReferences = 0, maxMenuError = 0;
  let pairReferences = 0, exactPairIds = 0;
  const cues = [[0, 0, 0], [1, -2, 3], [-1, 2, -3]].map(v => Float32Array.from(v));
  let cachedCueReferences = 0, cueStepsChecked = 0, pinnedCueSteps = 0;
  let nonneutralChecked = 0, nonneutralPinned = 0;
  const near = (a, b) => {
    need(a.length === b.length && a.length > 0, 'damped transport parity shape');
    const d = Math.max(...Array.from(a, (x, i) => Math.abs(x - b[i])));
    need(d <= 3e-6, 'damped transport parity mismatch: ' + d);
    return d;
  };
  const exact = (a, b) => a.length === b.length && a.every((x, i) => Object.is(x, b[i]));
  try {
    const defaults = attach(base, site);
    try {
      need(Math.abs(defaults.dampedPrefixTransportRetention(site) - 0.9) < 2e-8, 'wrong retention default');
      rejected(() => attach(defaults, site), 'duplicate transport admission');
    } finally { defaults.free(); }
    rejected(() => base.dampedPrefixTransportRetention(site), 'unattached transport retention');
    for (const options of ['{"retention":1}', '{"unknown":1}', ' '.repeat(4097)]) {
      rejected(() => attach(base, site, options), 'bad transport options admitted');
    }
    const bare = score(base);
    const menu = JSON.parse(base.scoreTokenMenuJson(Uint32Array.from(prompt), Uint32Array.of(1, 4, 7), 2));
    const picked = [bare[1], bare[4], bare[7]];
    need(exact(menu.choice_logits, picked) && menu.gold_id === 7, 'wrong subset readout');
    const logZ = xs => { const m = Math.max(...xs); return m + Math.log(Array.from(xs, x => Math.exp(x - m)).reduce((a,b) => a+b, 0)); };
    near([menu.full_nll, menu.within_nll, menu.coverage_nll], [logZ(bare)-bare[7], logZ(picked)-bare[7], logZ(bare)-logZ(picked)]);
    rejected(() => base.scoreTokenMenuJson(Uint32Array.from(prompt), Uint32Array.of(7, 1), 0), 'unsorted menu admitted');
    const rotations = ['identity', 'quarter_turn', 'inverse_quarter_turn'];
    const beforeRows = [];
    if (python) need(Object.keys(python).length === rotations.length, 'incomplete Python controls');
    const cueReference = keyed && python && rotations.some(turn => python[turn]?.cached_cue_steps !== undefined);
    if (cueReference) need(rotations.every(turn => Array.isArray(python[turn]?.cached_cue_steps) &&
      python[turn].cached_cue_steps.length === cues.length-1), 'incomplete Python cue steps');
    const nonneutralReference = keyed && python && rotations.some(t => python[t]?.cached_nonneutral_vjps !== undefined);
    if (nonneutralReference) need(rotations.every(t => Array.isArray(python[t]?.cached_nonneutral_vjps) &&
      python[t].cached_nonneutral_vjps.length === cues.length-1), 'incomplete nonneutral Python VJPs');
    for (const rotation of rotations) {
      const owned = [], keep = h => (owned.push(h), h);
      try {
        const options = JSON.stringify({rotation, retention: 0.75, initial_gate: 0.75, strength: 0.75});
        const model = keep(attach(base, site, options));
        if (wasm && rotation === 'identity') checkMenuViews(wasm, model, prompt);
        const origin = keep(model.geometryArtifact());
        const retention = model.dampedPrefixTransportRetention(site);
        const before = score(model);
        const fixed = keep(attach(base, site, JSON.stringify({...JSON.parse(options), learnable_retention: false})));
        need(exact(before, score(fixed)), 'freezing changed initial logits');
        need(Math.abs(retention - 0.75) < 2e-8 && !exact(before, bare), 'transport has no initial effect');
        beforeRows.push(before.join(','));
        const grad = keep(model.geometryTokenMenuGradients(Uint32Array.from(prompt), Uint32Array.of(7, 8), 0, 1));
        const g = JSON.parse(grad.parameterGradientsJson())[site];
        need(g.retention_logit.length === 1 && Math.abs(g.retention_logit[0]) > 1e-7, 'no retention gradient');
        const learned = keep(model.stepLineGeometrySgd(grad, 1 / 32));
        const frozenGrad = keep(fixed.geometryTokenMenuGradients(Uint32Array.from(prompt), Uint32Array.of(7, 8), 0, 1));
        const second = keep(fixed.geometryTokenMenuGradients(Uint32Array.of(6, 3, 4), Uint32Array.of(1, 4), 1, 1));
        const pair = JSON.parse(fixed.geometryUnitPairAlignmentJson(frozenGrad, second));
        need(Object.keys(pair.parameters[site]).sort().join() === 'bias,gate', 'frozen scalar participated in unit pair');
        const step = fixed.stepGeometryUnitPair(frozenGrad, second, 1/32);
        let motion, paired;
        try { motion = JSON.parse(step.reportJson()); paired = keep(step.intoModel()); }
        catch (e) { step.free(); throw e; }
        const pairedId = keep(paired.geometryArtifact()).artifactId;
        need(pairedId === motion.result_id && motion.ideal_l2 === pair.total.mean_unit_l2/32, 'wrong unit step');
        rejected(() => paired.geometryUnitPairAlignmentJson(frozenGrad, second), 'stale pair admitted');
        rejected(() => fixed.stepGeometryUnitPair(frozenGrad, second, true), 'boolean member length admitted');
        need(frozenGrad.parameterGradientsJson() === grad.parameterGradientsJson(), 'freezing changed the factual gradient');
        const fixedNext = keep(fixed.stepLineGeometrySgd(frozenGrad, 1 / 32));
        need(fixedNext.dampedPrefixTransportRetention(site) === retention && !exact(score(fixedNext), before), 'wrong fixed update');
        rejected(() => model.stepLineGeometrySgd(frozenGrad, 1 / 32), 'crossed transport update ownership');
        const post = keep(learned.geometryArtifact());
        const after = score(learned);
        const updated = learned.dampedPrefixTransportRetention(site);
        need(updated !== retention && !exact(before, after), 'training did not change transport');
        need(exact(before, score(model)), 'SGD mutated its source');
        rejected(() => learned.stepLineGeometrySgd(grad, 1 / 32), 'stale transport update');
        const pin = keep(M.GeometryAdapterArtifact.fromJson(post.toJson(), post.artifactId, base.baseModelIdentity));
        const restored = keep(base.withGeometry(pin));
        need(restored.dampedPrefixTransportRetention(site) === updated && exact(score(restored), after), 'lossy transport restore');
        const full = score(restored, suffix);
        const root = keep(restored.prefill(Uint32Array.from(prompt), 7 * 12 + stateWords));
        const child = keep(root.withSuffix(Uint32Array.of(7)));
        need(root.cacheValues === 6 * 12 + stateWords && child.cacheValues === 7 * 12 + stateWords && root.tokenCount === 6, 'wrong damped cache payload');
        maxCache = Math.max(maxCache, near(child.nextLogits(), full), near(root.nextLogits(), after));
        if (keyed) {
          const original = root.nextLogits();
          nonneutralChecked += nonneutralVjps(root, site, cues.slice(1)).length;
          if (wasm) checkModuleViews(wasm, root, site, cues[1]);
          need(root.keyedPrefixWidth(site) === 3, 'wrong prefix cue width');
          const reads = cues.map(q => root.readKeyedPrefix(site, q));
          cueStepsChecked += cueSteps(root, site, cues, reads).length;
          need(!exact(reads[1], reads[2]) && exact(reads[0], root.readKeyedPrefix(site, cues[0])),
            'cached read is insensitive to cue or mutates history');
          rejected(() => root.readKeyedPrefix(site, Float32Array.of(1)), 'short cue admitted');
          rejected(() => root.readKeyedPrefix(site, Float32Array.of(0, NaN, 0)), 'nonfinite cue admitted');
          rejected(() => root.readKeyedPrefix(site, new Uint32Array(3)), 'wrong cue type admitted');
          for (const bad of [new Uint32Array(3), Float32Array.of(0, NaN, 1), Float32Array.of(1)]) {
            rejected(() => root.readKeyedPrefixCueVjp(site, cues[0], bad), 'bad upstream admitted');
            rejected(() => root.readKeyedPrefixCueVjp(site, bad, cues[0]), 'bad VJP cue admitted');
          }
          need(exact(original, root.nextLogits()) && root.tokenCount === 6 &&
            root.cacheValues === 6 * 12 + stateWords, 'read changed decoder context');
        }
        rejected(() => child.withSuffix(Uint32Array.of(7)), 'over-budget transport suffix admitted');
        if (python) {
          const r = python[rotation];
          if (r.unit_pair) {
            near([motion.ideal_l2, motion.realized_l2], [r.unit_pair.ideal_l2, r.unit_pair.realized_l2]);
            for (const k of ['gate','bias']) {
              const a = pair.parameters[site][k], b = r.unit_pair.alignment.parameters[site][k];
              near([a.cosine, a.mean_unit_l2, ...a.unit_l2], [b.cosine, b.mean_unit_l2, ...b.unit_l2]);
            }
            pairReferences++;
            if (pairedId === r.unit_pair.result_id) exactPairIds++;
          }
          if (r.token_menu) {
            const m = JSON.parse(model.scoreTokenMenuJson(Uint32Array.from(prompt), Uint32Array.of(1, 4, 7), 2));
            for (const k of ['gold_id', 'menu_winner_id', 'greedy_id', 'target_tokens', 'contrasted_tokens']) {
              need(m[k] === r.token_menu[k], 'Python and WASM menus disagree: ' + k);
            }
            const keys = ['gold_minus_best_rival', 'within_nll', 'coverage_nll', 'full_nll'];
            maxMenuError = Math.max(maxMenuError, near(m.choice_logits, r.token_menu.choice_logits),
              near(keys.map(k => m[k]), keys.map(k => r.token_menu[k])));
            menuReferences++;
          }
          if (r.fixed) {
            const fixedOrigin = keep(fixed.geometryArtifact()), fixedPost = keep(fixedNext.geometryArtifact());
            need(fixedOrigin.artifactId === r.fixed.origin_id, 'different fixed initializer');
            maxPython = Math.max(maxPython, near(score(fixedNext), r.fixed.after));
            if (fixedPost.artifactId === r.fixed.trained_id) exactFixedIds++;
            fixedReferences++;
          }
          need(origin.artifactId === r.origin_id && retention === r.initial_retention, 'different Python initializer');
          if (r.trained_id === post.artifactId) exactTrainedIds++;
          const nativePin = keep(M.GeometryAdapterArtifact.fromJson(r.trained_payload, r.trained_id, base.baseModelIdentity));
          const native = keep(base.withGeometry(nativePin));
          need(native.dampedPrefixTransportRetention(site) === r.trained_retention, 'lost Python retention');
          if (keyed) {
            const pinnedCtx = keep(native.prefill(Uint32Array.from(prompt), 7 * 12 + stateWords));
            const expected = r.cached_cue_reads;
            need(pinnedCtx.geometryArtifactId === r.trained_id && expected?.length === cues.length,
              'wrong artifact or missing keyed Python cue readings');
            const pinnedReads = cues.map(q => pinnedCtx.readKeyedPrefix(site, q));
            pinnedReads.forEach((row,i) => {
              maxPython = Math.max(maxPython, near(row, expected[i]));
              cachedCueReferences++;
            });
            if (nonneutralReference) {
              nonneutralVjps(pinnedCtx, site, cues.slice(1)).forEach((row,i) => {
                const ref = r.cached_nonneutral_vjps[i];
                need(Array.isArray(ref) && ref.length === row.length && ref.every(Number.isFinite) &&
                  row.every((v,j) => Math.abs(v-ref[j]) <= 3e-5*Math.abs(ref[j])+1e-11),
                'different nonneutral Python VJP');
                nonneutralPinned++;
              });
            }
            if (cueReference) {
              const actual = cueSteps(pinnedCtx, site, cues, pinnedReads);
              actual.forEach((a,i) => {
                const b = r.cached_cue_steps[i];
                need(Array.isArray(b.gradient) && b.gradient.length === a.gradient.length &&
                  b.gradient.every(Number.isFinite), 'invalid Python cue gradient');
                need([b.descent,b.before,b.ascent].every(Number.isFinite) &&
                  b.descent >= 0 && b.descent < b.before && b.before < b.ascent, 'invalid Python cue losses');
                const scale = Math.hypot(...b.gradient);
                need(Number.isFinite(scale) && scale > 0 &&
                  Math.hypot(...Array.from(a.gradient, (v,j) => v-b.gradient[j])) <= 3e-5*scale,
                  'different Python cue gradient');
                for (const k of ['before','descent','ascent']) {
                  need(Math.abs(a[k]-b[k]) <= 3e-5*b.before, 'different Python cue loss: '+k);
                }
                pinnedCueSteps++;
              });
            }
          }
          maxPython = Math.max(maxPython,
            near(before, r.before), near(after, r.after), near(full, r.suffix),
            near([updated], [r.trained_retention]), near(score(native, suffix), r.suffix),
            near([JSON.parse(grad.reportJson()).loss], [r.loss]),
            near(g.gate, r.gradients.gate), near(g.bias, r.gradients.bias),
            near(g.retention_logit, r.gradients.retention_logit));
        }
        cases++;
      } finally { for (const handle of owned.reverse()) handle.free(); }
    }
    need(new Set(beforeRows).size === rotations.length, 'rotation choices collapsed');
  } finally { base.free(); }
  return {trained_cases: cases, max_abs_cached: maxCache, python_bridge: !!python,
    ...(keyed ? {cue_steps_checked: cueStepsChecked, nonneutral_checked: nonneutralChecked} : {}),
    ...(python ? {max_abs_python: maxPython, exact_trained_ids: exactTrainedIds,
      fixed_reference_cases: fixedReferences, exact_fixed_ids: exactFixedIds,
      menu_reference_cases: menuReferences, max_abs_menu: maxMenuError,
      unit_pair_references: pairReferences, exact_unit_pair_ids: exactPairIds,
      ...(keyed ? {pinned_cached_cue_references: cachedCueReferences, pinned_cue_steps: pinnedCueSteps,
        pinned_nonneutral_vjps: nonneutralPinned} : {})} : {})};
}
