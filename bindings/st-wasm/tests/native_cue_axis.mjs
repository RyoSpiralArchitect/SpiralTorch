export function checkCueAxis(M, fixture, python) {
  const assert = (ok, msg) => {
    if (!ok) throw Error('fitted cue axis: ' + msg);
  };
  const near = (a, b) =>
    assert(
      Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= 1e-12 + 2e-6 * Math.abs(b),
      a + ' vs ' + b,
    );
  const { config } = fixture.cases.find((c) => c.name === 'ordinary/plain'),
    site = 'transformer.h.1.mlp';
  const base = M.NativeCausalLm.fromGpt2(
    config,
    Uint8Array.from(atob(fixture.weights), (x) => x.charCodeAt(0)),
  );
  try {
    const m = base.withKeyedDampedPrefixTransport(
      site,
      '{"rotation":"quarter_turn","retention":0.75,"learnable_retention":false}',
    );
    try {
      const rows = [
        [2, 0, 4, 1],
        [1, 9, 6],
        [3, 4, 1, 9, 2],
        [0, 6, 7],
        [3, 0, 9, 4],
        [6, 4],
      ].map((x) => Uint32Array.from(x));
      const flat = Uint32Array.from(rows.flatMap((x) => Array.from(x))),
        lens = Uint32Array.from(rows, (x) => x.length);
      const targets = Uint32Array.of(7, 1, 8, 3, 2, 4),
        zero = new Float32Array(3);
      const call = (x, l, t, pos = 1, g = 16, cap = 256) =>
        JSON.parse(m.fitTokenCueAxisJson(site, x, l, t, pos, g, cap));
      const fit = call(flat, lens, targets);
      assert(
        fit.examples === rows.length && fit.candidates.length === 6 && fit.skipped_coincident_pairs === 0,
        'bank',
      );
      const key = (r) => [r.position, r.positive_id, r.negative_id].join(':');
      let best = -1,
        selected;
      for (const c of fit.candidates) {
        const r = c.route,
          sum = [0, 0, 0];
        rows.forEach((ids, i) => {
          const p = m.prepareTokenRoutedReadout(site, ids, 256, r.position, r.positive_id, r.negative_id);
          try {
            JSON.parse(p.tokenNllGradientJson(zero, targets[i], 16)).cue_gradient.forEach(
              (v, j) => (sum[j] += v),
            );
          } finally {
            p.free();
          }
        });
        const norm = Math.hypot(...sum) / rows.length;
        near(norm, c.mean_gradient_l2);
        if (norm > best) {
          best = norm;
          selected = key(r);
        }
      }
      assert(key(fit.route) === selected && call(flat, lens, targets, 1, 0).route === null, 'selection');
      for (const bad of [
        () => call(flat, lens, targets, 8),
        () => call(flat, lens, targets, false),
        () => call(flat, lens, targets, 1, NaN),
        () => call(flat, lens, targets, 1, 16, 1),
        () => call(flat.subarray(1), lens, targets),
        () => call(flat, lens, targets.subarray(1)),
        () => call(Array.from(flat), lens, targets),
      ]) {
        let rejected = false;
        try {
          bad();
        } catch {
          rejected = true;
        }
        assert(rejected, 'invalid input accepted');
      }
      const r = fit.route,
        p = m.prepareTokenRoutedReadout(
          site,
          Uint32Array.of(1, 8, 4, 6),
          256,
          r.position,
          r.positive_id,
          r.negative_id,
        );
      try {
        const logits = Array.from(p.logits(Float32Array.of(0.125, -0.375, 0.25), 16));
        if (python !== undefined) {
          assert(
            key(r) === key(python.fit.route) &&
              fit.base_id === python.fit.base_id &&
              fit.geometry_id === python.fit.geometry_id,
            'Python identity or axis',
          );
          assert(
            python.fit.candidates.length === fit.candidates.length &&
              python.logits.length === logits.length,
            'Python shape',
          );
          near(fit.shared_mean_gradient_l2, python.fit.shared_mean_gradient_l2);
          fit.candidates.forEach((c, i) => {
            assert(key(c.route) === key(python.fit.candidates[i].route), 'Python candidate order');
            near(c.mean_gradient_l2, python.fit.candidates[i].mean_gradient_l2);
          });
          logits.forEach((x, i) => near(x, python.logits[i]));
        }
        return { fit, logits, python_bridge: python !== undefined };
      } finally {
        p.free();
      }
    } finally {
      m.free();
    }
  } finally {
    base.free();
  }
}
