// SPDX-License-Identifier: AGPL-3.0-or-later
// node bindings/st-wasm/tests/wave_heads.mjs bindings/st-wasm/pkg
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { run } from "../examples/wave-heads/experiment.mjs";
import { fixture } from "../examples/wave-heads/fixture.mjs";

const pkg = resolve(process.argv[2]);
const st = await import(pathToFileURL(resolve(pkg, "spiraltorch_wasm.js")).href);
const bytes = await readFile(resolve(pkg, "spiraltorch_wasm_bg.wasm"));
await st.default({ module_or_path: bytes });

// Vetoed edits leave no weights to inspect. Compare the actual proposal,
// not just the zero committed step, with an independent call at fixed length.
function checkMatchedProposal({ report, heads, norm, rate, decision }) {
  const { shape, bytes, config } = fixture();
  const model = st.NativeCausalLm.fromGpt2(JSON.stringify(shape), bytes);
  let wave, probe;
  try {
    wave = model.waveAttention(0, JSON.stringify({ ...config, active: report.active }));
    probe = wave.indexedGradients(Uint32Array.of(1, 2, 5), 6, 7);
    const grad = probe.geometryGradient;
    const selected = heads.flatMap(h => [...grad.subarray(3 * h, 3 * h + 3)]);
    const length = Math.hypot(...selected);
    assert.ok(length > 0);
    assert.equal(norm, length);
    const expectedRate = .25 / length;
    assert.equal(rate, expectedRate);
    const expected = wave.stepGuardedIndexedJson(
      Uint32Array.of(1, 2, 5), 6, 7, Uint32Array.of(3, 4, 5), 7, 6,
      Uint32Array.from(heads), expectedRate, 0, 0, 0,
    );
    assert.deepEqual(decision, JSON.parse(expected));
  } finally {
    probe?.free();
    wave?.free();
    model.free();
  }
}

const results = [];
for (const heads of [[0], [1], [0,1]]) {
  for (const matched of [false, true]) {
    for (let mask = 0; mask <= 7; mask++) {
      const result = run(st, { heads, mask, matched });
      const { decision, before, after, report, step, coefficients } = result;
      if (matched && mask) checkMatchedProposal(result);
      else assert.equal(result.rate, .25);
      assert.deepEqual(before.map(x => x.argmax), [7,7,7,7]);
      assert.deepEqual(decision.heads, heads);
      assert.equal(report.qkv_steps, 0);
      assert.equal(report.geometry_steps, Number(decision.accepted));
      assert.equal(report.arms.length, 2 ** report.active.filter(Boolean).length);
      assert.equal(report.arms.at(-1).mask, mask);
      assert.equal(decision.accepted, mask > 0 && heads.length === 1 && heads[0] === 0);
      assert.equal(decision.control_logits_identical, mask === 0 || decision.accepted);
      const contribution = report.margin_contributions.reduce((x, y) => x + y, 0);
      assert.ok(Math.abs((after[0].gap - before[0].gap) - contribution) < 1e-6);
      if (decision.accepted) {
        assert.ok(after[0].gap > before[0].gap);
        assert.equal(result.unchanged[1], true);
        assert.equal(result.unchanged[3], true);
        assert.deepEqual(coefficients.slice(3), [0, 0, 0]);
        if (matched) assert.ok(Math.abs(step - .25) < 1e-6);
      } else {
        assert.deepEqual(after, before);
        assert.equal(step, 0);
      }
      results.push(result);
    }
  }
}
console.log(JSON.stringify(results));
