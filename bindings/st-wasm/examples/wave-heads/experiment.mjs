// SPDX-License-Identifier: AGPL-3.0-or-later
import { fixture } from "./fixture.mjs";

const inputs = [[1, 2, 5], [3, 4, 5], [2, 1, 5], [4, 3, 5]].map(row => Uint32Array.from(row));
const read = wave => inputs.map(ids => wave.logits(ids, 1, ids.length, true));

function summary(row, i) {
  const peak = Math.max(...row);
  const target = 6 + (i % 2);
  return {
    argmax: row.indexOf(peak),
    gap: row[target] - row[13 - target],
    nll: peak - row[target] + Math.log(row.reduce((total, x) => total + Math.exp(x - peak), 0)),
  };
}

function identical(a, b) {
  const bytes = x => new Uint8Array(x.buffer, x.byteOffset, x.byteLength);
  const right = bytes(b);
  return a.byteLength === b.byteLength && bytes(a).every((v, i) => v === right[i]);
}

// Each arm starts from a zero coefficient table. Only Rust decides whether
// the proposed intervention is committed. Never synthesize a rejected state.
export function run(st, { heads, mask, matched }) {
  const { shape, bytes, config } = fixture();
  const active = [1, 2, 4].map(bit => Boolean(mask & bit));
  const model = st.NativeCausalLm.fromGpt2(JSON.stringify(shape), bytes);
  let wave, gradient, atlas;
  try {
    wave = model.waveAttention(0, JSON.stringify({ ...config, active }));
    const first = read(wave);
    gradient = wave.indexedGradients(inputs[0], 6, 7);
    const selected = gradient.geometryGradient.filter((_, i) => heads.includes(Math.floor(i / 3)));
    const norm = Math.hypot(...selected);
    const rate = matched && norm > 0 ? 0.25 / norm : 0.25;
    const decision = JSON.parse(wave.stepGuardedIndexedJson(
      inputs[0], 6, 7, inputs[1], 7, 6, Uint32Array.from(heads), rate, 0, 0, 0,
    ));
    const final = read(wave);
    const unchanged = first.map((row, i) => identical(row, final[i]));
    if (!unchanged[1] || (!decision.accepted && !unchanged.every(Boolean)) ||
        wave.geometrySteps !== Number(decision.accepted) || wave.qkvSteps !== 0) {
      throw new Error("Unexpected state after the guarded step");
    }
    atlas = wave.probeAtlas(inputs[0], 6, 7);
    const report = JSON.parse(atlas.reportJson());
    const before = first.map(summary), after = final.map(summary);
    if (report.arms.at(-1).mask !== mask ||
        report.arms.at(-1).contrast.greedy_id !== after[0].argmax) {
      throw new Error("Atlas and the deployed logits disagree");
    }
    return {
      mask, heads, matched, rate, norm, before, after, unchanged, decision, report,
      coefficients: Array.from(wave.coefficients), step: Math.hypot(...wave.coefficients),
    };
  } finally {
    atlas?.free();
    gradient?.free();
    wave?.free();
    model.free();
  }
}
