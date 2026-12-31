// SPDX-License-Identifier: AGPL-3.0-or-later
import { fixture } from "./fixture.mjs";

const spans = new Map([["history", [0, 2]], ["question", [2, 3]], ["all", [0, 3]]]);
const prompt = q => Uint32Array.of(1, 2, q);
const logits = (wave, ids) => wave.logits(ids, 1, ids.length, true);
const sameBytes = (a, b) => {
  const view = x => new Uint8Array(x.buffer, x.byteOffset, x.byteLength);
  const bytes = view(b);
  return a.byteLength === b.byteLength && view(a).every((v, i) => v === bytes[i]);
};
function using(handle, fn) {
  try {
    return fn(handle);
  } finally {
    handle.free();
  }
}

function credit(wave, ids) {
  // One derivative for all three displays. A guard proposal is still
  // evaluated separately and must pass both ordinary deployment checks.
  return using(wave.indexedPartitionGradients(ids, 6, 7, Uint32Array.of(2, 3)), g => {
    const [a, b] = g.rowEnds;
    const all = Array.from(g.geometryGradient), grouped = Array.from(g.spanGeometryGradients);
    if (a !== 2 || b !== 3 || all.length !== 3 || grouped.length !== 6) {
      throw new Error("Unexpected query partition layout");
    }
    return {history: grouped.slice(0, 3), question: grouped.slice(3), all};
  });
}

// Suffix ablation reuses the *trained* prefix. The all-on endpoints must
// agree; the all-off baselines are different interventions.
function probe(wave, prefix, q) {
  const ids = prompt(q), suffix = Uint32Array.of(q);
  const whole = using(wave.probeAtlas(ids, 6, 7), a => JSON.parse(a.reportJson()));
  const local = using(prefix.probeSuffixAtlas(suffix, 6, 7), a => JSON.parse(a.reportJson()));
  const read = logits(wave, ids);
  const cached = using(prefix.withSuffix(suffix), c => c.nextLogits());
  const gap = read[6] - read[7];
  if (!sameBytes(read, cached) || local.fixed_prefix.tokens !== 2 ||
      local.fixed_prefix.serving_id !== wave.servingId ||
      [whole, local].some(x => x.arms.length !== 8 || x.arms.some((a, i) => a.mask !== i) ||
          x.arms[7].contrast.target_minus_alternative !== gap)) {
    throw new Error("Prefix, Atlas and full logits disagree");
  }
  return {query: q, greedy: read.indexOf(Math.max(...read)), gap,
    whole: whole.arms[7].margin_from_zero, suffix: local.arms[7].margin_from_zero,
    maxSuffixDistance: Math.max(...local.arms.map(a => a.fisher_rao_from_zero)),
    wholeMargins: whole.arms.map(a => a.margin_from_zero),
    suffixMargins: local.arms.map(a => a.margin_from_zero)};
}

// One proposal per fresh, zero-initialized wave. Guard decisions and all
// gradient, model and Atlas arithmetic are owned by the Rust implementation.
export function run(st, { query, span, protect, rate }) {
  if (![3, 4].includes(query) || !spans.has(span) || !["repeat", "other"].includes(protect) ||
      ![.01, .05, .1, .2].includes(rate)) throw new RangeError("Unknown experimental condition");
  const { shape, bytes, config } = fixture();
  const ids = prompt(query);
  const hold = protect === "repeat" ? Uint32Array.of(1, 1) : prompt(7 - query);
  return using(st.NativeCausalLm.fromGpt2(JSON.stringify(shape), bytes), model =>
    using(model.waveAttention(0, JSON.stringify(config)), wave => {
      const first = logits(wave, ids), held = logits(wave, hold);
      const old = using(wave.checkpoint(), state => state.payload);
      const gradients = credit(wave, ids);
      const decision = JSON.parse(wave.stepGuardedIndexedJson(ids, 6, 7, hold, 6, 7,
        Uint32Array.of(0), rate, 0, 0, 0, ...spans.get(span)));
      const final = logits(wave, ids);
      const same = using(wave.checkpoint(), state => sameBytes(old, state.payload));
      if (wave.qkvSteps || wave.geometrySteps !== Number(decision.accepted) ||
          same === decision.accepted || (!decision.accepted && !sameBytes(first, final)) ||
          !sameBytes(held, logits(wave, hold)) ||
          gradients[span].some((v, i) => v !== Math.fround(decision.geometry_gradient[i]))) {
        throw new Error("Guard or gradient invariant failed");
      }
      const reads = using(wave.prefill(ids.slice(0, 2), 4096), prefix =>
        [probe(wave, prefix, 3), probe(wave, prefix, 4)]);
      return {query, span, protect, rate, gradients, decision, reads,
        coefficients: Array.from(wave.coefficients), sameCheckpoint: same,
        geometrySteps: wave.geometrySteps, qkvSteps: wave.qkvSteps};
    }));
}
