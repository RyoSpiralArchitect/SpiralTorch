// SPDX-License-Identifier: AGPL-3.0-or-later
// node bindings/st-wasm/tests/wave_memory.mjs bindings/st-wasm/pkg
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { fixture } from "../examples/wave-memory/fixture.mjs";
import { run } from "../examples/wave-memory/experiment.mjs";

const pkg = resolve(process.argv[2]);
const st = await import(pathToFileURL(resolve(pkg, "spiraltorch_wasm.js")).href);
await st.default({ module_or_path: await readFile(resolve(pkg, "spiraltorch_wasm_bg.wasm")) });
const { shape, config, bytes } = fixture();
const sha = createHash("sha256").update(bytes).digest("hex");
const cases = [];
for (const query of [3, 4]) {
  for (const protect of ["repeat", "other"]) {
    for (const rate of [.01, .05, .1, .2]) {
      const row = ["history", "question", "all"].map(span => run(st, { query, span, protect, rate }));
      const [history, question, all] = row;
      for (const record of row) {
        const { gradients, decision, reads, sameCheckpoint } = record;
        assert.deepEqual(gradients, all.gradients);
        assert.equal(decision.accepted, !sameCheckpoint);
        assert.equal(decision.accepted, decision.edit_improved && decision.control_logits_identical);
        assert.equal(decision.edit_before.greedy_id, 7);
        const live = decision.accepted ? decision.edit_candidate : decision.edit_before;
        assert.equal(reads[query - 3].gap, live.target_minus_alternative);
        assert.equal(reads[query - 3].greedy, live.greedy_id);
        assert(gradients.history[1] > 0);
        if (query === 3) assert.equal(Math.abs(gradients.question[1]), 0);
        else assert(gradients.question[1] < 0);
        if (protect === "other") assert.equal(reads[4 - query].whole, 0);
      }
      if (query === 3) {
        assert.deepEqual(history.coefficients, all.coefficients);
        assert(!question.decision.accepted);
        if (rate === .05 && protect === "repeat") {
          const [balanced, near] = history.reads;
          assert.equal(balanced.greedy, 6);
          assert.equal(balanced.maxSuffixDistance, 0);
          assert(balanced.whole > 0 && near.whole > 0 && near.suffix < 0);
        }
      }
      cases.push(...row);
    }
  }
}
assert.equal(cases.length, 48);
console.log(JSON.stringify({ shape, config, sha, cases }));
