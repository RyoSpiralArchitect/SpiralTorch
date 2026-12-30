// Pipe repetition_scope.py into this script with the generated Node.js module as argv[2].
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const wasm = require(path.resolve(process.argv[2]));
const records = JSON.parse(fs.readFileSync(process.argv[3] || 0, "utf8"));
assert.equal(records.length, 60);
assert(records.some(({ expected: r }) => r.active_position_count && r.excluded_position_count));
assert(records.some(({ expected: r }) => r.denominator && !r.active_position_count));
for (const mode of ["Json", "Object"]) {
  const call = request => mode === "Json"
    ? JSON.parse(wasm.zspaceRepetitionScopeJson(JSON.stringify(request)))
    : wasm.zspaceRepetitionScopeObject(request);
  for (const { request, expected } of records) {
    assert.deepEqual(call(request), expected);
  }
  const { request } = records[0];
  for (const fields of [
    { normalization: "automatic" }, { positions: [] }, { request: [] },
    { filter: { kind: "exempt_target", token_id: true } },
    { filter: { kind: "target_mask", penalty_mask: [[true, false, false, false, false, false]] } },
    { filter: { kind: "target_mask", penalty_mask: [[0, 0, 0, 0, 0, 0]] } },
  ]) assert.throws(() => call({ ...request, ...fields }));
}
console.log("60 native cases matched both wasm32 interfaces; 12 invalid requests rejected");
