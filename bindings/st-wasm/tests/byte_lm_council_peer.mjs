// WASM half of the byte council checkpoint transport test.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

const path = process.argv[2];
const imported = await import(pathToFileURL(path));
const web = typeof imported.default === 'function';
const M = web ? imported : (imported.default ?? imported);
if (web) await M.default({module_or_path: readFileSync(path.replace(/\.js$/, '_bg.wasm'))});
const input = JSON.parse(readFileSync(0, 'utf8'));
const window = Uint8Array.from(input.window);
const other = Uint8Array.from(input.probe);
const scores = Float32Array.from(input.logits);
const responses = input.cases.map(({config, original}) => {
  const model = M.ByteCouncil.fromBytes(Buffer.from(original, 'hex'));
  try {
    assert.deepEqual(JSON.parse(model.configJson()), config);
    const echo = Buffer.from(model.toBytes()).toString('hex');
    assert.equal(echo, original);
    const before = JSON.parse(model.predictJson(window, scores));
    const metrics = JSON.parse(model.observeJson(window, scores, 48));
    assert.equal(metrics.selected_byte, before.selected_byte);
    assert.equal(metrics.observations, 2);
    const updated = Buffer.from(model.toBytes()).toString('hex');
    const after = JSON.parse(model.predictJson(window, scores));
    const probe = JSON.parse(model.predictJson(other, scores));
    return {config, echo, before, updated, after, metrics, probe};
  } finally { model.free(); }
});
process.stdout.write(JSON.stringify(responses));
