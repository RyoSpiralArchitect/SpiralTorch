// SPDX-License-Identifier: AGPL-3.0-or-later
// node zspace_text.mjs path/to/spiraltorch_wasm.js
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const entry = pathToFileURL(process.argv[2]);
const mod = await import(entry.href);
if (typeof mod.default === 'function') {
    await mod.default({module_or_path:readFileSync(new URL(entry.href.replace(/\.js$/, '_bg.wasm')))});
}
const st = typeof mod.default === 'object' ? mod.default : mod;
const spec = {texts:['abc\u304b\u3099','abc\u304b','abc\u304c'],width:8};
const probe = st.inspectZSpaceTextsObject(spec);
assert.deepEqual(probe, JSON.parse(st.inspectZSpaceTextsJson(JSON.stringify(spec))));
assert.deepEqual(probe.prefix_collisions, [[0,1]]);
assert.deepEqual(probe.overflow, [{index:0,suffix:'\u3099'}]);
assert.equal(probe.coordinate_collisions, null);
assert.throws(() => st.encodeZSpaceBatchObject(spec), /text 0 needs 10/);
const nfc = {...spec,normalization:'nfc'};
const out = st.encodeZSpaceBatchObject(nfc);
assert.deepEqual(out, JSON.parse(st.encodeZSpaceBatchJson(JSON.stringify(nfc))));
assert.deepEqual(out.report.widths,[8,8,8]);
assert.deepEqual(out.report.coordinate_collisions,[[0,2]]);
assert.deepEqual(out.rows[0],out.rows[2]);
const nfkc = {texts:['room\u2460','room1','A','\u3041'],width:10,normalization:'nfkc'};
const aliases = st.encodeZSpaceBatchObject(nfkc);
assert.deepEqual(aliases.report.normalized_collisions, [[0,1]]);
assert.deepEqual(aliases.report.coordinate_collisions, [[0,1],[2,3]]);
assert.ok(aliases.rows[2].slice(2).every(v=>v===0));
const words = {texts:['\u661f','\u821f','\u661f\u3092\u8fd4\u3059','\u821f\u3092\u8fd4\u3059',
                     'a\u0301','\u00e1','\u{10ffff}','ABC'],width:8,normalization:'nfc'};
assert.deepEqual(st.inspectZSpaceTextsObject(words).symbol_collisions,[[0,1],[2,3],[4,5]]);
const request = {...words,encoding:'lifted'};
for (const [key, value] of Object.entries({
    encoding: 'lifted', normalization: 'nfc', curvature: -2, temperature: 2,
})) {
    const base = {texts: words.texts, width: words.width};
    const hidden = Object.defineProperty({...base}, key, {value});
    const inherited = Object.assign(Object.create({[key]: value}), base);
    assert.throws(() => st.inspectZSpaceTextsObject(hidden));
    assert.throws(() => st.encodeZSpaceBatchObject(inherited));
}
const lifted = st.encodeZSpaceBatchObject(request);
assert.deepEqual(lifted, JSON.parse(st.encodeZSpaceBatchJson(JSON.stringify(request))));
assert.deepEqual(lifted.report.symbol_collisions,[[4,5]]);
assert.deepEqual(lifted.report.coordinate_collisions,[[4,5]]);
assert.equal(lifted.report.encoding,'lifted');
assert.throws(() => st.encodeZSpaceBatchObject({...request,texts:['\u661f\u661f'],temperature:2e38}),
              /language_wave_spectrum/);
for (const extra of [{texts:[]},{texts:['']},{width:3},{temperature:0},{truncate:true},
                     {normalization:{nfkc:null}},{encoding:{lifted:null}},{encoding:'lift'}]) {
    assert.throws(() => st.inspectZSpaceTextsObject({...spec,...extra}));
}
for (const invalid of ['\ud800','\udfff','\ud800x']) {
    assert.throws(() => st.inspectZSpaceTextsObject({texts:[invalid], width:2}));
    const raw = '{"texts":["' + invalid + '"],"width":2}';
    assert.throws(() => st.inspectZSpaceTextsJson(raw), /unpaired UTF-16 surrogate/);
}
assert.deepEqual(st.inspectZSpaceTextsObject({texts:['A'.repeat(65537)],width:2}).widths,[131074]);
assert.equal(st.inspectZSpaceTextsObject({texts:Array(512).fill('\0'.repeat(86)),width:172}).overflow.length,0);
assert.throws(() => st.inspectZSpaceTextsObject({texts:['A'.repeat(262145)],width:2}), /budget/);
assert.deepEqual(st.inspectZSpaceTextsObject({texts:['\ud83c\udf4e'],width:2}).widths,[2]);
if (process.argv.includes('--json')) console.log(JSON.stringify({nfc:out, nfkc:aliases, lifted}));
else console.log('Z-space text: overflow, normalization, exact aliases and padding passed.');
