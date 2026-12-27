// SPDX-License-Identifier: AGPL-3.0-or-later
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const entry = pathToFileURL(process.argv[2]);
const mod = await import(entry.href);
if (typeof mod.default === 'function') {
    await mod.default({module_or_path:readFileSync(new URL(entry.href.replace(/\.js$/, '_bg.wasm')))});
}
const st = typeof mod.default === 'object' ? mod.default : mod;
const vec = a => new Float32Array(a);
const point = vec([.75, .5]);
const u = 2 ** -24;
const pts = vec([1-u, 2**-12*(1-u), 2**-12, u*(1-u), 3, 4, 0, -0]);
const clipped = st.clipPoincareRows(pts,4,-1);
assert.deepEqual(clipped.slice(0,4),pts.slice(0,4));
assert.equal(pts[4],3);
assert.ok(Math.hypot(...clipped.slice(4))<1);
assert.deepEqual(st.clipPoincareRows(clipped,4,-1),clipped);
const part = vec([2, .125, -.25, 3]).subarray(1,3);
Object.defineProperties(part, {length:{value:0},byteOffset:{value:0},buffer:{value:null}});
assert.deepEqual(st.clipPoincareRows(part,2,-1),vec([.125,-.25]));
const large = new Float32Array(262145);
Object.defineProperty(large,'length',{value:1});
assert.throws(()=>st.clipPoincareRows(large,1,-1),/262144/);
assert.throws(()=>st.poincareDistances(pts,pts,4,-1),/open curvature ball/);
assert.deepEqual([...st.poincareDistances(clipped,clipped,4,-1)],[0,0]);
const distances = [];
for (const k of [-.25,-1,-4]) {
    const x = .25/Math.sqrt(-k);
    const mat = vec([x,0,-x,0,0,0]);
    const d = st.poincareDistances(mat,vec([x,0]),2,k);
    assert.ok(d instanceof Float64Array);
    const expected = 2*Math.atanh(.25)/Math.sqrt(-k);
    assert.equal(d[0],0);
    assert.ok(Math.abs(d[1]-2*expected)<1e-14);
    assert.ok(Math.abs(d[2]-expected)<1e-14);
    assert.deepEqual(d,st.poincareDistances(vec([x,-x,0]),vec([x]),1,k));
    assert.deepEqual(d,st.poincareDistances(mat,vec([x,0,x,0,x,0]),2,k));
    distances.push([...d]);
}
for (const bad of [0,-1,'1',1.5,NaN,4294967297,null,undefined,true]) {
    assert.throws(()=>st.clipPoincareRows(pts,bad,-1));
}
for (const k of [0,1,'-1',false,NaN,Infinity,-Infinity,-1e-100]) {
    assert.throws(()=>st.poincareDistances(point,point,1,k));
}
for (const bad of [[1],new Float64Array([1]),vec([]),vec([NaN]),vec([Infinity])]) {
    assert.throws(()=>st.clipPoincareRows(bad,1,-1));
}
assert.throws(()=>new st.Hypergrad(-1,.1,262145,1));
assert.throws(()=>new st.Hypergrad(-1,.1,4294967295,2));
const tape = new st.Hypergrad(-1,.1,2,1);
const hot = new st.Hypergrad(-1,2**63,1,1);
try {
    hot.accumulateWave(vec([2**64]));
    assert.deepEqual([...hot.gradient()],[2**-64]);
    assert.deepEqual([...hot.applyProjected(vec([0]))],[-.5]);
} finally {
    hot.free();
}
let next;
try {
    assert.deepEqual(tape.applyProjected(point),point);
    tape.accumulateWave(vec([1,0]));
    assert.deepEqual([...tape.gradient()],[.5,0]);
    assert.throws(()=>tape.applyProjected(vec([.5])));
    assert.throws(()=>tape.applyProjected(vec([1,NaN])));
    assert.deepEqual([...tape.gradient()],[.5,0]);
    next = tape.applyProjected(point);
    assert.deepEqual(point,vec([.75,.5]));
    assert.deepEqual(next,vec([.718,.5]));
    assert.deepEqual([...tape.gradient()],[0,0]);
    assert.deepEqual(tape.applyProjected(next),next);
} finally {
    tape.free();
}
const lang = st.encodeZSpaceBatchObject({texts:['\u661f','\u821f','\u661f\u3092\u8fd4\u3059'],
                                        width:8,encoding:'lifted'});
const text = st.poincareDistances(vec(lang.rows.flat()),vec(lang.rows[0]),8,-1);
assert.ok(text[0]===0 && text[1]>0 && text[2]>text[1]);
console.log(JSON.stringify({distances, clipped:[...clipped],next:[...next],text:[...text]}));
