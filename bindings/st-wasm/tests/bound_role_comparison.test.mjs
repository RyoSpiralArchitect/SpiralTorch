import assert from 'node:assert/strict';
import test from 'node:test';
import {BoundRoleGenerationComparison as Comparison} from '../examples/bound-role-comparison.mjs';

function fixture(fail = '', onOpen = () => {}) {
  const opened = [], released = [], inputs = [];
  const role = id => {
    if (fail === 'role-' + id) throw Error(fail);
    return {
      artifactId: id, free() { released.push('role-' + id); },
      generator(view, prompt, config) {
        if (fail === id) throw Error(fail);
        onOpen(id);
        inputs.push([id, [...prompt], config]);
        let step = 0;
        opened.push(id);
        return {
          get finished() { return step === (id === 'observed' ? 1 : 3); },
          stepJson() { return JSON.stringify({token_id: ++step}); },
          stepWithLogits() {
            return [JSON.stringify({token_id: ++step}), Float32Array.of(step, -step)];
          },
          free() { released.push('cursor-' + id); },
        };
      },
    };
  };
  const base = {withContentContrast: () => role('only'), withObservedContentPrefix: () => role('scheduled'),
    withContentOutputScope: scope => role(scope === 'vocabulary' ? 'dense' : 'observed')};
  return {base, opened, released, inputs};
}
const view = {tokenCount: 2}, prompt = Uint32Array.of(1, 2);
const cfg = '{"seed":18446744073709551611}';

test('preserves common config and unequal EOS lengths; no phantom decisions', () => {
  const f = fixture(), c = new Comparison(f.base, 1);
  const rows = [...c.steps(view, prompt, cfg)];
  assert.equal(rows.length, 3);
  assert.deepEqual(rows.map(r => r.observed?.token_id ?? null), [1, null, null]);
  assert.deepEqual(rows.map(r => r.scheduled.token_id), [1, 2, 3]);
  assert.equal(f.inputs.length, 4);
  for (const [, p, text] of f.inputs) { assert.deepEqual(p, [...prompt]); assert.equal(text, cfg); }
  assert.equal(f.released.length, 4);
  c.free(); c.free(); assert.equal(f.released.length, 8);
  assert.throws(() => [...c.steps(view, prompt, cfg)], /freed/);
});

test('partial construction, an invalid cursor, or a stopped consumer releases owned handles', () => {
  const bad = fixture('role-observed');
  assert.throws(() => new Comparison(bad.base, 1), /role-observed/);
  assert.deepEqual(bad.released, ['role-only', 'role-dense']);
  const fail = fixture('observed'), c = new Comparison(fail.base, 1);
  assert.throws(() => [...c.steps(view, prompt, cfg)], /observed/);
  assert.deepEqual(fail.released, ['cursor-only', 'cursor-dense']);
  c.free();
  const f = fixture(), early = new Comparison(f.base, 1);
  assert.throws(() => [...early.steps(view, Uint32Array.of(1), cfg)], /prompt/);
  assert.deepEqual(f.opened, []);
  const it = early.steps(view, prompt, cfg); it.next(); it.return();
  assert.equal(f.released.length, 4);
  early.free();
});

test('optional score capture advances exactly once and keeps shorter arms null', () => {
  const f = fixture(), c = new Comparison(f.base, 1);
  try {
    const rows = [...c.stepsWithLogits(view, prompt, cfg)];
    assert.deepEqual(rows.map(r => r.observed?.report.token_id ?? null), [1, null, null]);
    assert.deepEqual(rows.map(r => [...r.dense.logits]), [[1, -1], [2, -2], [3, -3]]);
    assert.equal(f.released.length, 4);
  } finally { c.free(); }
});

test('snapshots a prompt before native allocation can detach its backing buffer', () => {
  const source = Uint32Array.of(4, 9);
  const f = fixture('', id => {
    if (id === 'only') structuredClone(source.buffer, {transfer: [source.buffer]});
  });
  const c = new Comparison(f.base, 1);
  try {
    assert.equal([...c.steps(view, source, cfg)].length, 3);
    assert.equal(source.byteLength, 0);
    for (const [, p] of f.inputs) assert.deepEqual(p, [4, 9]);
  } finally { c.free(); }
});
