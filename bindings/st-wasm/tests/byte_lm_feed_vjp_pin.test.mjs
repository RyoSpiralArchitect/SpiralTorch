import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {checkFeedVjpDeviceOnce, checkPublicFeedTrace, publicFeedRequestId} from './byte_lm_feed_vjp.mjs';

const fixture = JSON.parse(execFileSync(process.env.PYTHON || 'python3',
  ['-ISB', fileURLToPath(new URL('./byte_lm_fixture.py', import.meta.url))], {encoding: 'utf8'}));
const pin = '529e4b4c9044947a7af6bc87c913aa749ea269c8124f5bc4f023db3115b17430';
const untouched = new Proxy({}, {get() { assert.fail('refusal must precede package or sink access'); }});
const sinks = {allowWebGpu: true, saveOutcome: () => assert.fail(), saveTrace: () => assert.fail()};

test('real public request has the fixed identity used by both gates', async () => {
  assert.equal(await publicFeedRequestId(fixture), pin);
});

test('a read receipt and 204 claimed bytes do not replace the two raw phases', () => {
  const zeros = n => Array(n).fill(0);
  const weights = n => Array(n).fill(0x3dcccccd);
  const complete = {
    schema: 'spiraltorch.graph.normalized_linear_vjp.v1', diagnostic_only: true, release_ready: false,
    value_encoding: 'f32_raw_u32_bits', after_submission: 'copies_submitted',
    input_shape: [1, 2, 2], hidden: 2, stages: 3, submitted_bytes: 204, planned_bytes: 204,
    graph_forward: '2', graph_input_generation: '2', graph_revision: '1',
    graph_backwards_before: '0', graph_backward: '1',
    before: {status: 'read', words: {
      feed_bound_input: zeros(4), normalized_input: zeros(4), norm_gain: weights(2),
      norm_bias: weights(2), up_weight: weights(4), up_bias: weights(2), preactivation: zeros(4),
      forward_guards: zeros(7),
    }},
    after: {status: 'read', words: {
      incoming_cotangent: zeros(4), affine_delta: zeros(4), weight_gradient: zeros(4),
      bias_gradient: [0x80000000, 0xbf800000], backward_guards: zeros(7), graph_vjp_guard: [0],
    }},
  };
  checkPublicFeedTrace(complete);
  for (const damage of [
    g => { delete g.before.words; },
    g => { delete g.after.words; },
    g => { delete g.before.words.norm_gain; },
    g => { delete g.graph_backward; },
    g => { g.graph_forward = g.graph_input_generation = '9'; },
    g => g.after.words.affine_delta.pop(),
    g => { g.before.words.up_weight[0] = 2 ** 32; },
    g => { g.after.words.weight_gradient[0] = 1.5; },
    g => { g.before.words.preactivation[0] = 0xff800000; },
    g => { g.before.words.forward_guards[1] = 1; },
    g => { g.after.words.backward_guards[6] = 1; },
    g => { g.after.words.graph_vjp_guard[0] = 1; },
  ]) {
    const graph = structuredClone(complete);
    damage(graph);
    assert.throws(() => checkPublicFeedTrace(graph), /feed trace|invalid u32|nonzero guard/);
  }
  for (const name of ['norm_gain', 'norm_bias', 'up_weight', 'up_bias']) {
    const graph = structuredClone(complete);
    graph.before.words[name][0] = 0;
    assert.throws(() => checkPublicFeedTrace(graph), /pinned f32/);
  }
});

test('a missing opt-in rejects before inspecting even the request', async () => {
  await assert.rejects(checkFeedVjpDeviceOnce(untouched, untouched), /explicit WebGPU opt-in/);
});

test('only the checked string reaches the package even if the caller changes the fixture', async () => {
  const input = {request_json: fixture.request_json};
  let received;
  const boundary = {ByteCorpusStudy: {fromJson(raw) {
    received = raw;
    throw Error('stop before parsing or acquiring a device');
  }}};
  const pending = checkFeedVjpDeviceOnce(boundary, input, sinks);
  input.request_json = 'replacement during digest';
  await assert.rejects(pending, /stop before parsing/);
  assert.equal(received === fixture.request_json, true, 'package did not get the verified request');
});

for (const [name, raw] of [
  ['wrong size', fixture.request_json + ' '],
  ['same size, other bytes', fixture.request_json.replace('plain', 'plaiN')],
]) {
  test(name + ' rejects before using the package or writing results', async () => {
    assert.notEqual(raw, fixture.request_json);
    if (name.startsWith('same size')) assert.equal(raw.length, fixture.request_json.length);
    await assert.rejects(publicFeedRequestId({request_json: raw}), /pinned public feed VJP fixture/);
    await assert.rejects(checkFeedVjpDeviceOnce(untouched, {request_json: raw}, sinks),
      /pinned public feed VJP fixture/);
  });
}
