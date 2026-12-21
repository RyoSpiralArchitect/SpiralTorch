import {assert, rejects} from './byte_lm_boundaries.mjs';

// Both package gates use the exact public request, not a caller's learning data.
export async function publicFeedRequestId(fixture) {
  const raw = fixture?.request_json;
  const request = '529e4b4c9044947a7af6bc87c913aa749ea269c8124f5bc4f023db3115b17430';
  assert(typeof raw === 'string' && raw.length === 13317, 'requires the pinned public feed VJP fixture');
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(raw)));
  assert(Array.from(digest, b => b.toString(16).padStart(2, '0')).join('') === request,
    'requires the pinned public feed VJP fixture');
  return request;
}

// No adapter acquisition or model execution in either package configuration.
export async function feedVjpCpuChecks(M, fixture, gpu) {
  const study = M.ByteCorpusStudy.fromJson(fixture.request_json);
  const name = fixture.case_names[0];
  let touched = 0;
  const trap = {valueOf() { touched++; return 1; }, toString() { touched++; return name; }};
  const select = (...args) => study.selectFeedVjpDiagnostic(...args);
  const geometry = fixture.case_names[1];
  const split = (...args) => study.selectGeometryVjpDiagnostic(geometry, ...args);
  try {
    const selected = split(1, 2172, fixture.checkpoint_json);
    try {
      assert(selected.caseName === geometry && selected.update === 1 && selected.startAfterUpdate === 0 &&
        selected.captureBytes === 2172 && selected.maxBytes === 2172, 'geometry boundary or staging cost');
      assert((typeof selected.runWebGpu === 'function') === gpu, 'geometry run feature mismatch');
      assert((typeof M.ByteCorpusGeometryVjpObservation === 'function') === gpu, 'geometry feature mismatch');
    } finally { selected.free(); }
    await rejects(() => study.selectGeometryVjpDiagnostic(name, 1), 'plain geometry', /geometry case/);
    await rejects(() => split(1, 2171), 'short geometry budget', /budget or shape/);
    await rejects(() => split(1, null, trap), 'geometry checkpoint object', /bounded primitive string/);
    const plan = select(name, 1, 0);
    try {
      assert(plan.caseName === name && plan.update === 1 && plan.block === 0 &&
        plan.startAfterUpdate === 0 && plan.maxBytes === 1024 * 1024, 'selection lost its boundary');
      assert((typeof plan.runWebGpu === 'function') === gpu, 'run method feature mismatch');
      assert((typeof M.ByteCorpusFeedVjpObservation === 'function') === gpu, 'observation feature mismatch');
    } finally { plan.free(); }
    for (const value of [true, '1', new Number(1), NaN, -1, 1.5, 2 ** 32, trap]) {
      await rejects(() => select(name, value, 0), 'update', /update must be/);
      await rejects(() => select(name, 1, value), 'block', /block must be/);
      await rejects(() => select(name, 1, 0, value), 'budget', /max_bytes must be/);
      await rejects(() => split(value), 'geometry update', /update must be/);
      await rejects(() => split(1, value), 'geometry budget', /max_bytes must be/);
    }
    await rejects(() => select(trap, 1, 0), 'coercible name', /bounded primitive string/);
    await rejects(() => select('not-a-case', 1, 0), 'unknown case', /case does not belong/);
    await rejects(() => select(name, 0, 0), 'update zero', /after the saved cursor/);
    await rejects(() => select(name, 1, 2 ** 32 - 1), 'unknown block', /block does not belong/);
    for (const n of [0, 1, 1024 * 1024 + 1]) {
      await rejects(() => select(name, 1, 0, n), 'impossible staging budget', /budget or shape/);
    }
    await rejects(() => select(name, 1, 0, null, trap), 'checkpoint object', /bounded primitive string/);
    assert(touched === 0, 'WASM invoked a JS conversion hook');
    const foreign = M.ByteCorpusStudy.fromJson(fixture.request_json + ' ');
    try {
      await rejects(() => foreign.selectFeedVjpDiagnostic(name, 1, 0, null, fixture.checkpoint_json),
        'checkpoint from a different request', /request identity/);
    } finally { foreign.free(); }
    const imported = select(name, 1, 0, undefined, fixture.checkpoint_json);
    try { assert(imported.startAfterUpdate === 0, 'saved zero cursor'); } finally { imported.free(); }
  } finally { study.free(); }

  if (fixture.selection) {
    const study = M.ByteCorpusStudy.fromJson(fixture.selection.request_json);
    const saved = fixture.selection.checkpoint_jsons[1]; // shared fixture: two completed updates
    let plan;
    try {
      await rejects(() => study.selectFeedVjpDiagnostic(name, 2, 0, null, saved),
        'already completed update', /after the saved cursor/);
      await rejects(() => study.selectGeometryVjpDiagnostic(geometry, 2, null, saved),
        'already completed geometry update', /after the saved cursor/);
      const remaining = study.selectGeometryVjpDiagnostic(geometry, 3, null, saved);
      try { assert(remaining.startAfterUpdate === 2, 'geometry resume cursor'); } finally { remaining.free(); }
      plan = study.selectFeedVjpDiagnostic(name, 3, 0, null, saved);
    } finally { study.free(); }
    try {
      assert(plan.startAfterUpdate === 2 && plan.update === 3, 'selection lost its resume cursor');
    } finally { plan.free(); }
  }
  return 'feed VJP host selection and feature boundary';
}

// The pinned public case has [1, 2, 2] inputs and a three-stage feed graph.
// Retain the raw trace even when this smoke rejects it.
export function checkPublicFeedTrace(graph) {
  assert(graph?.schema === 'spiraltorch.graph.normalized_linear_vjp.v1' &&
    graph.diagnostic_only === true && graph.release_ready === false &&
    graph.value_encoding === 'f32_raw_u32_bits' && graph.after_submission === 'copies_submitted' &&
    JSON.stringify(graph.input_shape) === '[1,2,2]' && graph.hidden === 2 && graph.stages === 3 &&
    graph.submitted_bytes === 204 && graph.planned_bytes === 204, 'wrong feed trace layout');
  // One initial validation batch followed by training on the initial weights.
  assert(graph.graph_forward === '2' && graph.graph_input_generation === '2' &&
    graph.graph_revision === '1' && graph.graph_backwards_before === '0' &&
    graph.graph_backward === '1', 'wrong feed trace clocks');
  function phase(capture, sizes) {
    const words = capture?.words;
    assert(capture?.status === 'read' && words && typeof words === 'object' &&
      !Array.isArray(words) && Object.keys(words).length === Object.keys(sizes).length,
      'missing or unexpected feed trace fields');
    for (const [name, length] of Object.entries(sizes)) {
      const span = words[name];
      assert(Object.hasOwn(words, name) && Array.isArray(span) && span.length === length,
        'invalid feed trace span: ' + name);
      for (const word of span) {
        assert(Number.isInteger(word) && word >= 0 && word <= 0xffffffff, 'invalid u32: ' + name);
        assert(name.includes('guard') ? word === 0 : (word & 0x7f800000) !== 0x7f800000,
          'nonzero guard or non-finite value: ' + name);
      }
    }
  }
  phase(graph.before, {feed_bound_input: 4, normalized_input: 4, norm_gain: 2, norm_bias: 2,
    up_weight: 4, up_bias: 2, preactivation: 4, forward_guards: 7});
  phase(graph.after, {incoming_cotangent: 4, affine_delta: 4, weight_gradient: 4,
    bias_gradient: 2, backward_guards: 7, graph_vjp_guard: 1});
  for (const name of ['norm_gain', 'norm_bias', 'up_weight', 'up_bias']) {
    assert(graph.before.words[name].every(word => word === 0x3dcccccd),
      'expected the pinned f32(0.1) parameters: ' + name);
  }
}

// Deliberately not called by the Node qualification. Only the public byte_lm_fixture.py
// request is accepted: two cases, two updates each, no resume, no retries.
export async function checkFeedVjpDeviceOnce(M, fixture, {allowWebGpu, saveOutcome, saveTrace} = {}) {
  if (allowWebGpu !== true || typeof saveOutcome !== 'function' || typeof saveTrace !== 'function') {
    throw Error('explicit WebGPU opt-in and outcome/trace sinks required');
  }
  // The caller can replace fixture.request_json while the digest is pending.
  const raw = fixture?.request_json;
  const request = await publicFeedRequestId({request_json: raw});
  const study = M.ByteCorpusStudy.fromJson(raw);
  const name = 'plain';
  let plan;
  try {
    assert(study.requestSha256 === request && study.totalUpdates === 2, 'Rust study identity or cursor differs');
    plan = study.selectFeedVjpDiagnostic(name, 1, 0, 204);
  } finally { study.free(); }
  let pending;
  try { pending = plan.runWebGpu(); } finally { plan.free(); }
  const observation = await pending;
  try {
    const initial = observation.runOutcomeJson;
    await saveOutcome(initial);
    const outcome = JSON.parse(initial);
    assert(outcome.schema === 'spiraltorch.byte_feed_vjp_observation.v1' &&
      outcome.request_sha256 === request && outcome.case === name && outcome.requested_before_update === 1 &&
      outcome.selected_block === 0 && outcome.start_after_update === 0 && outcome.release_ready === false &&
      outcome.resume_checkpoint_json_sha256 === null && outcome.max_capture_bytes === 204 &&
      outcome.boundary === 'before_and_after_selected_feed_graph_backward_before_optimizer',
      'wrong study boundary');
    const report = observation.reportJson;
    assert(outcome.report === undefined ? report === undefined :
      typeof report === 'string' && JSON.stringify(JSON.parse(report)) === JSON.stringify(outcome.report),
      'completed report differs from outcome');
    const data = await observation.readDiagnosticJson();
    await saveTrace(data);
    assert(observation.runOutcomeJson === initial, 'read changed the original outcome');
    await rejects(() => observation.readDiagnosticJson(), 'second read', /already consumed/);
    const trace = JSON.parse(data);
    assert(trace.schema === 'spiraltorch.byte_feed_vjp.v1' && trace.request_sha256 === request &&
      trace.case === name && trace.update === 1 && trace.block === 0 && trace.release_ready === false &&
      trace.parameter_revision === '0' && trace.start_after_update === 0 &&
      trace.resume_checkpoint_json_sha256 === null && trace.diagnostic_only === true &&
      trace.value_encoding === 'f32_raw_u32_bits',
      'trace and outcome were not for the same selection');
    assert(outcome.status === 'completed' && outcome.all_cases_completed === true &&
      outcome.capture_status === 'copies_submitted' && outcome.after_capture_status === 'copies_submitted' &&
      outcome.report.cases.length === 2 && outcome.report.cases.every(c => c.training.length === 2),
      'full study required by this smoke');
    checkPublicFeedTrace(trace.graph);
  } finally { observation.free(); }
}
