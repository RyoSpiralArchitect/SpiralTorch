// Shared Node/browser checks against generated package exports, not a JS mock.
export function assert(value, message) {
  if (!value) throw Error(message);
}

export async function rejects(run, message, expectedError) {
  try { await run(); } catch (error) {
    if (expectedError) assert(expectedError.test(String(error)), `wrong rejection for ${message}: ${error}`);
    return;
  }
  throw Error(`accepted invalid input: ${message}`);
}

export async function cpuChecks(M, fixture) {
  const checks = [];
  const bad = async (name, run, expected) => { await rejects(run, name, expected); checks.push(name); };
  let coercions = 0;
  const trap = {toString() { coercions++; return fixture.request_json; }};
  for (const value of [null, true, 1, {}, trap, new String(fixture.request_json)]) {
    await bad('non-string study', () => M.ByteCorpusStudy.fromJson(value), /bounded primitive string/);
  }
  await bad('ASCII ingress budget', () => M.ByteCorpusStudy.fromJson(' '.repeat(64 * 1024 * 1024 + 1)), /bounded primitive string/);
  await bad('UTF8 ingress budget', () => M.ByteCorpusStudy.fromJson('\u3042'.repeat(24 * 1024 * 1024)), /exceeds WASM ingress budget/);
  for (const surrogate of ['\ud800', '\udfff', '\ud800x']) {
    // This is otherwise-valid JSON; lossy replacement must not admit a renamed case.
    const invalid = fixture.request_json.replace(fixture.case_names[0], fixture.case_names[0] + surrogate);
    await bad('unpaired surrogate', () => M.ByteCorpusStudy.fromJson(invalid), /unpaired UTF-16 surrogate/);
  }
  const study = M.ByteCorpusStudy.fromJson(fixture.request_json);
  assert(Object.getOwnPropertyDescriptor(M.ByteCorpusStudy.prototype, 'gradientClipRecipeJson')?.set === undefined,
    'clipping recipe must be read-only');
  const original = JSON.parse(fixture.request_json);
  const tiny = JSON.parse(fixture.request_json);
  for (const row of tiny.cases) row.parameters[0].values[0] = -1e-50;
  await rejects(() => M.ByteCorpusStudy.fromJson(JSON.stringify(tiny)),
    'nonzero input weight rounded away', /model parameter underflows float32/);
  const expectedClip = original.gradient_clip ?? {kind: 'disabled.v1'};
  const actualClip = JSON.parse(study.gradientClipRecipeJson);
  assert(actualClip.kind === expectedClip.kind &&
    (actualClip.kind === 'disabled.v1' || actualClip.max_norm === Math.fround(expectedClip.max_norm)),
    'Rust clipping metadata differs');
  // Fresh synthetic requests test metadata; never re-encode a retained model/checkpoint.
  for (const policy of [{kind: 'disabled.v1'}, {kind: 'active_global_l2.v1', max_norm: .01}]) {
    const request = {...original, schema: 'spiraltorch.byte_corpus.request.v10',
      design_schema: original.design_schema ?? original.schema,
      optimizer: {kind: 'stateless_sgd.v1'}, gradient_clip: policy};
    const clipped = M.ByteCorpusStudy.fromJson(JSON.stringify(request));
    const actual = JSON.parse(clipped.gradientClipRecipeJson);
    assert(actual.kind === policy.kind && (actual.kind === 'disabled.v1' || actual.max_norm === Math.fround(.01)),
      'v10 clipping recipe did not roundtrip through Rust');
    clipped.free();
    await bad('null clipping recipe', () => M.ByteCorpusStudy.fromJson(JSON.stringify({...request, gradient_clip: null})));
    await bad('legacy request cannot ignore clipping', () => M.ByteCorpusStudy.fromJson(JSON.stringify({
      ...request, schema: 'spiraltorch.byte_corpus.request.v9'})));
  }
  checks.push('Rust-owned explicit clipping metadata');
  const checkpoint = study.checkpointFromJson(fixture.checkpoint_json);
  const same = JSON.parse(study.compareCheckpoints(checkpoint, checkpoint));
  assert(same.state_bits_equal && same.training.compared === 0 && same.geometry.compared > 0,
    'identical study boundaries differ');
  // Only alter a synthetic evaluation; keep the model strings opaque.
  const modified = JSON.parse(fixture.checkpoint_json);
  modified.cases[1].validation[0].batch_losses[0] = 0.25;
  const changed = study.checkpointFromJson(JSON.stringify(modified));
  const diff = JSON.parse(study.compareCheckpoints(checkpoint, changed));
  changed.free();
  assert(!diff.state_bits_equal && diff.model_json_differences === 0 &&
    diff.validation.differing === 1 && diff.validation.first.case_index === 1 &&
    diff.validation.first.revision === 0 && diff.validation.first.batch_index === 0,
    'lost a validation-only difference');
  checks.push('Rust all-case checkpoint comparison');
  modified.cases[1].validation[0].batch_losses[0] = 'testword';
  const loss = word => study.checkpointFromJson(JSON.stringify(modified).replace('"testword"', word));
  for (const word of ['1e-50', '-1e-50', '1e-400', '-1E-400']) {
    await bad('erased checkpoint loss', () => loss(word), /cross entropy underflows float32/);
  }
  const zero = loss('0');
  for (const word of ['-0e-500', '1.401298464324817e-45']) {
    const other = loss(word);
    const delta = JSON.parse(study.compareCheckpoints(zero, other));
    other.free();
    assert(delta.validation.differing === 1 && delta.validation.first.case_index === 1,
      'lost the sign or subnormal value of a checkpoint loss');
  }
  zero.free();
  const selectedCase = fixture.case_names[0];
  study.validateRetainedAdvance(selectedCase, 2);
  for (const update of [0, 1, 3, -1, 1.5, NaN, true, '2']) {
    await bad('invalid retained advance cursor', () => study.validateRetainedAdvance(selectedCase, update));
  }
  await bad('unknown retained case', () => study.validateRetainedAdvance('unknown', 2), /unknown retained/);
  await bad('non-string retained case', () => study.validateRetainedAdvance(trap, 2), /bounded primitive string/);
  const initial = JSON.parse(study.caseCheckpointJson(checkpoint, selectedCase));
  assert(initial.attempted_revision === '0', 'wrong selected owner revision');
  await bad('unknown owner', () => study.caseCheckpointJson(checkpoint, 'unknown'), /unknown study case/);
  checks.push('Rust retained advance selection and owner export');
  const comparison = fixture.forward_parameters;
  assert(study.forwardComparisonCaptureBytes(selectedCase) === JSON.parse(comparison.capture_json).captured_bytes,
    'Rust graph sizing differs from the saved capture');
  await bad('unknown comparison case', () => study.forwardComparisonCaptureBytes('unknown'), /unknown forward comparison/);
  await bad('non-string comparison case', () => study.forwardComparisonCaptureBytes(trap), /bounded primitive string/);
  const compare = (capture) => study.compareForwardParameters(checkpoint,
    comparison.observation_json, comparison.expected_sha256, comparison.outcome_json, capture);
  const difference = JSON.parse(compare(comparison.capture_json));
  assert(difference.reference_relation === 'same_cursor_reference' && difference.run_status === 'error' &&
    difference.execution_counts.submitted_forward === '2' &&
    difference.execution_counts.submitted_backwards_at_capture === '0' &&
    difference.execution_counts.graph_parameter_revision === '1' &&
    difference.release_ready === false && difference.word_differences === 1 &&
    difference.mismatches.length === 1 && difference.mismatches[0].model_slot === 4 &&
    difference.mismatches[0].parameter === 'block.0.qkv.weight' &&
    difference.mismatches[0].first_flat_index === 3 &&
    JSON.stringify(difference.direct_model_slots_not_compared) === '[0,1]',
  'Rust forward binding comparison missed the synthetic QKV bit');
  const qkv = difference.initial_word_counts[2];
  assert(qkv.model_slot === 4 && qkv.all_equal === 11 && qkv.only_bound_differs === 1 &&
    qkv.only_initial_differs === 0 && qkv.only_reference_differs === 0 && qkv.all_distinct === 0,
  'Revision-zero reference must match the initial QKV words');
  await bad('changed capture bytes', () => compare(comparison.capture_json + ' '), /files differ/);
  const swapped = fixture.swapped_qkv_axes;
  const compareLoss = (data, capture = data.capture_json) => study.compareForwardLoss(
    data.observation_json, data.expected_sha256, data.outcome_json, capture);
  const reference = JSON.parse(compareLoss(fixture.forward_loss));
  assert(reference.before_update === 1 && reference.comparison.rows === 2 &&
    reference.comparison.cpu_ce_f32_bits === 0x40b17218 &&
    reference.comparison.reported_ce === 1.25 && !reference.comparison.same_f32_bits &&
    !reference.release_ready, 'unexpected Rust loss comparison');
  assert(JSON.parse(compareLoss(comparison)).comparison === null, 'invented a completed loss');
  await bad('repinned loss QKV axes', () => compareLoss(swapped), /activation layout/);
  await bad('coercible loss capture', () => compareLoss(comparison, trap), /bounded primitive string/);
  checks.push('host loss from saved graph and exact embedded report');
  await bad('repinned QKV with swapped axes', () => study.compareForwardParameters(checkpoint,
    swapped.observation_json, swapped.expected_sha256, swapped.outcome_json, swapped.capture_json),
  /activation layout/);
  await bad('coercible capture', () => compare(trap), /bounded primitive string/);
  const foreign = M.ByteCorpusStudy.fromJson(fixture.request_json + ' ');
  const foreignCheckpoint = /checkpoint schema, request identity, cursor or case count differs/;
  await bad('foreign checkpoint request', () => foreign.checkpointFromJson(fixture.checkpoint_json), foreignCheckpoint);
  await bad('foreign owner export', () => foreign.caseCheckpointJson(checkpoint, selectedCase), foreignCheckpoint);
  await bad('foreign checkpoint comparison', () => foreign.compareCheckpoints(checkpoint, checkpoint), foreignCheckpoint);
  foreign.free();
  const name = fixture.case_names[0];
  const artifact = study.caseArtifact(checkpoint, name, 'fixed_window_frozen.v1');
  study.validateArtifact(checkpoint, artifact);
  const json = artifact.toJson(), id = artifact.artifactId;
  const imported = M.ByteCorpusModelArtifact.fromJson(json, id);
  assert(imported.toJson() === json && imported.artifactId === id, 'opaque artifact bytes changed');
  assert(imported.attemptedRevision === String(checkpoint.completedUpdates), 'revision changed');
  checks.push('opaque artifact roundtrip', 'request/checkpoint binding');
  await bad('artifact whitespace tampering', () => M.ByteCorpusModelArtifact.fromJson(json + ' ', id));
  await bad('artifact wrong pin', () => M.ByteCorpusModelArtifact.fromJson(json, 'sha256:' + '0'.repeat(64)));
  await bad('coercible pin', () => M.ByteCorpusModelArtifact.fromJson(json, trap));
  await bad('unknown policy', () => study.caseArtifact(checkpoint, name, 'train'));
  await bad('unknown case', () => study.caseArtifact(checkpoint, 'absent', 'fixed_window_frozen.v1'));
  const gate = M.ByteCorpusServingGate.fromJson(fixture.serving.gate_json);
  assert(gate.toJson() === fixture.serving.gate_json, 'gate bytes changed');
  assert(gate.schemaVersion === 2 && gate.cohortNames.length >= 2, 'missing cohort API');
  await bad('gate JSON object', () => M.ByteCorpusServingGate.fromJson(JSON.parse(fixture.serving.gate_json)));
  if (typeof study.advanceWebGpu === 'function') {
    await bad('unavailable retained cursor', () => study.advanceWebGpuWithRetainedBoundary(selectedCase, 1),
      /after the first/);
    await bad('unknown retained case', () => study.advanceWebGpuWithRetainedBoundary('unknown', 2),
      /unknown retained advance case/);
    for (const value of ['1', true, 0.5, -1, NaN, Infinity, 2 ** 32 + 1, trap]) {
      const expected = typeof value === 'number'
        ? /stop_after must be a finite nonnegative u32 integer/
        : /stop_after must be a number/;
      await bad('strict study cursor', () => study.advanceWebGpu(value), expected);
    }
    await bad('cursor beyond total', () => study.advanceWebGpu(study.totalUpdates + 1),
      /stop cursor must lie between saved cursor and total updates/);
    const other = M.ByteCorpusStudy.fromJson(fixture.request_json + ' ');
    await bad('foreign typed resume', () => other.resumeWebGpu(checkpoint, checkpoint.completedUpdates), foreignCheckpoint);
    other.free();
  }
  assert(coercions === 0, 'FFI invoked a coercion hook');
  gate.free(); imported.free(); artifact.free(); checkpoint.free(); study.free();
  return checks;
}
