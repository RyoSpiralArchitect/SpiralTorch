import {checkUntiedGpt2Blob} from './native_gpt2_untied_blob.mjs';

const need = (ok, label) => { if (!ok) throw Error(label); };
const f32Words = a => new Uint32Array(a.buffer, a.byteOffset, a.length);

export async function checkGpt2Blob(M, fixture, trainingFixture) {
  const Model = M.NativeCausalLm;
  need(typeof Model.fromGpt2Blob === 'function', 'required GPT-2 Blob feature is absent');
  const weights = Uint8Array.from(atob(fixture.weights), c => c.charCodeAt(0));
  const archive = new File([weights], 'synthetic-gpt2.safetensors');
  const baseFixture = fixture.cases.find(f => f.name === 'ordinary/plain');
  let models = 0, pairs = 0, refused = 0;
  function refuses(run) {
    let value;
    try { value = run(); } catch { ++refused; return; }
    value?.free?.();
    throw Error('unexpectedly admitted cache limit');
  }
  const compare = (a, b) => {
    const [x, y] = [f32Words(a.nextLogits()), f32Words(b.nextLogits())];
    need(a.tokenCount === b.tokenCount && a.cacheValues === b.cacheValues, 'changed cache dimensions');
    need(x.length > 0 && x.length === y.length && x.every((v, i) => v === y[i]),
      'Blob import changed exact logits');
    ++pairs;
  };
  const cap = 8 << 20;
  const rootIds = Uint32Array.from([...fixture.prompt, ...fixture.chunk]);
  for (const f of fixture.cases) {
    const array = Model.fromGpt2(f.config, weights);
    let blob, artifact, left, right, rootArray, rootBlob;
    try {
      blob = await Model.fromGpt2Blob(f.config, archive);
      need(blob.baseModelIdentity === array.baseModelIdentity && blob.baseModelIdentity === f.base_id,
        'Blob import changed the raw-archive identity');
      if (f.geometry) artifact = M.GeometryAdapterArtifact.fromJson(f.geometry, f.geometry_id, f.base_id);
      left = artifact ? array.withGeometry(artifact) : array;
      right = artifact ? blob.withGeometry(artifact) : blob;
      const plan = JSON.parse(right.planChunkedPrefillJson(rootIds.length, cap, 2));
      need(plan.chunk_steps === 2, 'Blob context policy lost after adaptation');
      const storage = right.withForwardReadoutStorage("original_packed");
      try {
        const accumulator = storage.withReadoutAccumulator("f32");
        try {
          need(accumulator.planChunkedPrefillJson(rootIds.length, cap, 2) === JSON.stringify(plan),
            'Blob context policy lost after readout configuration');
        } finally { accumulator.free(); }
      } finally { storage.free(); }
      refuses(() => left.planChunkedPrefillJson(rootIds.length, cap, 2));
      refuses(() => right.prefill(rootIds, cap));
      refuses(() => right.planChunkedPrefillJson(rootIds.length, cap + 1, 2));
      rootArray = left.prefillChunked(rootIds, 1024, 2);
      rootBlob = right.prefillChunked(rootIds, cap, 2);
      compare(rootArray, rootBlob);
      if (f.name === 'ordinary/plain') {
        const cfg = JSON.parse(f.config), size = cfg.n_embd * cfg.vocab_size * 4;
        const panels = right.withPreparedReadoutPanels(size);
        let context;
        try {
          need(right.readoutPanelBytes === size && right.preparedReadoutPanelBytes === 0
            && panels.preparedReadoutPanelBytes === size && panels.baseModelIdentity === right.baseModelIdentity,
            'readout preparation changed the source or has the wrong byte count');
          context = panels.prefillChunked(rootIds, cap, 2);
          const x = f32Words(context.nextLogits()), y = f32Words(rootBlob.nextLogits());
          need(x.length === y.length && x.every((v,i) => v === y[i]), 'explicit panels changed logits');
        } finally { context?.free(); panels.free(); }
      }
      for (const suffix of fixture.tails) {
        let a, b;
        try {
          a = rootArray.withSuffix(Uint32Array.from(suffix));
          b = rootBlob.withSuffix(Uint32Array.from(suffix));
          compare(a, b);
        } finally { b?.free(); a?.free(); }
      }
      ++models;
    } finally {
      rootBlob?.free(); rootArray?.free();
      if (right && right !== blob) right.free();
      if (left && left !== array) left.free();
      artifact?.free(); blob?.free(); array.free();
    }
  }
  for (const [config, input] of [
    [baseFixture.config, weights],
    [baseFixture.config, new Blob([])],
    [baseFixture.config, archive.slice(0, -1)],
    [baseFixture.config, new Blob([archive, new Uint8Array(1)])],
    [JSON.stringify({...JSON.parse(baseFixture.config), tie_word_embeddings: false}), archive],
  ]) {
    let m;
    try { m = await Model.fromGpt2Blob(config, input); }
    catch { ++refused; continue; }
    m.free();
    throw Error('unexpectedly admitted Blob input');
  }
  need(models === 6 && pairs === 18 && refused === 23, 'incomplete Blob controls');
  const progress = job => JSON.parse(job.progressJson());
  const checked = Model.startGpt2Blob(baseFixture.config, archive);
  try {
    const queued = progress(checked), result = checked.result();
    need(queued.status === 'queued' && queued.bytes_read === 0 && queued.total_bytes === archive.size
      && queued.total_tensors === null && checked.result() === result, 'bad queued import');
    const m = await result;
    try {
      const final = progress(checked);
      need(m.baseModelIdentity === baseFixture.base_id && final.status === 'ready'
        && final.phase === 'ready' && final.bytes_read === archive.size
        && final.tensors_prepared > 0 && final.tensors_prepared === final.total_tensors
        && !checked.cancel(), 'bad completed import');
    } finally { m.free(); }
  } finally { checked.free(); }
  const stopped = Model.startGpt2Blob(baseFixture.config, archive);
  try {
    const result = stopped.result();
    need(stopped.cancel() && !stopped.cancel() && progress(stopped).status === 'cancelling',
      'cancel request must be idempotent');
    const error = await result.then(m => { m.free(); return null; }, e => e);
    const final = progress(stopped);
    need(error?.name === 'AbortError' && final.status === 'cancelled' && final.bytes_read === 0,
      'cancel must reject without exposing a model');
  } finally { stopped.free(); }
  const abandoned = Model.startGpt2Blob(baseFixture.config, archive);
  let unhandled = false;
  const onRejected = event => { if (event.reason?.name === 'AbortError') unhandled = true; };
  globalThis.addEventListener?.('unhandledrejection', onRejected);
  try {
    abandoned.result().then = () => { throw Error('cancel must not dispatch to user code'); };
    need(abandoned.cancel(), 'a polled job can be cancelled without awaiting its result');
  } finally { abandoned.free(); }
  try {
    await new Promise(resolve => setTimeout(resolve, 0));
    await new Promise(resolve => setTimeout(resolve, 0));
    need(!unhandled, 'abandoned cancellation emitted a browser unhandledrejection');
  } finally { globalThis.removeEventListener?.('unhandledrejection', onRejected); }
  const malformed = Model.startGpt2Blob(baseFixture.config, archive.slice(0,-1));
  try {
    const error = await malformed.result().then(m => { m.free(); return null; }, e => e);
    const final = progress(malformed);
    need(error && final.status === 'failed' && final.phase === 'header'
      && final.bytes_read < final.total_bytes && !malformed.cancel(), 'bad failed state');
  } finally { malformed.free(); }
  const untied = await checkUntiedGpt2Blob(M, trainingFixture);
  return {models, pairs, refused, exact: true, untied, import_job: {completed:true, cancelled:true, failed:true}};
}
