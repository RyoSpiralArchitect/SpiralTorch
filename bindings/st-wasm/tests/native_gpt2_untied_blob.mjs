// Use the same independently generated training fixture as the Python file client.
export async function checkUntiedGpt2Blob(M, fixture) {
  const need = (ok, why) => { if (!ok) throw Error(why); };
  const words = a => Array.from(new Uint32Array(a.buffer, a.byteOffset, a.length));
  const matches = fixture.cases.filter(c => c.steps.some(s => s.name === 'accept'));
  need(matches.length === 1, 'missing separate-head training fixture');
  const [f] = matches;
  need(JSON.parse(f.config).tie_word_embeddings === false, 'expected an independent output table');
  const bytes = Uint8Array.from(atob(f.weights), c => c.charCodeAt(0));
  const job = M.NativeCausalLm.startGpt2Blob(f.config, new Blob([bytes]));
  const owned = [], keep = x => (owned.push(x), x);
  try {
    const file = keep(await job.result()), eager = keep(M.NativeCausalLm.fromGpt2(f.config, bytes));
    const end = JSON.parse(job.progressJson());
    need(end.phase === 'ready' && end.status === 'ready' && end.bytes_read === bytes.length &&
      end.tensors_prepared === end.total_tensors, 'separate head never reached ready');
    const art = keep(M.GeometryAdapterArtifact.fromJson(f.geometry, f.origin_id, f.base_id));
    const batch = keep(M.CausalLmDeclaredBatch.fromJson(JSON.stringify({
      shape:[1,2], ids:[2,0], contrasts:[[1,0,[1]]],
    })));
    function train(base) {
      need(base.baseModelIdentity === f.base_id, 'wrong independent-head base');
      const origin = keep(base.withGeometry(art));
      return f.steps.map(s => {
        const handle = origin.stepDeclaredSetGeometryAtDistance(batch, s.distance);
        const report = JSON.parse(handle.reportJson()), after = keep(handle.intoModel());
        const accepted = s.name === 'accept', saved = keep(after.geometryArtifact());
        need(report.accepted === accepted && after.baseModelIdentity === f.base_id &&
          (saved.artifactId !== art.artifactId) === accepted, 'wrong geometry update');
        const cache = keep(after.prefill(Uint32Array.of(2), 128)), logits = cache.nextLogits();
        need(logits.length === s.logits.length &&
          logits.every((v,i) => Math.abs(v-s.logits[i]) < 2e-6), 'changed reference logits');
        const suffix = keep(cache.withSuffix(Uint32Array.of(1,0))), next = words(suffix.nextLogits());
        need(suffix.geometryArtifactId === saved.artifactId &&
          JSON.stringify(next) === JSON.stringify(words(after.nextLogits('[2,1,0]'))),
          'cached and full rows disagree after importing the output head');
        return {name:s.name, accepted, geometry_id:saved.artifactId, prompt_words:words(logits), suffix_words:next};
      });
    }
    const steps = train(file);
    need(steps.length === 2 && steps[0].accepted && !steps[1].accepted, 'missing rejection control');
    need(JSON.stringify(steps) === JSON.stringify(train(eager)), 'separate-head Blob and array training differ');
    return {base_id:file.baseModelIdentity, archive_bytes:bytes.length, tensors:end.total_tensors, steps};
  } finally {
    for (const x of owned.reverse()) x.free();
    job.free();
  }
}
