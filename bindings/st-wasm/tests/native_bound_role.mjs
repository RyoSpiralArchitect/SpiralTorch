// Exercise the actual WASM binding; an optional native handoff adds cross-client checks.
export function checkBoundRole(M, fixture, spec, native, handoff, wasm) {
  const need = (ok, why) => { if (!ok) throw Error('bound role: ' + why); };
  const reject = fn => {
    try { fn()?.free?.(); } catch { return; }
    throw Error('bound role accepted an invalid input');
  };
  const keep = [], own = value => (keep.push(value), value);
  const eq = (a,b) => a.length === b.length && Array.from(a).every((v,i) => Object.is(v,b[i]));
  const step = cursor => {
    const text = cursor.stepJson();
    need(typeof text === 'string', 'early termination');
    return JSON.parse(text);
  };
  const ids = Uint32Array.of(...spec.prefix,...spec.suffix);
  const pre = Uint32Array.from(spec.prefix), suffix = Uint32Array.from(spec.suffix);
  const binding = JSON.stringify(spec.binding), route = JSON.stringify(spec.route);
  const roleType = M.NativeCausalLmBoundRoleArtifact;
  const new_tokens = JSON.parse(spec.config_json).max_new_tokens;
  const checkpoint = cursor => {
    const saved = own(cursor.checkpoint());
    return {payload:saved.payload, id:saved.id};
  };
  const identical = (a,b) => a.id === b.id && a.payload === b.payload;
  try {
    const {config} = fixture.cases.find(c => c.name === 'ordinary/plain');
    const bytes = Uint8Array.from(atob(fixture.weights), c => c.charCodeAt(0));
    const base = own(M.NativeCausalLm.fromGpt2(config, bytes));
    const selected = own(base.withReadoutAccumulator(spec.accumulator));
    const storage = own(selected.withForwardReadoutStorage(spec.storage));
    const model = own(storage.withKeyedDampedPrefixTransport(spec.path, spec.geometry_json));
    need(model.readoutAccumulator === spec.accumulator && model.forwardReadoutStorage === spec.storage,
      'wrong readout policy');
    const prefix = own(model.prepareBoundRolePrefix(spec.path, pre, spec.cap, binding));
    const view = own(prefix.bindSuffix(suffix, route));
    const direct = own(model.prepareBoundRoleReadout(spec.path, ids, spec.cap, route, binding));
    need(prefix.tokenCount === pre.length && view.tokenCount === ids.length
      && eq(view.features, prefix.features) && view.roleValues === spec.role.length, 'prepared shape');
    const tail = own(view.withSuffix(Uint32Array.of(3)));
    need(tail.tokenCount === ids.length + 1 && tail.cacheValues > view.cacheValues, 'suffix accounting');

    const b = Float32Array.from(spec.shared), d = Float32Array.from(spec.role);
    const made = own(roleType.fromReadout(view,b,d,spec.gain,spec.site));
    const artifact = own(roleType.fromJson(made.toJson(),made.artifactId));
    const zero = own(roleType.fromReadout(view,b,new Float32Array(d.length),spec.gain,spec.site));
    const logits = artifact.roleLogits(view);
    need(logits instanceof Float32Array && logits.every(Number.isFinite)
      && !eq(logits,zero.roleLogits(view)) && eq(artifact.roleParameters,d), 'inactive role or wrong logits');
    const rebuiltPrefix = own(model.prepareBoundRolePrefix(spec.path,pre,spec.cap,binding));
    const rebuilt = own(rebuiltPrefix.bindSuffix(suffix,route));
    const windowConfig = n => JSON.stringify({max_new_tokens:1,decoding:{distribution:{
      kind:'zspace',config:{repression_window:n}}}});
    const maxWindow = own(artifact.generator(view,ids,windowConfig(0xffffffff)));
    const maxCut = checkpoint(maxWindow);
    need(JSON.parse(maxCut.payload).decoding.config.distribution.config.repression_window === 0xffffffff,
      'portable maximum window was truncated');
    const maxResume = own(artifact.restoreGenerator(rebuilt,maxCut.payload,maxCut.id,ids));
    const firstMax = JSON.stringify(step(maxWindow));
    need(JSON.stringify(step(maxResume)) === firstMax, 'portable window restore changed a decision');
    const padded = Uint32Array.of(0,...ids,0);
    const sub = padded.subarray(1,-1);
    Object.defineProperty(sub,'length',{value:1});
    const ranged = own(artifact.generator(view,sub,windowConfig(0xffffffff)));
    need(JSON.stringify(step(ranged)) === firstMax, 'prompt did not use the intrinsic view range');
    if (wasm) {
      const ptr = wasm.__wbindgen_malloc(ids.byteLength,4) >>> 0;
      const aliased = () => new Uint32Array(wasm.memory.buffer,ptr,ids.length);
      try {
        aliased().set(ids);
        const started = own(artifact.generator(view,aliased(),windowConfig(0xffffffff)));
        const restored = own(artifact.restoreGenerator(rebuilt,maxCut.payload,maxCut.id,aliased()));
        aliased().fill(0);
        wasm.memory.grow(0);
        need(JSON.stringify(step(started)) === firstMax && JSON.stringify(step(restored)) === firstMax,
          'module-backed input changed a decision');
      } finally { wasm.__wbindgen_free(ptr,ids.byteLength,4); }
    }
    if (typeof ArrayBuffer.prototype.resize === 'function') {
      const buffer = new ArrayBuffer(ids.byteLength,{maxByteLength:ids.byteLength * 2});
      const input = new Uint32Array(buffer);
      input.set(ids);
      const restored = own(artifact.restoreGenerator(rebuilt,maxCut.payload,maxCut.id,input));
      buffer.resize(0);
      need(JSON.stringify(step(restored)) === firstMax, 'resizable input changed a decision');
    }
    reject(() => artifact.generator(view,ids,windowConfig(0x100000000)));
    const cursor = own(artifact.generator(view,ids,spec.config_json));
    const reports = Array.from({length:spec.cut},()=>step(cursor));
    const cut = checkpoint(cursor);
    need(cut.id.startsWith('sha256:') && cut.payload.includes('18446744073709551611')
      && !('prompt_ids' in JSON.parse(cut.payload)), 'cursor wire or unsafe seed conversion');
    need(cursor.evaluatedTokenCount === ids.length + spec.cut - 1, 'pending KV token');
    const fork = own(cursor.fork());

    const replay = own(artifact.restoreGenerator(rebuilt,cut.payload,cut.id,ids));
    need(identical(checkpoint(replay),cut), 'same-client checkpoint changed after reload');
    for (let i=spec.cut; i<new_tokens; ++i) {
      const row = step(cursor);
      need(JSON.stringify(row) === JSON.stringify(step(replay)), 'same-client continuation diverged');
      reports.push(row);
    }
    const emitted = reports.map(row=>row.token_id);
    for (const [i,s] of reports.entries()) {
      need(s.step === i+1 && s.evaluated_tokens === ids.length+i && s.decoding.token_id === s.token_id
        && s.sampling_uniform >= 0 && s.sampling_uniform < 1, 'invalid sample report');
    }
    need(eq(fork.advanceIds(new_tokens-spec.cut),emitted.slice(spec.cut))
      && eq(replay.generatedIds,emitted) && replay.finishReason === 'length'
      && replay.stepJson() === undefined && fork.stepTokenId() === undefined, 'chunking or finish changed');

    const scout = own(artifact.greedyGenerator(view,1,new Uint32Array()));
    const eos = scout.stepTokenId();
    const greedy = own(artifact.greedyGenerator(view,1,Uint32Array.of(eos)));
    need(greedy.stepTokenId() === eos && greedy.finishReason === 'eos', 'raw greedy EOS');
    const stop = checkpoint(greedy);
    const done = own(artifact.restoreGenerator(rebuilt,stop.payload,stop.id));
    need(done.finished && done.finishReason === 'eos' && done.evaluatedTokenCount === ids.length,
      'pending EOS was appended or restarted');

    for (const f of [
      () => model.prepareBoundRoleReadout(spec.path,ids,view.cacheValues-1,route,binding),
      () => model.prepareBoundRolePrefix(spec.path,new Uint32Array(65536),65536,binding),
      () => model.prepareBoundRolePrefix(spec.path,pre,spec.cap,'{"positions":[0,2],"axes":[0,0]}'),
      () => prefix.bindSuffix(suffix,JSON.stringify({...spec.route,position:0})),
      () => roleType.fromReadout(view,b,d.slice(1),spec.gain,spec.site),
      () => roleType.fromJson(made.toJson(),'sha256:bad'),
      () => artifact.generator(view,[...ids],spec.config_json),
      () => artifact.generator(view,ids.slice().reverse(),spec.config_json),
      () => artifact.greedyGenerator(view,true),
      () => artifact.greedyGenerator(view,1,Uint32Array.of(eos,eos)),
      () => artifact.restoreGenerator(direct,cut.payload,cut.id,ids),
      () => artifact.restoreGenerator(rebuilt,cut.payload+' ',cut.id,ids),
      () => artifact.restoreGenerator(rebuilt,cut.payload,cut.id),
      () => artifact.restoreGenerator(rebuilt,cut.payload,cut.id,ids.slice().reverse()),
      () => zero.restoreGenerator(rebuilt,cut.payload,cut.id,ids),
    ]) reject(f);
    if (typeof SharedArrayBuffer === 'function') {
      reject(() => artifact.generator(view,new Uint32Array(new SharedArrayBuffer(ids.byteLength)),spec.config_json));
    }

    let maxDelta = 0;
    if (native !== undefined) {
      need(native.schema === 'spiraltorch.bound_role_wasm_exchange.v1'
        && native.artifact.id === made.artifactId && native.artifact.payload === made.toJson()
        && eq(native.logits,logits) && native.cut === spec.cut && native.reports.length === new_tokens
        && identical(native.checkpoint,cut), 'native artifact, logits or saved cursor differ');
      const transferred = own(roleType.fromJson(native.artifact.payload,native.artifact.id));
      const restored = own(transferred.restoreGenerator(rebuilt,native.checkpoint.payload,native.checkpoint.id,ids));
      const received = step(restored);
      const transferPoint = checkpoint(restored);
      const last = step(restored);
      const exchange = [...reports.slice(0,spec.cut),received,last];
      for (const [i,got] of exchange.entries()) {
        const want = native.reports[i];
        for (const key of ['step','token_id','logit','evaluated_tokens','finish_reason','sampling_uniform']) {
          need(Object.is(got[key],want[key]), 'cross-client report: '+key);
        }
        for (const key of Object.keys(want.decoding)) {
          const a = got.decoding[key], b = want.decoding[key];
          if (['probability','entropy','control_entropy','effective_temperature'].includes(key)) {
            const delta = Math.abs(a-b);
            need(Number.isFinite(delta) && delta <= 2e-12, 'cross-client decoding: '+key);
            maxDelta = Math.max(maxDelta,delta);
          } else need(Object.is(a,b), 'cross-client decoding: '+key);
        }
      }
      handoff?.({checkpoint:transferPoint, reports:exchange, max_delta:maxDelta});
    }
    return {input_tokens:ids.length, saved_tokens:spec.cut, resumed_tokens:new_tokens-spec.cut,
      pending_eos:true, selected:emitted, cross_client:native !== undefined, max_report_delta:maxDelta};
  } finally { for (const obj of keep.reverse()) obj.free(); }
}
