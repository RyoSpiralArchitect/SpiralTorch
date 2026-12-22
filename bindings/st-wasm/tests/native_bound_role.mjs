// Exercise the actual WASM binding; an optional native handoff adds cross-client checks.
export function checkBoundRole(M, fixture, spec, native, handoff, wasm) {
  const need = (ok, why) => { if (!ok) throw Error('bound role: ' + why); };
  const reject = fn => {
    try { fn()?.free?.(); } catch { return; }
    throw Error('bound role accepted an invalid input');
  };
  const keep = [], own = value => (keep.push(value), value);
  const eq = (a,b) => a.length === b.length && Array.from(a).every((v,i) => Object.is(v,b[i]));
  const stepWire = cursor => {
    const text = cursor.stepJson();
    need(typeof text === 'string', 'early termination');
    return text;
  };
  const step = cursor => JSON.parse(stepWire(cursor));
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
    const timed = own(artifact.generator(view,ids,spec.config_json));
    const plain = own(timed.fork());
    reject(() => timed.advanceIdsProfiledJson(true));
    const phases = JSON.parse(timed.advanceIdsProfiledJson(2));
    need(phases.schema === 'spiraltorch.bound_role_decode_phases.v1'
      && eq(phases.token_ids,plain.advanceIds(2)) && identical(checkpoint(timed),checkpoint(plain))
      && [phases.kv_suffix_ms,phases.role_and_vocab_ms,phases.selection_ms].every(x=>Number.isFinite(x) && x >= 0),
      'observing real decode phases changed the continuation');
    const zero = own(roleType.fromReadout(view,b,new Float32Array(d.length),spec.gain,spec.site));
    const logits = artifact.roleLogits(view);
    need(logits instanceof Float32Array && logits.every(Number.isFinite)
      && !eq(logits,zero.roleLogits(view)) && eq(artifact.roleParameters,d), 'inactive role or wrong logits');
    const rebuiltPrefix = own(model.prepareBoundRolePrefix(spec.path,pre,spec.cap,binding));
    const rebuilt = own(rebuiltPrefix.bindSuffix(suffix,route));
    need(artifact.validateOrigin(rebuilt) === undefined, 'origin preflight');
    const otherRoute = own(rebuiltPrefix.bindSuffix(suffix,JSON.stringify({
      ...spec.route, positive_id:spec.route.negative_id, negative_id:spec.route.positive_id,
    })));
    reject(() => artifact.validateOrigin(otherRoute));
    const windowConfig = n => JSON.stringify({max_new_tokens:1,decoding:{distribution:{
      kind:'zspace',config:{repression_window:n}}}});
    const maxWindow = own(artifact.generator(view,ids,windowConfig(0xffffffff)));
    const maxCut = checkpoint(maxWindow);
    need(JSON.parse(maxCut.payload).decoding.config.distribution.config.repression_window === 0xffffffff,
      'portable maximum window was truncated');
    const maxResume = own(artifact.restoreGenerator(rebuilt,maxCut.payload,maxCut.id,ids));
    const firstMax = stepWire(maxWindow);
    need(stepWire(maxResume) === firstMax, 'portable window restore changed a decision');
    const padded = Uint32Array.of(0,...ids,0);
    const sub = padded.subarray(1,-1);
    Object.defineProperty(sub,'length',{value:1});
    const ranged = own(artifact.generator(view,sub,windowConfig(0xffffffff)));
    need(stepWire(ranged) === firstMax, 'prompt did not use the intrinsic view range');
    if (wasm) {
      const ptr = wasm.__wbindgen_malloc(ids.byteLength,4) >>> 0;
      const aliased = () => new Uint32Array(wasm.memory.buffer,ptr,ids.length);
      try {
        aliased().set(ids);
        const started = own(artifact.generator(view,aliased(),windowConfig(0xffffffff)));
        const restored = own(artifact.restoreGenerator(rebuilt,maxCut.payload,maxCut.id,aliased()));
        aliased().fill(0);
        wasm.memory.grow(0);
        need(stepWire(started) === firstMax && stepWire(restored) === firstMax,
          'module-backed input changed a decision');
      } finally { wasm.__wbindgen_free(ptr,ids.byteLength,4); }
    }
    if (typeof ArrayBuffer.prototype.resize === 'function') {
      const buffer = new ArrayBuffer(ids.byteLength,{maxByteLength:ids.byteLength * 2});
      const input = new Uint32Array(buffer);
      input.set(ids);
      const restored = own(artifact.restoreGenerator(rebuilt,maxCut.payload,maxCut.id,input));
      buffer.resize(0);
      need(stepWire(restored) === firstMax, 'resizable input changed a decision');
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

    const release = own(artifact.generator(view,ids,
      '{"max_new_tokens":4,"role_release":{"hold_steps":1,"fade_steps":2,"final_scale":0}}'));
    const half = own(roleType.fromReadout(view,b,d.map(x=>x*0.5),spec.gain,spec.site));
    let manual = view, resumedRelease;
    for (const [i, scale] of [1,0.5,0,0].entries()) {
      const row = step(release);
      const want = [artifact,half,zero,zero][i].roleLogits(manual);
      need(row.role_scale === scale && row.logit === Math.max(...want)
        && row.logit === want[row.token_id], 'release does not match the scaled role');
      if (resumedRelease) {
        need(JSON.stringify(step(resumedRelease)) === JSON.stringify(row), 'release changed on resume');
      }
      if (i === 1) {
        const saved = checkpoint(release);
        need(JSON.parse(saved.payload).schema === 'spiraltorch.bound_role_generation.v2', 'release wire version');
        resumedRelease = own(artifact.restoreGenerator(rebuilt,saved.payload,saved.id,ids));
        need(identical(checkpoint(resumedRelease),saved), 'release checkpoint changed after reload');
      }
      if (i < 3) manual = own(manual.withSuffix(Uint32Array.of(row.token_id)));
    }

    const opposite = suffix.slice();
    const evalPlan = {targets:[{token_id:7,foil_id:3},{token_id:4},{token_id:1}]};
    const schedule = {hold_steps:1,fade_steps:2,final_scale:0};
    const evalPrepared = own(view.prepareContinuation(JSON.stringify(evalPlan)));
    const withoutFoils = own(view.prepareContinuation(JSON.stringify({
      targets: evalPlan.targets.map(({token_id}) => ({token_id})),
    })));
    need(evalPrepared.trainingExampleId.startsWith('sha256:')
      && evalPrepared.trainingExampleId === withoutFoils.trainingExampleId
      && evalPrepared.preparationId !== withoutFoils.preparationId, 'teacher example identity');
    const score = JSON.parse(evalPrepared.scoreJson(artifact,JSON.stringify(schedule)));
    const constantScore = JSON.parse(evalPrepared.scoreJson(artifact));
    need(score.preparation_id === evalPrepared.preparationId && evalPrepared.targetCount === 3
      && JSON.stringify(score.steps[0]) === JSON.stringify(constantScore.steps[0])
      && score.steps.map(row=>row.role_scale).join(',') === '1,0.5,0'
      && score.steps.map(row=>row.evaluated_tokens).join(',') === [ids.length,ids.length+1,ids.length+2].join(',')
      && score.foil_count === 1 && score.steps[1].foil === undefined, 'continuation score semantics');
    reject(()=>view.prepareContinuation('{"targets":[{"token_id":7,"foil_id":7}]}'));
    reject(()=>evalPrepared.scoreJson(artifact,'{"hold_steps":1,"fade_steps":3,"final_scale":0}'));
    if (native?.continuation_score !== undefined) {
      const reference = native.continuation_score;
      need(reference.preparation_id === score.preparation_id && reference.artifact_id === score.artifact_id
        && Math.abs(reference.mean_nll-score.mean_nll) < 2e-14, 'cross-client continuation identity or mean');
      for (const [i, row] of score.steps.entries()) {
        const r = reference.steps[i];
        need(Math.abs(r.nll-row.nll) < 2e-14, 'cross-client continuation loss');
        for (const key of ['decision','role_scale','target_id','target_logit','greedy_token_id','target_rank']) {
          need(Object.is(r[key],row[key]), 'cross-client continuation: '+key);
        }
        need(r.foil?.token_id === row.foil?.token_id && r.foil?.margin === row.foil?.margin,
          'cross-client continuation foil');
      }
    }
    const nllCases = own(new M.NativeCausalLmBoundRoleNllCases());
    nllCases.add(evalPrepared);
    const nllUpdate = own(artifact.proposeContinuationNllStep(nllCases,JSON.stringify({
      cases:[{role_release:schedule}],max_distance:0.0625,
    })));
    const nllReport = JSON.parse(nllUpdate.reportJson());
    const nllCandidate = nllUpdate.takeArtifact();
    need(nllReport.status === 'accepted' && nllReport.active_training_cases === 1
      && nllReport.checks[0].nll_gain > 0 && nllCandidate !== undefined, 'NLL update refused');
    own(nllCandidate);
    need(JSON.stringify(nllReport.checks[0].before) === JSON.stringify(score)
      && JSON.stringify(nllReport.checks[0].trial.steps[2]) === JSON.stringify(score.steps[2])
      && nllReport.checks[0].trial.artifact_id === nllCandidate.artifactId, 'NLL used a different scorer');
    reject(()=>artifact.proposeContinuationNllStep(nllCases,'{"cases":[{"guard_only":true}],"max_distance":0.0625}'));
    if (native?.continuation_nll !== undefined) {
      const n = native.continuation_nll;
      need(n.artifact.id === nllCandidate.artifactId && n.artifact.payload === nllCandidate.toJson()
        && n.report.status === nllReport.status
        && Math.abs(n.report.checks[0].nll_gain - nllReport.checks[0].nll_gain) < 2e-14,
        'cross-client NLL candidate or guard');
    }
    opposite[spec.route.position-pre.length] = spec.route.negative_id;
    const alternative = own(prefix.bindSuffix(opposite,route));
    const source = own(roleType.fromReadout(view,b,d,spec.gain,'normalized'));
    const sourceId = source.artifactId;
    const plan = {target_pairs:[[7,3],[7,3],[4,4],[7,3]], max_distance:0.125,
      role_release:{hold_steps:1,fade_steps:2,final_scale:0}};
    const update = own(source.proposeReleaseStep(view,alternative,JSON.stringify(plan)));
    const trained = JSON.parse(update.reportJson());
    need(trained.origin_artifact_id === sourceId && trained.step.status === 'accepted'
      && trained.step.active_lanes === 4 && trained.observations.map(o=>o.decision).join(',') === '1,2,4'
      && trained.observations.map(o=>o.role_scale).join(',') === '1,0.5,0'
      && trained.step.checks.at(-1).margin_gains.every(g=>g===0), 'training witnesses');
    const candidate = update.takeArtifact();
    need(candidate !== undefined, 'accepted training has no artifact');
    own(candidate);
    need(candidate.artifactId === trained.candidate_artifact_id && candidate.artifactId !== sourceId
      && source.artifactId === sourceId && eq(source.roleParameters,d)
      && eq(candidate.roleParameters,Float32Array.from(trained.step.next_role))
      && update.takeArtifact() === undefined, 'candidate identity or ownership');
    const fitted = own(candidate.generator(view,ids,JSON.stringify({
      max_new_tokens:4, role_release:plan.role_release,
    })));
    need(Array.from({length:4},()=>step(fitted).role_scale).join(',') === '1,0.5,0,0',
      'candidate does not run the training schedule');
    const muted = own(source.proposeReleaseStep(view,alternative,JSON.stringify({
      ...plan, role_release:{hold_steps:0,fade_steps:1,final_scale:0},
    })));
    need(muted.takeArtifact() === undefined
      && JSON.parse(muted.reportJson()).step.status === 'no_active_gradient', 'muted update accepted');
    if (native?.release_training !== undefined) {
      const {report, artifact: expected} = native.release_training;
      need(expected.id === candidate.artifactId && expected.payload === candidate.toJson()
        && report.step.status === trained.step.status, 'cross-client trained artifact');
      for (const [i, check] of report.step.checks.entries()) {
        for (const field of ['before_logits','trial_logits','margin_gains']) {
          need(eq(check[field].flat(),trained.step.checks[i][field].flat()), 'cross-client training: '+field);
        }
      }
    }

    const pairs = own(new M.NativeCausalLmBoundRoleReleasePairs());
    pairs.addPair(view,alternative);
    pairs.addPair(view,alternative);
    const {max_distance, ...casePlan} = plan;
    const guard = {guard_only:true, target_pairs:[[3,7],[3,7]],
      role_release:{hold_steps:1,fade_steps:1,final_scale:0.5}};
    const vetoBank = own(source.prepareReleaseBank(pairs,JSON.stringify({cases:[casePlan,guard]})));
    const allowBank = own(source.prepareReleaseBank(pairs,JSON.stringify({
      cases:[casePlan,{...guard,target_pairs:[[7,3],[7,3]]}],
    })));
    need(vetoBank.caseCount === 2 && allowBank.caseCount === 2, 'prepared bank shape');
    for (const radius of [max_distance,max_distance/2]) {
      const result = own(vetoBank.propose(source,radius));
      const report = JSON.parse(result.reportJson());
      need(report.step.status === 'would_regress' && report.step.active_lanes === 4
        && report.observations.at(-1).case_index === 1
        && report.step.checks.at(-1).margin_gains.every(g=>g<0)
        && result.takeArtifact() === undefined, 'guard did not veto without steering');
    }
    reject(() => allowBank.propose(source,true));
    const allowed = own(allowBank.propose(source,max_distance));
    const allowedReport = JSON.parse(allowed.reportJson());
    const bankArtifact = allowed.takeArtifact();
    need(allowedReport.step.status === 'accepted' && bankArtifact !== undefined, 'valid bank refused');
    own(bankArtifact);
    need(bankArtifact.toJson() === candidate.toJson(), 'guard-only lane steered the candidate');
    if (native?.release_bank !== undefined) {
      const {report, artifact: expected} = native.release_bank;
      need(report.schema === allowedReport.schema && expected.id === bankArtifact.artifactId
        && expected.payload === bankArtifact.toJson(), 'cross-client prepared bank artifact');
      for (const [i, check] of report.step.checks.entries()) {
        for (const field of ['before_logits','trial_logits','margin_gains']) {
          need(eq(check[field].flat(),allowedReport.step.checks[i][field].flat()),
            'cross-client release bank: '+field);
        }
      }
    }

    // In these stored weights the [3,9] row difference has negative cosine
    // with [7,3], but a common ascent direction exists.
    const calibration = {...guard, guard_only:false, calibrate:true, target_pairs:[[3,9],[3,9]]};
    const calibratedConfig = {cases:[casePlan,calibration], calibration_min_cosine:0.125};
    const calibrated = own(source.prepareReleaseBank(pairs,JSON.stringify(calibratedConfig)));
    const turned = own(calibrated.propose(source,max_distance));
    const turnReport = JSON.parse(turned.reportJson());
    const turnedArtifact = turned.takeArtifact();
    need(turnReport.schema === 'spiraltorch.bound_role_release_bank.v2'
      && turnReport.calibration.status === 'turned' && turnReport.step.active_lanes === 4
      && turnReport.calibration.active_lanes === 4
      && turnReport.calibration.original_min_calibration_cosine < 0
      && turnReport.calibration.certified_min_calibration_cosine > 0.125
      && turnedArtifact !== undefined, 'calibration could not turn the ray');
    own(turnedArtifact);
    if (native?.release_calibration !== undefined) {
      const {report, artifact: expected} = native.release_calibration;
      need(report.calibration.status === turnReport.calibration.status
        && expected.id === turnedArtifact.artifactId && expected.payload === turnedArtifact.toJson(),
        'cross-client calibrated artifact');
      for (const [i, check] of report.step.checks.entries()) {
        for (const field of ['before_logits','trial_logits','margin_gains']) {
          need(eq(check[field].flat(),turnReport.step.checks[i][field].flat()),
            'cross-client calibration: '+field);
        }
      }
    }
    pairs.addPair(view,alternative);
    const finalGuard = own(source.prepareReleaseBank(pairs,JSON.stringify({
      ...calibratedConfig, cases:[...calibratedConfig.cases,guard],
    })));
    const guardedTurn = own(finalGuard.propose(source,max_distance));
    const guardedReport = JSON.parse(guardedTurn.reportJson());
    need(guardedReport.step.status === 'would_regress' && guardedTurn.takeArtifact() === undefined
      && JSON.stringify(guardedReport.calibration) === JSON.stringify(turnReport.calibration)
      && JSON.stringify(guardedReport.step.checks.slice(0,5)) === JSON.stringify(turnReport.step.checks),
      'final guard steered or accepted a conflicting turn');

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
      () => artifact.generator(view,ids,'{"max_new_tokens":1,"role_release":{"hold_steps":1,"fade_steps":1,"final_scale":0}}'),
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
      transferred.validateOrigin(rebuilt);
      const restored = own(transferred.restoreGenerator(rebuilt,native.checkpoint.payload,native.checkpoint.id,ids));
      const received = step(restored);
      const transferPoint = checkpoint(restored);
      const last = step(restored);
      const exchange = [...reports.slice(0,spec.cut),received,last];
      for (const [i,got] of exchange.entries()) {
        const want = native.reports[i];
        for (const key of ['step','token_id','logit','evaluated_tokens','finish_reason','sampling_uniform','role_scale']) {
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
