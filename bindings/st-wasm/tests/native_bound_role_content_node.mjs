import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {BoundRoleGenerationComparison} from '../examples/bound-role-comparison.mjs';

const [gluePath, output, peerOrVersion, ...extra] = process.argv.slice(2);
const outbound = peerOrVersion?.startsWith('--');
if (!gluePath || !output || extra.length || (outbound && !/^--plane-version=v[123]$/.test(peerOrVersion))) {
  throw Error('usage: node ...mjs GLUE OUT [PYTHON_WITNESS | --plane-version=v1|v2|v3]');
}
const peerPath = outbound ? undefined : peerOrVersion;
const glue = pathToFileURL(resolve(gluePath));
const M = await import(glue);
await M.default({module_or_path: readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm')))});
const load = name => JSON.parse(readFileSync(new URL(name, import.meta.url)));
const c = load('./native_bound_role_content_case.json');
const spec = load('./native_bound_role_case.json');
const weights = load('./native_causal_lm_cache_fixture.json');
const {config} = weights.cases.find(row => row.name === 'ordinary/plain');

const owned = [];
const own = value => (owned.push(value), value);
const pin = (payload, id) => {
  assert.equal(id, 'sha256:' + createHash('sha256').update(payload).digest('hex'));
  return {payload, id};
};
const checkpoint = cursor => {
  const state = own(cursor.checkpoint());
  return pin(state.payload, state.id);
};
const roleWire = role => pin(role.toJson(), role.artifactId);
const rowWords = row => Array.from(new Uint32Array(Float32Array.from(row).buffer));
assert.deepEqual(rowWords([-0, 0]), [0x80000000, 0]);
const scoredStep = cursor => {
  const [text, row] = cursor.stepWithLogits();
  const {token_id, evaluated_tokens, logit} = JSON.parse(text);
  const words = rowWords(row);
  assert.equal(token_id, row.indexOf(Math.max(...row)));
  assert.equal(words[token_id], rowWords([logit])[0]);
  return {token_id, evaluated_tokens, row_words: words};
};
const step = cursor => {
  const {token_id, logit, evaluated_tokens} = JSON.parse(cursor.stepJson());
  return {token_id, logit, evaluated_tokens};
};
try {
  const base = own(M.NativeCausalLm.fromGpt2(
    config, Uint8Array.from(atob(weights.weights), b => b.charCodeAt(0)),
  ));
  const acc = own(base.withReadoutAccumulator(spec.accumulator));
  const storage = own(acc.withForwardReadoutStorage(spec.storage));
  const model = own(storage.withKeyedDampedPrefixTransport(spec.path, spec.geometry_json));
  const root = own(model.prepareBoundRolePrefix(
    spec.path, Uint32Array.from(spec.prefix), spec.cap, JSON.stringify(spec.binding),
  ));
  const view = own(root.bindSuffix(Uint32Array.from(spec.suffix), JSON.stringify(spec.route)));
  const Type = M.NativeCausalLmBoundRoleArtifact;
  const original = own(Type.fromReadout(
    view, Float32Array.from(spec.shared), Float32Array.from(spec.role), spec.gain, 'normalized',
  ));
  const full = own(original.withContentContrast(c.full_json));
  const suffix = own(original.withSuffixReadout('position', 'continuous'));
  const spans = own(suffix.withSuffixValueSpans(0, 6, 2));
  assert.equal(spans.artifactId, own(suffix.withSuffixValueSpans(0, 6, 2, true)).artifactId);
  assert.notEqual(spans.artifactId, own(suffix.withSuffixValueSpans(0, 6, 2, false)).artifactId);
  const keyed = own(spans.withSpanPrefixKeys());
  assert.equal(keyed.artifactId, own(spans.withSpanPrefixKeys(true)).artifactId);
  assert.notEqual(keyed.artifactId, own(spans.withSpanPrefixKeys(false)).artifactId);
  const axes = own(original.withContentContrast(c.axes_json));
  const wires = {original: roleWire(original), full: roleWire(full), axes: roleWire(axes)};
  assert.equal(JSON.parse(wires.original.payload).schema, 'spiraltorch.bound_role_artifact.v1');
  for (const wire of [wires.full, wires.axes]) {
    assert.equal(JSON.parse(wire.payload).schema, 'spiraltorch.bound_role_artifact.v2');
    // The stored u64 need not fit Number; inspect the original numeric word.
    const raw = wire.payload.match(/"radius_bits":(\d+)/)?.[1];
    assert.equal(BigInt(raw).toString(16).padStart(16, '0'), c.radius_hex);
  }
  assert.notEqual(wires.full.id, wires.axes.id);
  assert.notEqual(wires.full.id, wires.original.id);
  assert.deepEqual(roleWire(own(full.withContentContrast())), wires.original);
  assert.throws(() => original.withContentContrast('{"space":"full_width","radius":"0.5"}'));
  const restored = own(Type.fromJson(wires.full.payload, wires.full.id));
  assert.deepEqual(roleWire(restored), wires.full);

  const swap = own(view.reversedBinding());
  const twice = own(swap.reversedBinding());
  const reverseBinding = {...spec.binding, positions: [...spec.binding.positions].reverse()};
  const reverseRoot = own(model.prepareBoundRolePrefix(
    spec.path, Uint32Array.from(spec.prefix), spec.cap, JSON.stringify(reverseBinding),
  ));
  const independent = own(reverseRoot.bindSuffix(Uint32Array.from(spec.suffix), JSON.stringify(spec.route)));
  const freeze = readout => {
    const baseRole = own(Type.fromReadout(
      readout, Float32Array.from(spec.shared), Float32Array.from(spec.role), spec.gain, 'normalized',
    ));
    return own(baseRole.withContentContrast(c.full_json));
  };
  const reverse = freeze(swap);
  const reversal = {artifact: roleWire(reverse), logits: Array.from(reverse.roleLogits(swap)),
    precision_json: reverse.normalizedContentPrecisionJson(swap)};
  assert.equal(swap.cacheValues, view.cacheValues);
  assert.deepEqual(swap.features, independent.features);
  assert.deepEqual(twice.features, view.features);
  assert.deepEqual(roleWire(freeze(twice)), wires.full);
  assert.deepEqual(roleWire(freeze(independent)), reversal.artifact);
  assert.notEqual(reverse.artifactId, restored.artifactId);
  assert.throws(() => restored.roleLogits(swap));
  assert.deepEqual(Array.from(reverse.roleLogits(independent)), reversal.logits);
  assert.equal(reverse.normalizedContentPrecisionJson(independent), reversal.precision_json);

  const logits = Object.fromEntries(Object.entries({original, full: restored, axes})
    .map(([key, value]) => [key, Array.from(value.roleLogits(view))]));
  const [a, b] = spec.binding.positions.map(i => spec.prefix[i]);
  const precisionJson = restored.normalizedContentPrecisionJson(view);
  const precision = JSON.parse(precisionJson);
  assert.equal(precision.artifact_id, wires.full.id);
  assert.deepEqual(precision.tokens, [a, b]);
  for (const [i, id] of [a, b].entries()) {
    assert(Math.abs(precision.forward.reference_cast_logits[i] - logits.full[id]) < 2e-6);
  }
  const margin = z => z[a] - z[b];
  const shifts = {full: margin(logits.full) - margin(logits.original),
    axes: margin(logits.axes) - margin(logits.original)};
  assert(shifts.full > shifts.axes && shifts.axes > 0);
  const cur = own(restored.greedyGenerator(view, c.max_new_tokens));
  const reports = [step(cur)];
  const cut = checkpoint(cur);
  const replay = own(restored.restoreGenerator(view, cut.payload, cut.id));
  assert.deepEqual(checkpoint(replay), cut);
  assert.equal(reports[0].logit, logits.full[reports[0].token_id]);
  for (let i = 1; i < c.max_new_tokens; i++) {
    const next = step(cur);
    assert.deepEqual(step(replay), next);
    reports.push(next);
  }
  assert(cur.finished && replay.finished && replay.finishReason === 'length');

  const prepared = own(view.prepareContinuation(c.continuation_json));
  const cases = own(new M.NativeCausalLmBoundRoleNllCases());
  cases.add(prepared);
  const fit = own(restored.proposeContinuationNllStep(cases, c.nll_plan_json));
  const report = JSON.parse(fit.reportJson());
  assert.equal(report.status, 'accepted');
  assert.equal(report.active_training_cases, 1);
  const next = fit.takeArtifact();
  assert(next);
  own(next);
  const release = JSON.stringify(JSON.parse(c.nll_plan_json).cases[0].role_release);
  const {before, trial, nll_gain} = report.checks[0];
  assert(nll_gain > 0);
  assert.equal(before.steps[0].target_logit, logits.full[before.steps[0].target_id]);
  assert.deepEqual(before, JSON.parse(prepared.scoreJson(restored, release)));
  assert.deepEqual(trial, JSON.parse(prepared.scoreJson(next, release)));
  assert.deepEqual(before.steps.at(-1), trial.steps.at(-1));
  const training = {candidate: roleWire(next), before_nll: before.mean_nll, after_nll: trial.mean_nll};
  assert.equal(training.candidate.id, report.candidate_artifact_id);
  assert.equal(training.candidate.payload.match(/"radius_bits":(\d+)/)?.[1],
    wires.full.payload.match(/"radius_bits":(\d+)/)?.[1]);

  assert.throws(() => original.withContentOutputScope('observed_tokens'));
  assert.throws(() => restored.withContentOutputScope('unknown'));
  const scoped = own(restored.withContentOutputScope('observed_tokens'));
  const scopedWire = roleWire(scoped);
  const scopedPayload = JSON.parse(scopedWire.payload);
  assert.equal(scopedPayload.schema, 'spiraltorch.bound_role_artifact.v3');
  assert.equal(scopedPayload.observed_content_only, true);
  assert.deepEqual(roleWire(own(scoped.withContentOutputScope('vocabulary'))), wires.full);
  const scopedLogits = Array.from(scoped.roleLogits(view));
  assert.deepEqual(scopedLogits, logits.original.map((z, i) => i === a || i === b ? logits.full[i] : z));
  const scopedCursor = own(scoped.greedyGenerator(view, c.max_new_tokens));
  const scopedSteps = [step(scopedCursor)];
  const scopedCut = checkpoint(scopedCursor);
  assert.throws(() => restored.restoreGenerator(view, scopedCut.payload, scopedCut.id));
  const scopedRestored = own(Type.fromJson(scopedWire.payload, scopedWire.id));
  const scopedReplay = own(scopedRestored.restoreGenerator(view, scopedCut.payload, scopedCut.id));
  assert.deepEqual(checkpoint(scopedReplay), scopedCut);
  assert.equal(scopedSteps[0].logit, scopedLogits[scopedSteps[0].token_id]);
  for (let i = 1; i < c.max_new_tokens; i++) {
    const row = step(scopedCursor);
    assert.deepEqual(step(scopedReplay), row);
    scopedSteps.push(row);
  }
  const scopedScore = JSON.parse(prepared.scoreJson(scopedRestored, release));
  assert.equal(scopedScore.steps[0].target_logit, scopedLogits[scopedScore.steps[0].target_id]);
  assert.deepEqual(scopedScore.steps.at(-1), JSON.parse(prepared.scoreJson(original, release)).steps.at(-1));
  const scope = {artifact: scopedWire, logits: scopedLogits, checkpoint: scopedCut, reports: scopedSteps};

  for (const n of [0, -1, 1.5, 1025, true, '1']) assert.throws(() => restored.withObservedContentPrefix(n));
  const scheduled = own(restored.withObservedContentPrefix(1));
  assert.throws(() => scheduled.roleLogitsAfter(view, 1024));
  const prefixWire = roleWire(scheduled);
  assert.equal(JSON.parse(prefixWire.payload).observed_content_prefix_steps, 1);
  assert.deepEqual(roleWire(own(scheduled.withContentOutputScope('observed_tokens'))), scopedWire);
  const cursor = own(scheduled.greedyGenerator(view, c.max_new_tokens));
  const prefixRows = [step(cursor)];
  const prefixCut = checkpoint(cursor);
  assert.throws(() => scoped.restoreGenerator(view, prefixCut.payload, prefixCut.id));
  const prefixFit = own(scheduled.proposeContinuationNllStep(cases, c.nll_plan_json));
  const prefixReport = JSON.parse(prefixFit.reportJson());
  assert.equal(prefixReport.status, 'accepted');
  const prefixNext = own(prefixFit.takeArtifact());
  const prefixCandidate = roleWire(prefixNext);
  assert.equal(JSON.parse(prefixCandidate.payload).observed_content_prefix_steps, 1);
  const prefixScore = JSON.parse(prepared.scoreJson(scheduled, release));
  assert.deepEqual(prefixScore.steps, [scopedScore.steps[0], ...before.steps.slice(1)]);
  assert.deepEqual(prefixReport.checks[0].before, prefixScore);
  assert.deepEqual(prefixReport.checks[0].trial, JSON.parse(prepared.scoreJson(prefixNext, release)));
  let advanced = view;
  const prefixLogits = [Array.from(scheduled.roleLogitsAfter(view, 0))];
  assert.deepEqual(prefixLogits[0], scopedLogits);
  for (let i = 1; i < c.max_new_tokens; i++) {
    advanced = own(advanced.withSuffix(Uint32Array.of(prefixRows[i - 1].token_id)));
    const z = Array.from(scheduled.roleLogitsAfter(advanced, i));
    assert.deepEqual(z, Array.from(restored.roleLogits(advanced)));
    const row = step(cursor);
    assert.equal(row.logit, Math.max(...z));
    assert.equal(row.logit, z[row.token_id]);
    prefixRows.push(row);
    prefixLogits.push(z);
  }
  const prefix = {artifact: prefixWire, checkpoint: prefixCut, candidate: prefixCandidate,
    reports: prefixRows, logits: prefixLogits};

  const other = own(view.withSuffix(Uint32Array.of(4)));
  const frame = own(scheduled.withPrefixRotation(view, other, 'contextual'));
  const fixed = own(frame.withPrefixRotationMode('static'));
  assert.equal(own(frame.withoutPrefixRotation()).artifactId, scheduled.artifactId);
  assert.throws(() => frame.roleDistanceTo(fixed));
  const angles = [view,other].map(v => {
    const [cos,sin,f] = JSON.parse(frame.prefixRotationObservationJson(v));
    return [cos,sin,f.map(Math.fround)];
  });
  assert(angles[0][1]<-0.7 && angles[1][1]>0.7);
  for (const [i,v] of [view,other].entries()) {
    assert.deepEqual(frame.roleLogitsAfter(v,i),scheduled.roleLogitsAfter(v,i));
    assert.deepEqual(fixed.roleLogitsAfter(v,i),scheduled.roleLogitsAfter(v,i));
  }
  const rotCases=own(new M.NativeCausalLmBoundRoleNllCases()); rotCases.add(prepared);
  const rotFit=own(frame.proposeContinuationNllStep(rotCases,c.nll_plan_json));
  const residual=own(rotFit.takeArtifact()), off=own(residual.withPrefixRotationMode('static'));
  assert.equal(JSON.parse(rotFit.reportJson()).status,'accepted');
  assert.notDeepEqual(residual.roleLogits(view),off.roleLogits(view));
  const rotCursor=own(residual.greedyGenerator(view,3)), firstRot=step(rotCursor), cutRot=checkpoint(rotCursor);
  const future=own(view.withSuffix(Uint32Array.of(firstRot.token_id)));
  const rotRow=Array.from(residual.roleLogitsAfter(future,1)), secondRot=step(rotCursor);
  assert.equal(secondRot.logit, Math.max(...rotRow));
  const rotation={frame:roleWire(frame),trained:roleWire(residual),off:off.artifactId,
    angles,cut:cutRot,row:rotRow,second:secondRot};

  const history = Uint32Array.from([...spec.prefix, ...spec.suffix]);
  const observe = positions => own(view.observeCompanions(history, Uint32Array.from(positions), 1, 3));
  const linkedView = observe([1, 3]);
  const swappedView = observe([3, 1]);
  const linked = own(scheduled.withCompanionLink(linkedView));
  const histories = [4,6].map(id=>Uint32Array.from([...history,id]));
  const lanes = histories.map((ids,i)=>own(own(view.withSuffix(Uint32Array.of([4,6][i])))
    .observeCompanions(ids,Uint32Array.of(1,3),1,3)));
  const [low,high]=lanes, [x,y]=histories;
  const pair=own(linked.prepareMatchedContrast(low,high,x,y,a,b));
  assert.throws(()=>linked.prepareMatchedContrast(low,high,y,x,a,b));
  const matchOrigin=own(linked.withPrefixRotation(low,high,'contextual'));
  const staticOrigin=own(matchOrigin.withPrefixRotationMode('static'));
  const zero=own(pair.propose(staticOrigin,1,1/64));
  assert.equal(JSON.parse(zero.reportJson()).status,'no_active_gradient');
  assert.equal(zero.takeArtifact(),undefined);
  assert.throws(()=>pair.propose(matchOrigin,true,1/64));
  const match={preparation:pair.preparationId,zero:JSON.parse(zero.reportJson()),trials:[]};
  for (const alpha of [0,0.5]) {
    const u=own(pair.propose(matchOrigin,alpha,1/64)),r=JSON.parse(u.reportJson()),next=u.takeArtifact();
    assert.deepEqual(r.before,JSON.parse(pair.scoreJson(matchOrigin,alpha)));
    assert.equal(r.before.interaction,0);assert(r.interaction_gradient_l2>0);
    assert.equal(!!next,r.status==='accepted');
    if (alpha===0) assert(next);
    let result=null;
    if(next){
      own(next);assert.deepEqual(r.trial,JSON.parse(pair.scoreJson(next,alpha)));
      assert.equal(own(next.withoutPrefixRotation()).artifactId,linked.artifactId);
      const cur=own(next.greedyGenerator(low,2));step(cur);const cut=checkpoint(cur);
      result={role:roleWire(next),cut,next:step(cur)};
    }
    match.trials.push({report:r,result});
  }
  const carrier = {};
  for (const mode of ['muted', 'route_odd', 'route_even']) {
    const wide = own(matchOrigin.withPrefixCueCarrier(mode));
    assert.equal(own(wide.withoutPrefixCueCarrier()).artifactId, matchOrigin.artifactId);
    const update = own(pair.propose(wide, 0.5, 1/64));
    const candidate = own(update.takeArtifact());
    assert.deepEqual(JSON.parse(update.reportJson()).trial, JSON.parse(pair.scoreJson(candidate, 0.5)));
    const cursor = own(candidate.greedyGenerator(low, 2));
    step(cursor);
    const cut = checkpoint(cursor);
    carrier[mode] = {role: roleWire(candidate), cut, next: step(cursor),
      muted: own(candidate.withPrefixCueCarrier('muted')).artifactId,
      features: JSON.parse(wide.prefixRotationObservationJson(low))[2].map(Math.fround)};
  }
  const swapped = own(scheduled.withCompanionLink(swappedView));
  const anchor = key => own(low.prepareContinuation(JSON.stringify({targets:[{token_id:key},{token_id:1}]})));
  const trainAnchor = anchor(a), otherAnchor = anchor(b);
  const anchors = own(new M.NativeCausalLmBoundRoleNllCases());
  anchors.add(trainAnchor); anchors.add(otherAnchor);
  const landmarkBase = own(matchOrigin.withPrefixCueCarrier('route_even'));
  const landFit = own(landmarkBase.withDecisionLandmarks(anchors, JSON.stringify({
    decision:2, sharpness:4, basis:'angular', scope:'selected',
  })));
  const decay = '{"hold_steps":1,"fade_steps":3,"final_scale":0}';
  assert.throws(() => trainAnchor.decisionLogits(landFit, true));
  const change = own(trainAnchor.proposeDecisionLandmarkStep(landFit, 2, 0.25, decay));
  const changed = own(change.takeArtifact()), measured = JSON.parse(change.reportJson());
  assert(measured.trial.nll < measured.before.nll);
  assert.deepEqual(measured.trial, JSON.parse(trainAnchor.scoreDecisionJson(changed, 2, decay)));
  const raw = (r, n) => Array.from(trainAnchor.decisionLogits(r, n, decay));
  assert.deepEqual(raw(changed, 1), raw(landmarkBase, 1));
  assert.notDeepEqual(raw(changed, 2), raw(landmarkBase, 2));
  assert.equal(own(changed.withoutDecisionLandmarks()).artifactId, landmarkBase.artifactId);
  assert.deepEqual(raw(own(changed.withDecisionLandmarkPolicy('angular', 'muted')), 2), raw(landmarkBase, 2));
  // The actual first decision need not match the label used to train the anchor.
  // Only two decisions fit here. Encode the first two scales of the four-step fade.
  const prefixRelease = {hold_steps:1, fade_steps:1, final_scale:2 / 3};
  const deployed = own(changed.generator(low, x, JSON.stringify({
    max_new_tokens: 2, role_release: prefixRelease,
  })));
  const emitted = JSON.parse(deployed.stepJson());
  assert.equal(emitted.role_scale, 1);
  const initialRow = raw(changed, 1);
  assert.equal(emitted.token_id, initialRow.indexOf(Math.max(...initialRow)));
  assert.equal(emitted.logit, initialRow[emitted.token_id]);
  const boundary = checkpoint(deployed);
  const resumed = own(changed.restoreGenerator(low, boundary.payload, boundary.id, x));
  const decision = JSON.parse(resumed.stepJson());
  assert.deepEqual(decision, JSON.parse(deployed.stepJson()));
  const teacher = anchor(emitted.token_id);
  const expected = teacher.decisionLogits(changed, 2, decay);
  assert.deepEqual(teacher.decisionLogits(changed, 2, JSON.stringify(prefixRelease)), expected);
  assert.equal(decision.role_scale, measured.trial.role_scale);
  assert.equal(decision.role_scale, Math.fround(2 / 3));
  assert.equal(decision.token_id, expected.indexOf(Math.max(...expected)));
  assert.equal(decision.logit, expected[decision.token_id]);

  const landCursor = own(changed.greedyGenerator(low, 2));
  step(landCursor);
  const landCut = checkpoint(landCursor);
  const landmarks = {role:roleWire(changed), cut:landCut, next:step(landCursor),
    first:raw(changed,1), second:raw(changed,2), weights:measured.trial.weights};
  const sourcePlane = (() => {
    const forms=Uint32Array.from([...new Set([a,b,0,1,2,3])].slice(0,4));
    const zero=own(changed.withSourcePlane());
    const radii = own(new M.NativeCausalLmSourceRadiusCases());
    assert.throws(() => own(zero.proposeCrossedSourcePlaneStep(radii, forms, 'full', 1/64)),
      /expected instance of NativeCausalLmBoundRoleNllCases/);
    assert.throws(() => own(zero.fitSourcePlaneRadius(anchors, 1, 0)),
      /expected instance of NativeCausalLmSourceRadiusCases/);
    assert.deepEqual(raw(zero,1),raw(changed,1));
    assert.throws(()=>trainAnchor.scoreSourcePlaneJson(zero,new Uint32Array([a,a]),'membership'));
    assert.throws(()=>trainAnchor.proposeSourcePlaneStep(zero,forms,'full',true,decay));
    const update=own(trainAnchor.proposeSourcePlaneStep(zero,forms,'full',1/64,decay));
    const report=JSON.parse(update.reportJson()),learned=own(update.takeArtifact());
    assert.equal(report.status,'accepted');
    for(const obj of ['full','membership','conditional']){
      const s=JSON.parse(trainAnchor.scoreSourcePlaneJson(learned,forms,obj,decay));
      assert(Math.abs(s.membership_nll+s.conditional_nll-s.full_nll)<1e-12);
    }
    assert.equal(own(learned.withoutSourcePlane()).toJson(),changed.toJson());
    assert.notDeepEqual(raw(learned,1),raw(changed,1));
    assert.deepEqual(raw(own(learned.withSourcePlanePolicy('muted')),1),raw(changed,1));
    assert.deepEqual(raw(learned,2),raw(changed,2));
    for (const invalid of [false, '0', NaN, 0.501, 0.5000000000000001]) {
      assert.throws(() => own(learned.withSourcePlaneTurn(invalid)));
    }
    const quarter = own(learned.withSourcePlaneTurn(0.25));
    const [common,routed] = learned.sourcePlaneGains;
    assert.deepEqual([...quarter.sourcePlaneGains], [-routed,common]);
    assert.equal(own(quarter.withSourcePlaneTurn(-0.25)).toJson(), learned.toJson());
    const rotated = own(quarter.greedyGenerator(low,2));
    const turn = {role:roleWire(quarter), cut:checkpoint(rotated), first:scoredStep(rotated),
      after:checkpoint(rotated), second:scoredStep(rotated)};
    assert.deepEqual(turn.first.row_words, rowWords(raw(quarter,1)));
    // Greedy generation has no release schedule. Recompute the entire second
    // row from the actual prefix, independent of generator state and replay.
    const nextRow = anchor(turn.first.token_id).decisionLogits(quarter, 2);
    assert.deepEqual(turn.second.row_words, rowWords(nextRow));
    const angle = own(learned.withSourcePlaneTurn(0.1));
    const sin = Math.sin(2 * Math.PI * 0.1), cos = Math.cos(2 * Math.PI * 0.1);
    const [u, v] = angle.sourcePlaneGains;
    const error = Math.hypot(u - (cos * common - sin * routed), v - (sin * common + cos * routed));
    assert(error <= 2 ** -22 * Math.hypot(common, routed));
    const oblique = {id:angle.artifactId, row_words:rowWords(raw(angle,1))};
    assert(![quarter.artifactId, learned.artifactId].includes(oblique.id));
    assert.deepEqual(scoredStep(own(angle.greedyGenerator(low,1))).row_words, oblique.row_words);
    const c=own(learned.greedyGenerator(low,2)),cut=checkpoint(c);
    const first=step(c),after=checkpoint(c);
    return {role:roleWire(learned),prior:changed.artifactId,first_row:raw(learned,1),cut,first,after,next:step(c),turn,oblique};
  })();
  const centered = (() => {
    const sample=(k,t,f)=>own(low.prepareContinuation(JSON.stringify({targets:[{token_id:k},{token_id:t,foil_id:f}]})));
    const left=sample(a,1,2),right=sample(b,2,1),tied=own(landFit.withDecisionLandmarkPolicy('uniform','selected'));
    const common=own(own(left.proposeDecisionLandmarkStep(tied,2,0.25,decay)).takeArtifact());
    const noGrad=own(left.proposeCenteredDecisionPair(right,common,2,1,1/64,decay));
    assert.equal(noGrad.takeArtifact(),undefined); assert.equal(JSON.parse(noGrad.reportJson()).gradient_l2,0);
    const split=own(common.withCenteredDecisionResidual());
    assert.throws(()=>left.scoreCenteredDecisionPairJson(right,split,2,true,decay));
    const pair=JSON.parse(left.scoreCenteredDecisionPairJson(right,split,2,0.5,decay));
    const delta=own(left.proposeCenteredDecisionPair(right,split,2,0,1/64,decay)), learned=own(delta.takeArtifact());
    const check=JSON.parse(delta.reportJson());assert(check.trial.mean_nll<check.before.mean_nll);
    assert.equal(own(learned.withoutCenteredDecisionResidual()).toJson(),common.toJson());
    assert.deepEqual(raw(learned,1),raw(common,1));
    assert.deepEqual(raw(own(learned.withCenteredDecisionPolicy('muted')),2),raw(common,2));
    const cur=own(learned.greedyGenerator(low,2));step(cur);const cut=checkpoint(cur);
    return {role:roleWire(learned),common:common.artifactId,pair,cut,next:step(cur),second:raw(learned,2)};
  })();
  assert.throws(() => linked.roleLogits(swappedView));
  assert.throws(() => observe([1, 2]));
  assert.deepEqual(roleWire(own(linked.withoutCompanionLink())), prefixWire);
  assert.equal(JSON.parse(linked.toJson()).schema, 'spiraltorch.bound_role_artifact.v5');
  const rows = [];
  for (const key of [a, b, 4]) {
    const suffix = Uint32Array.of(key, 4);
    const known = own(linkedView.withSuffix(suffix));
    const reversed = own(swappedView.withSuffix(suffix));
    const plain = Array.from(scheduled.roleLogitsAfter(known, 2));
    const matched = Array.from(linked.roleLogitsAfter(known, 2));
    const swappedScores = Array.from(swapped.roleLogitsAfter(reversed, 2));
    for (const [i, z] of plain.entries()) {
      if (key === 4 || (i !== history[1] && i !== history[3])) {
        assert.equal(matched[i], z);
        assert.equal(swappedScores[i], z);
      } else {
        assert((matched[i] - z) * (swappedScores[i] - z) < 0);
      }
    }
    rows.push({key, plain, matched, swapped: swappedScores});
  }
  const liveRelease = '{"hold_steps":1,"fade_steps":2,"final_scale":0.5}';
  const teaching = own(linkedView.prepareContinuation(c.continuation_json));
  const targets = role => JSON.parse(teaching.scoreJson(role, liveRelease)).steps.map(s => s.target_logit);
  const live = targets(linked), control = targets(scheduled);
  assert.deepEqual(live.slice(0, 2), control.slice(0, 2));
  assert.notEqual(live[2], control[2]);
  const linkedCursor = own(linked.greedyGenerator(linkedView, 3));
  const linkedReports = [step(linkedCursor), step(linkedCursor)];
  const linkedCut = checkpoint(linkedCursor);
  linkedReports.push(step(linkedCursor));
  const companion = {artifact: roleWire(linked), swapped: roleWire(swapped), rows, live,
    checkpoint: linkedCut, reports: linkedReports};

  const firstOnly = own(view.prepareContinuation(JSON.stringify({targets: [{token_id: a}]})));
  const firstCases = own(new M.NativeCausalLmBoundRoleNllCases());
  firstCases.add(firstOnly);
  const options = '{"cases":[{}],"max_distance":0.015625}', recipe = '{"rivals":1,"mix":0.5}';
  const scored = JSON.parse(firstOnly.scoreJson(scheduled, undefined, recipe));
  const expectedRival = scopedLogits.reduce((best, value, i) =>
    i !== a && (best < 0 || value > scopedLogits[best]) ? i : best, -1);
  assert.equal(scored.steps[0].competition.strongest_rival_id, expectedRival);
  assert.equal(scored.steps[0].competition.target_minus_best_rival, scopedLogits[a] - scopedLogits[expectedRival]);
  assert.throws(() => scheduled.proposeContinuationNllStep(firstCases, options, '{"rivals":0,"mix":0.5}'));
  const update = own(scheduled.proposeContinuationNllStep(firstCases, options, recipe));
  const trained = update.takeArtifact();
  assert(trained);
  own(trained);
  const guard = JSON.parse(update.reportJson()).checks[0];
  assert.deepEqual(guard.before, scored);
  assert.deepEqual(guard.trial, JSON.parse(firstOnly.scoreJson(trained, undefined, recipe)));
  assert(guard.nll_gain > 0 && guard.objective_gain > 0);
  const rival = {candidate: roleWire(trained), id: expectedRival,
    margin: guard.before.steps[0].competition.target_minus_best_rival};
  const cap = 1/128, short = own(scheduled.roleToward(trained, cap));
  const endpoint = {capped:roleWire(short), origin:scheduled.artifactId, trained:trained.artifactId};
  assert.equal(own(scheduled.roleToward(trained,0)).artifactId, scheduled.artifactId);
  assert.equal(own(scheduled.roleToward(trained,1)).artifactId, trained.artifactId);
  assert(scheduled.roleDistanceTo(short)<=cap && scheduled.roleDistanceTo(short)>cap*0.9999);
  assert.throws(()=>scheduled.roleDistanceTo(original));
  for(const invalid of [true,'1',NaN,Infinity,-1]) assert.throws(()=>scheduled.roleToward(trained,invalid));
  const factors = {};
  assert.throws(() => firstOnly.scoreJson(scheduled, undefined, recipe, '{"bound_pair":"membership"}'));
  for (const t of [a, scopedLogits.findIndex((_, i) => i !== a && i !== b)]) {
    const single = own(view.prepareContinuation(JSON.stringify({targets:[{token_id:t}]})));
    const cases = own(new M.NativeCausalLmBoundRoleNllCases()); cases.add(single);
    for (const name of ['membership','conditional']) {
      const objective = JSON.stringify({bound_pair:name});
      const before = JSON.parse(single.scoreJson(scheduled, undefined, undefined, objective));
      const row = before.steps[0].bound_pair;
      assert.deepEqual(row.bound_ids,[a,b]); assert.equal(row.target_in_pair,t===a);
      assert(Math.abs(row.membership_nll + row.conditional_nll - before.mean_nll)<1e-12);
      const u = own(scheduled.proposeContinuationNllStep(cases, options, undefined, objective));
      const rep = JSON.parse(u.reportJson()), candidate = u.takeArtifact();
      if (candidate) own(candidate);
      assert.deepEqual(rep.checks[0].before,before);
      assert.equal(!!candidate, rep.status==='accepted');
      factors[t+':'+name] = {status:rep.status, candidate:candidate ? roleWire(candidate) : null,
        group:row.target_in_pair, ids:row.bound_ids};
    }
  }
  const comparison = new BoundRoleGenerationComparison(linked, 1);
  try {
    assert.deepEqual(comparison.artifactIds, {learned_only: wires.original.id, dense: wires.full.id,
      observed: scopedWire.id, scheduled: prefixWire.id});
    const prompt = Uint32Array.from([...spec.prefix, ...spec.suffix]);
    const cfg = '{"max_new_tokens":3,"seed":18446744073709551611,"decoding":{"selection":"sample","top_k":5}}';
    const refs = [original, restored, scoped, scheduled].map(role => own(role.generator(view, prompt, cfg)));
    const rows = [...comparison.steps(view, prompt, cfg)];
    assert.equal(rows.length, 3);
    for (const row of rows) {
      assert.equal(new Set(Object.values(row).map(s => s.sampling_uniform)).size, 1);
      for (const [i, arm] of ['learned_only', 'dense', 'observed', 'scheduled'].entries()) {
        assert.deepEqual(row[arm], JSON.parse(refs[i].stepJson()));
      }
    }
  } finally {
    comparison.free();
  }

  let peerReplay = false;
  const planeVersion = outbound ? peerOrVersion.split('=')[1] : 'v3';
  let planeContract = 'spiraltorch.first_source_plane_bridge.' + planeVersion;
  const {turn, oblique, ...legacy} = sourcePlane;
  const {second, ...oldTurn} = turn;
  function planeFor(contract) {
    switch (contract) {
      case 'spiraltorch.first_source_plane_bridge.v1': return legacy;
      case 'spiraltorch.first_source_plane_bridge.v2': return {...legacy, turn:oldTurn};
      case 'spiraltorch.first_source_plane_bridge.v3': return sourcePlane;
      default: throw Error('unknown source plane contract');
    }
  }
  let planeReply = planeFor(planeContract);
  if (peerPath) {
    const peer = JSON.parse(readFileSync(peerPath));
    if ('source_plane' in peer || 'source_plane_contract' in peer) {
      const v=peer.source_plane_contract;
      const x=peer.source_plane;
      const expected = planeFor(v);
      assert.deepEqual(x,expected);
      // Old clients expect a reply in the same format as their witness.
      planeContract = v;
      planeReply = expected;
      if (x.turn) {
        const art = own(Type.fromJson(x.turn.role.payload,x.turn.role.id));
        const replay = own(art.restoreGenerator(low,x.turn.cut.payload,x.turn.cut.id));
        assert.deepEqual(scoredStep(replay), turn.first);
        assert.deepEqual(checkpoint(replay), x.turn.after);
        const {payload,id} = x.turn.after;
        const resumed = own(art.restoreGenerator(low,payload,id));
        assert.deepEqual(scoredStep(resumed), second);
        const unturned = own(Type.fromJson(x.role.payload,x.role.id));
        for (const state of [x.turn.cut, x.turn.after]) {
          assert.throws(() => own(unturned.restoreGenerator(low,state.payload,state.id)), /artifact differs/);
        }
      }
      const role=own(Type.fromJson(x.role.payload,x.role.id));
      assert.deepEqual(step(own(role.restoreGenerator(low,x.cut.payload,x.cut.id))),x.first);
      assert.deepEqual(step(own(role.restoreGenerator(low,x.after.payload,x.after.id))),x.next);
    }
    if ('centered_decision' in peer || 'centered_contract' in peer) {
      assert.equal(peer.centered_contract,'spiraltorch.centered_pair_bridge.v1');
      const sent=peer.centered_decision;assert.deepEqual(centered,sent);
      const rec=own(Type.fromJson(sent.role.payload,sent.role.id));
      assert.deepEqual(step(own(rec.restoreGenerator(low,sent.cut.payload,sent.cut.id))),sent.next);
    }
    if ('decision_landmarks' in peer || 'decision_landmark_contract' in peer) {
      assert.equal(peer.decision_landmark_contract, 'spiraltorch.decision_landmark_bridge.v1');
      const sent = peer.decision_landmarks;
      assert.deepEqual(landmarks, sent);
      const received = own(Type.fromJson(sent.role.payload, sent.role.id));
      assert.deepEqual(step(own(received.restoreGenerator(low, sent.cut.payload, sent.cut.id))), sent.next);
    }
    if ('cue_carrier' in peer || 'cue_carrier_contract' in peer) {
      assert.equal(peer.cue_carrier_contract, 'spiraltorch.prefix_cue_carrier_bridge.v1');
      assert.deepEqual(peer.cue_carrier, carrier);
      for (const item of Object.values(peer.cue_carrier)) {
        const received = own(Type.fromJson(item.role.payload, item.role.id));
        assert.deepEqual(step(own(received.restoreGenerator(low,item.cut.payload,item.cut.id))),item.next);
      }
    }
    if('match_contract' in peer || 'match' in peer){
      assert.equal(peer.match_contract,'spiraltorch.matched_prefix_bridge.v1');
      assert.deepEqual(peer.match,match);
      for (const trial of peer.match.trials) if(trial.result){
        const {role,cut,next}=trial.result;
        const received=own(Type.fromJson(role.payload,role.id));
        assert.deepEqual(step(own(received.restoreGenerator(low,cut.payload,cut.id))),next);
      }
    }
    if (peer.rival) assert.deepEqual(peer.rival, rival);
    if (peer.factors) assert.deepEqual(peer.factors, factors);
    if (peer.endpoint) assert.deepEqual(peer.endpoint, endpoint);
    // Published v1 witnesses predate the rotation extension. A versioned peer
    // must include the complete extension, including the actual restore.
    if ('rotation_contract' in peer || 'rotation' in peer) {
      if ('rotation_contract' in peer) assert.equal(peer.rotation_contract, 'spiraltorch.prefix_rotation_bridge.v1');
      assert.deepEqual(peer.rotation, rotation);
      const rotPeer=own(Type.fromJson(peer.rotation.trained.payload,peer.rotation.trained.id));
      const rotResume=own(rotPeer.restoreGenerator(view,peer.rotation.cut.payload,peer.rotation.cut.id));
      assert.deepEqual(step(rotResume),secondRot);
    }
    assert.equal(peer.schema, c.schema);
    assert.deepEqual(peer.artifacts, wires);
    assert.deepEqual(peer.logits, logits);
    assert.deepEqual(peer.checkpoint, cut);
    assert.deepEqual(peer.reports, reports);
    if (peer.precision_json) assert.equal(peer.precision_json, precisionJson);
    if (peer.reversal) assert.deepEqual(peer.reversal, reversal);
    if (peer.scope) assert.deepEqual(peer.scope, scope);
    assert.deepEqual(peer.prefix, prefix);
    if (peer.companion) {
      assert.deepEqual(peer.companion, companion);
      const sent = own(Type.fromJson(peer.companion.artifact.payload, peer.companion.artifact.id));
      const sentCut = peer.companion.checkpoint;
      const continued = own(sent.restoreGenerator(linkedView, sentCut.payload, sentCut.id));
      assert.deepEqual(checkpoint(continued), linkedCut);
      assert.deepEqual(step(continued), linkedReports[2]);
      assert(continued.finished);
    }
    const peerPrefix = own(Type.fromJson(peer.prefix.artifact.payload, peer.prefix.artifact.id));
    const prefixReplay = own(peerPrefix.restoreGenerator(view, peer.prefix.checkpoint.payload, peer.prefix.checkpoint.id));
    assert.deepEqual(checkpoint(prefixReplay), prefixCut);
    for (const row of prefixRows.slice(1)) assert.deepEqual(step(prefixReplay), row);
    assert(prefixReplay.finished);
    if (peer.training) {
      assert.deepEqual(peer.training.candidate, training.candidate);
      for (const k of ['before_nll', 'after_nll']) {
        assert(Math.abs(peer.training[k] - training[k]) <= 2e-12);
      }
    }
    const peerRole = own(Type.fromJson(peer.artifacts.full.payload, peer.artifacts.full.id));
    const resumed = own(peerRole.restoreGenerator(view, peer.checkpoint.payload, peer.checkpoint.id));
    assert.deepEqual(checkpoint(resumed), peer.checkpoint);
    for (const want of reports.slice(1)) assert.deepEqual(step(resumed), want);
    peerReplay = resumed.finished;
    assert(peerReplay);
  }
  writeFileSync(output, JSON.stringify({
    schema: c.schema, artifacts: wires, logits, shifts, checkpoint: cut, reports, training,
    precision_json: precisionJson, reversal, scope, prefix, companion, rival, factors, endpoint,
    rotation_contract: 'spiraltorch.prefix_rotation_bridge.v1', rotation,
    match_contract: 'spiraltorch.matched_prefix_bridge.v1', match, peer_replay: peerReplay,
    cue_carrier_contract: 'spiraltorch.prefix_cue_carrier_bridge.v1', cue_carrier: carrier,
    decision_landmark_contract: 'spiraltorch.decision_landmark_bridge.v1', decision_landmarks: landmarks,
    centered_contract:'spiraltorch.centered_pair_bridge.v1',centered_decision:centered,
    source_plane_contract:planeContract,source_plane:planeReply,
  }) + '\n', {flag: 'wx'});
  console.log(JSON.stringify({artifact: wires.full.id, checkpoint: cut.id, shifts, peer_replay: peerReplay}));
} finally {
  for (const value of owned.reverse()) value.free();
}
