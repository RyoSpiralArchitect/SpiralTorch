import {sampleTokenIdF32, sampleTokenDecisionJsonF32} from 'spiraltorch-wasm';
import type {NativeCausalLmWaveAttention} from 'spiraltorch-wasm';

type GuardArgs = Parameters<NativeCausalLmWaveAttention["stepGuardedIndexedJson"]>;

export function querySpans(wave: NativeCausalLmWaveAttention, ids: Uint32Array, ends: Uint32Array) {
    const one = wave.indexedRowGradients(ids, 6, 7, 0, 1);
    let all: ReturnType<NativeCausalLmWaveAttention["indexedPartitionGradients"]> | undefined;
    try {
        all = wave.indexedPartitionGradients(ids, 6, 7, ends);
        const ranges: Uint32Array = all.rowEnds;
        const gradients: Float32Array = all.spanGeometryGradients;
        return [ranges, gradients, one.geometryGradient] as const;
    } finally {
        one.free();
        all?.free();
    }
}

export function forwardGuard(wave: NativeCausalLmWaveAttention, ids: Uint32Array, heads: Uint32Array) {
    const forward = (...args: GuardArgs) => wave.stepGuardedIndexedJson(...args);
    const ordinary: GuardArgs = [ids, 6, 7, ids, 6, 7, heads, .05, 0, 0, 0];
    const bounded: GuardArgs = [ids, 6, 7, ids, 6, 7, heads, .05, 0, 0, 0, 0, 2];
    // @ts-expect-error a start alone cannot select a query span
    wave.stepGuardedIndexedJson(ids, 6, 7, ids, 6, 7, heads, .05, 0, 0, 0, 0);
    // @ts-expect-error a forwarded call must also provide both bounds
    forward(ids, 6, 7, ids, 6, 7, heads, .05, 0, 0, 0, undefined, 2);
    return [forward(...ordinary), forward(...bounded)];
}

export function sampleRow(scores: Float32Array, history: Uint32Array, u: number, config: string): [number, string] {
    return [sampleTokenIdF32(scores, history, u, config), sampleTokenDecisionJsonF32(scores, history, u, config)];
}

import {CausalLmDeclaredBatch, GeometryAdapterArtifact, NativeCausalLm, NativeCausalLmContext, NativeCausalLmLineTrainingSession} from 'spiraltorch-wasm';
import type {CausalLmLineGradients} from 'spiraltorch-wasm';
import type {NativeCausalLmKeyedReadout} from 'spiraltorch-wasm';
import {NativeCausalLmPairedRoleBank} from 'spiraltorch-wasm';
import type {PairedRoleBankStep, PairedRoleCommonStep} from 'spiraltorch-wasm';
import {NativeCausalLmBoundRoleArtifact, NativeCausalLmSpanKeySelector} from 'spiraltorch-wasm';
import type {NativeCausalLmSpanInventory, NativeCausalLmSpanQueryGenerator} from 'spiraltorch-wasm';
import type {NativeCausalLmProjectedContinuationFit} from 'spiraltorch-wasm';

export function continuationProposals(fit: NativeCausalLmProjectedContinuationFit): [string, string] {
    // @ts-expect-error a route loss is not a continuation mode
    fit.proposeJson("response");
    return [fit.proposeJson("boost_successor"), fit.proposeJson("defer_delimiter")];
}

export function addressedSuccessorPolicy(head: NativeCausalLmBoundRoleArtifact, wrong: NativeCausalLmBoundRoleNllCases, spans: NativeCausalLmSourceRadiusCases): string {
    // @ts-expect-error a token NLL bank is not a span radius bank
    head.proposeSpanSuccessorTrustStep(wrong, 1);
    head.proposeSpanSuccessorTrustStep(spans, 1).free();
    const successor = head.withSpanSuccessor("addressed_logit");
    try { return successor.spanSuccessorJson; } finally { successor.free(); }
}

export function compareEligibilityPolicy(fitted: NativeCausalLmSpanKeySelector): string | undefined {
    const gap = fitted.withScopeAdmission("gap_only");
    try { return gap.eligibilityReportJson(); } finally { gap.free(); }
}

export function admissionProbe(prior: NativeCausalLmSpanKeySelector, source: NativeCausalLmSpanKeySelector,
    head: NativeCausalLmBoundRoleArtifact, model: NativeCausalLm, plan: string): string | undefined {
    const gate = prior.fitRankAdmission(head, model, 'transformer.h.11.mlp', plan, 'lanes');
    try {
        const composed = source.withRankAdmission(gate);
        try { return composed.rankAdmissionReportJson(); } finally { composed.free(); }
    } finally { gate.free(); }
}

export function transferScope(prior: NativeCausalLmSpanKeySelector, scope: NativeCausalLmSpanKeySelector): string | undefined {
    const composed = prior.withFrozenScope(scope);
    try { return composed.sourceScopeSelectorId; } finally { composed.free(); }
}

export function fitModifierResidual(base: NativeCausalLmSpanKeySelector, head: NativeCausalLmBoundRoleArtifact,
    model: NativeCausalLm, plan: string): string | undefined {
    const fitted = base.fitScopeResidual(head, model, 'transformer.h.11.mlp', plan);
    try { return fitted.frozenSelectorId; } finally { fitted.free(); }
}

export function fitAndReadOmission(model: NativeCausalLm, head: NativeCausalLmBoundRoleArtifact,
    inv: NativeCausalLmSpanInventory, suffix: Uint32Array, grammar: string, labels: string) {
    const fitted = head.fitSpanKeySelector(model, 'transformer.h.11.mlp', grammar, labels);
    try {
        const restored = NativeCausalLmSpanKeySelector.fromJson(fitted.toJson(), fitted.selectorId);
        try {
            const cursor = restored.queryGenerator(head, inv, suffix, 4);
            try { return {features: restored.featureSource, decision: cursor.selectionJson(), token: cursor.stepTokenId(), fit: restored.fitReportJson()}; }
            finally { cursor.free(); }
        } finally { restored.free(); }
    } finally { fitted.free(); }
}

export function firstInventoryToken(model: NativeCausalLm, head: NativeCausalLmBoundRoleArtifact,
    prefix: Uint32Array, suffix: Uint32Array): number | undefined {
    const inventory: NativeCausalLmSpanInventory = head.prepareSpanInventory(model,
        'transformer.h.11.mlp', prefix, 65536, '{"boundary_id":13,"max_prefix_tokens":20,"max_query_tokens":5}');
    try {
        const cursor: NativeCausalLmSpanQueryGenerator = head.inventoryQueryGenerator(inventory, suffix, 4);
        try { return cursor.stepTokenId(); } finally { cursor.free(); }
    } finally { inventory.free(); }
}
import type {CausalLmBoundRoleGenerationCheckpoint, NativeCausalLmBoundRoleGenerator} from 'spiraltorch-wasm';
import type {CausalLmRoleSite, PairedRoleCueGradient} from 'spiraltorch-wasm';
import type {NativeCausalLmPreparedBoundRoleContinuation} from 'spiraltorch-wasm';
import type {NativeCausalLmBoundRolePrefix} from 'spiraltorch-wasm';
export function sourceGeometry(a: NativeCausalLmBoundRoleArtifact, prefix: NativeCausalLmBoundRolePrefix,
    bank: NativeCausalLmBoundRoleNllCases, spans: NativeCausalLmSourceRadiusCases, prompt: Uint32Array): void {
    prefix.bindSuffixFromPrefixKeys(prompt, 3).free();
    a.withSourcePlaneTurn(-0.25).free();
    a.proposeCrossedSourcePlaneStep(bank, prompt, "factorized", 0.125).free();
    const role = a.withSuffixValueSpans(0, 6, 2, true);
    try {
        role.withSpanPrefixKeys(true).free();
        role.proposeSpanTrajectoryStep(spans, 0.125, "full_answer").free();
        role.withoutSuffixValueSpans().free();
    } finally { role.free(); }
}
export function successorCredit(c: NativeCausalLmPreparedBoundRoleContinuation, a: NativeCausalLmBoundRoleArtifact): string {
    const step = c.proposeSuccessorCredit(a, '{"rivals":1,"mix":0.5}', 1/64);
    try {const role=step.takeArtifact(); try{return step.reportJson();} finally {role?.free();}}
    finally {step.free();}
}
export function witnessed(c: NativeCausalLmPreparedBoundRoleContinuation, a: NativeCausalLmBoundRoleArtifact, l: NativeCausalLmPreparedBoundRoleContinuation, r: NativeCausalLmPreparedBoundRoleContinuation): string {
    const step=c.proposeWitnessedSuccessorCredit(a,l,r,'{"rivals":1,"mix":0.5}',1/64);
    try {const role=step.takeArtifact();try{return step.reportJson();}finally{role?.free();}}
    finally {step.free();}
}
export function finiteTrialIds(c: NativeCausalLmPreparedBoundRoleContinuation, a: NativeCausalLmBoundRoleArtifact): string[] {
    const trials = c.decisionGradientTrials(a, 1, '{"rivals":1,"mix":0.5}', 1/64);
    if (!trials) return [];
    try { return Object.values(trials).map(x => x.artifactId); }
    finally { for (const t of Object.values(trials)) t.free(); }
}
export function gradientComponents(c: NativeCausalLmPreparedBoundRoleContinuation, a: NativeCausalLmBoundRoleArtifact): string {
    return c.decisionGradientComponentsJson(a, '{"rivals":1,"mix":0.5}');
}
import type {NativeCausalLmBoundRoleNllCases, NativeCausalLmSourceRadiusCases} from 'spiraltorch-wasm';

type NllInput = Parameters<NativeCausalLmBoundRoleArtifact['proposeCrossedSourcePlaneStep']>[0];
type RadiusInput = Parameters<NativeCausalLmBoundRoleArtifact['fitSourcePlaneRadius']>[0];
type OnlyHandle<T, Right, Wrong> = Right extends T ? (Wrong extends T ? false : true) : false;
type RequireHandle<T extends true> = T;
export type CrossedNeedsNll = RequireHandle<OnlyHandle<NllInput, NativeCausalLmBoundRoleNllCases, NativeCausalLmSourceRadiusCases>>;
export type RadiusNeedsRadius = RequireHandle<OnlyHandle<RadiusInput, NativeCausalLmSourceRadiusCases, NativeCausalLmBoundRoleNllCases>>;

import type {AutogradTensor} from 'spiraltorch-wasm';

export function crossedTraining(x: AutogradTensor, a: NativeCausalLmBoundRoleArtifact,
    bank: NativeCausalLmBoundRoleNllCases, prompt: Uint32Array,
    one: NativeCausalLmPreparedBoundRoleContinuation, two: NativeCausalLmPreparedBoundRoleContinuation,
    plan: string): number {
    const loss: AutogradTensor = x.crossedRoleLoss(0, 1);
    loss.free();
    one.proposeRoleDoublet(two, a, plan).free();
    a.proposeCrossedFirstStep(bank, prompt, 0.5, 1 / 64).free();
    a.proposeCrossedFirstOutsideStep(bank, prompt, 0.5, "hardest", 0.25, 1 / 64).free();
    return x.crossedRoleContrast(0, 1).binding;
}

export function rivalTransition(sample: NativeCausalLmPreparedBoundRoleContinuation, origin: NativeCausalLmBoundRoleArtifact, trial: NativeCausalLmBoundRoleArtifact): string {
    return sample.compareDecisionRivalsJson(origin, trial, 2);
}

export function continuationAlternatives(artifact: NativeCausalLmBoundRoleArtifact, bank: NativeCausalLmBoundRoleNllCases, plan: string): string[] {
    const {full, membership, conditional} = artifact.proposeContinuationNllAlternatives(bank, plan);
    try { return [full.reportJson(), membership.reportJson(), conditional.reportJson()]; }
    finally { full.free(); membership.free(); conditional.free(); }
}

export function compareSourceObjectives(c: NativeCausalLmPreparedBoundRoleContinuation, a: NativeCausalLmBoundRoleArtifact, forms: Uint32Array): string[] {
    const updates = c.proposeSourcePlaneAlternatives(a, forms, 1/8);
    try { return [updates.full.reportJson(), updates.membership.reportJson(), updates.conditional.reportJson()]; }
    finally { for (const update of Object.values(updates)) update.free(); }
}

export function pairedRoleScore(report: PairedRoleCueGradient): [number, boolean] {
    const {half_difference, gaps} = report.score;
    return [half_difference, gaps[0] > 0 && gaps[1] < 0];
}

export function roleCue(a: NativeCausalLmKeyedReadout, c: NativeCausalLmKeyedReadout, b: Float32Array, d: Float32Array): [Float32Array,string,string] {
    return [a.roleCueLogits(b,d,16), c.roleCueNllGradientJson(b,d,4,16), a.pairedRoleCueGradientJson(c,b,d,7,4,16,'anchored_rank',0,1)];
}

export function pairedRoleAt(a: NativeCausalLmKeyedReadout, c: NativeCausalLmKeyedReadout, b: Float32Array, d: Float32Array, site: CausalLmRoleSite): string {
    return a.pairedRoleCueGradientJson(c,b,d,7,4,16,'weakest_lane',undefined,undefined,site);
}

export function proposePairedRole(a: NativeCausalLmKeyedReadout, c: NativeCausalLmKeyedReadout, b: Float32Array, d: Float32Array): string {
    return a.proposePairedRoleStepJson(c,b,d,7,4,16,"residual",1/1024,"common");
}

export function guardPairedRole(a: NativeCausalLmKeyedReadout, c: NativeCausalLmKeyedReadout, b: Float32Array, d: Float32Array): [number, PairedRoleBankStep, PairedRoleCommonStep] {
    const bank = new NativeCausalLmPairedRoleBank();
    try {
        bank.add(a, c, 7, 4);
        const primary: PairedRoleBankStep = JSON.parse(bank.proposeStepJson(0, b, d, 16, "normalized", 1/1024, "raw_maximin"));
        const common: PairedRoleCommonStep = JSON.parse(bank.proposeCommonStepJson(b, d, 16, "normalized", 1/1024));
        return [bank.pairCount, primary, common];
    } finally {
        bank.free();
    }
}

export function mixedRoleRoutes(): NativeCausalLmPairedRoleBank {
    const bank = NativeCausalLmPairedRoleBank.withRoutePolicy("pair_local");
    if (bank.routePolicy !== "pair_local") throw new Error("missing selector scope");
    return bank;
}

export function marginProposal(a: NativeCausalLmKeyedReadout, b: Float32Array, d: Float32Array): string {
    return a.proposeRoleCueMarginJson(b,d,7,4,16,0.015625,0.25);
}

export function normalizedRoleContrast(a: NativeCausalLmKeyedReadout, d: Float32Array): string {
    return a.normalizedRoleContrastJson(d, 7, 4);
}

export function roleSite(a: NativeCausalLmKeyedReadout, b: Float32Array, d: Float32Array): [Float32Array, string] {
    return [a.roleCueLogitsAt(b,d,16,"residual"), a.roleCueMarginGradientAtJson(b,d,7,4,16,"normalized")];
}

export function fitCueAxis(m: NativeCausalLm, path: string, flat: Uint32Array, lengths: Uint32Array, targets: Uint32Array): string {
    return m.fitTokenCueAxisJson(path, flat, lengths, targets, 0, 16, 256);
}

export function cueFromObservedToken(m: NativeCausalLm, path: string, ids: Uint32Array, cue: Float32Array) {
    const p: NativeCausalLmKeyedReadout = m.prepareTokenRoutedReadout(path, ids, 1024, 1, 3, 5);
    try { const route: string | undefined = p.cueRouteJson(); return {route, logits:p.logits(cue, 1, null),
        polarity:p.logits(cue, 1, 0.5), gradient:p.tokenNllGradientJson(cue, 7, 1, 0.5)}; }
    finally { p.free(); }
}

export function cuedNextToken(m: NativeCausalLm, path: string, ids: Uint32Array, cue: Float32Array, target: number) {
    const p: NativeCausalLmKeyedReadout = m.prepareKeyedReadout(path, ids, 1024);
    try {
        const logits: Float32Array = p.logits(cue, 1);
        const report: string = p.tokenNllGradientJson(cue, target, 1);
        const next = p.withSuffix(Uint32Array.of(target));
        try { return {logits, report, count:next.tokenCount, width:p.width, cache:next.cacheValues}; }
        finally { next.free(); }
    } finally { p.free(); }
}

export function pairStep(model: NativeCausalLm, left: CausalLmLineGradients, right: CausalLmLineGradients) {
    const alignment: string = model.geometryUnitPairAlignmentJson(left, right);
    const step = model.stepGeometryUnitPair(left, right, 1/32);
    const receipt: string = step.reportJson();
    return {alignment, receipt, next: step.intoModel()};
}

export function usesPortableHostMath(model: NativeCausalLm): boolean {
    return model.hostAttentionExp === 'portable_libm_exp_f64.v1'
        && model.hostGeluTanh === 'portable_libm_tanh_f32.v1';
}

export function importFile(config: string, file: Blob): Promise<NativeCausalLm> {
    return NativeCausalLm.fromGpt2Blob(config, file);
}

export async function importFileWithProgress(config: string, file: Blob): Promise<NativeCausalLm> {
    const job = NativeCausalLm.startGpt2Blob(config, file);
    try {
        const progress: string = job.progressJson();
        if (!progress) job.cancel();
        return await job.result();
    } finally { job.free(); }
}

export function boundRoleCursor(model: NativeCausalLm, path: string, ids: Uint32Array,
    roleJson: string, roleId: string, configJson: string): NativeCausalLmBoundRoleGenerator {
    const view = model.withForwardReadoutStorage("original_packed");
    const readout = view.prepareBoundRoleReadout(path, ids, 1024,
        '{"position":2,"positive_id":3,"negative_id":5}', '{"positions":[0,1],"axes":[0,2]}');
    const artifact = NativeCausalLmBoundRoleArtifact.fromJson(roleJson, roleId);
    try {
        const cursor = artifact.generator(readout, ids, configJson);
        try {
            const step: [string, Float32Array] | undefined = cursor.stepWithLogits();
            const sample: string | undefined = step?.[0];
            const checkpoint: CausalLmBoundRoleGenerationCheckpoint = cursor.checkpoint();
            try {
                const restored = artifact.restoreGenerator(readout, checkpoint.payload, checkpoint.id, ids);
                const tokens: Uint32Array = restored.generatedIds;
                if (sample === undefined || !tokens.length) { restored.free(); throw Error("empty cursor"); }
                return restored;
            } finally { checkpoint.free(); }
        } finally { cursor.free(); }
    } finally { artifact.free(); readout.free(); view.free(); }
}

export function withPanels(model: NativeCausalLm, budget: number): NativeCausalLm | undefined {
    const kernel: "portable_rust" | "wasm_simd128_x2" = model.readoutPanelLaneKernel;
    if (model.readoutPanelBytes > budget) return undefined;
    const view = model.withPreparedReadoutPanels(budget);
    if (view.preparedReadoutPanelBytes !== model.readoutPanelBytes || view.readoutPanelLaneKernel !== kernel) {
        view.free();
        throw Error("unexpected panel view");
    }
    return view;
}

export function profileCursor(cursor: NativeCausalLmBoundRoleGenerator, count: number): string {
    return cursor.advanceIdsProfiledJson(count);
}

export function initDampedTransport(model: NativeCausalLm, path: string): number {
    const damped = model.withDampedPrefixTransport(path, '{"rotation":"quarter_turn","retention":0.75}');
    try { return damped.dampedPrefixTransportRetention(path); }
    finally { damped.free(); }
}

export function initKeyedTransport(model: NativeCausalLm, path: string): number {
    const branch = model.withKeyedDampedPrefixTransport(path, '{"learnable_retention":false}');
    try { return branch.dampedPrefixTransportRetention(path); }
    finally { branch.free(); }
}

export function queryCachedHistory(ctx: NativeCausalLmContext, path: string, cue: Float32Array): Float32Array {
    if (cue.length !== ctx.keyedPrefixWidth(path)) throw Error('wrong cue width');
    return ctx.readKeyedPrefix(path, cue);
}

export function cachedCueGradient(ctx: NativeCausalLmContext, path: string, cue: Float32Array, upstream: Float32Array): Float32Array {
    return ctx.readKeyedPrefixCueVjp(path, cue, upstream);
}

export function scoreChoices(model: NativeCausalLm, prompt: Uint32Array, choices: Uint32Array, gold: number): string {
    return model.scoreTokenMenuJson(prompt, choices, gold);
}

export function chunkedPrefill(model: NativeCausalLm, ids: Uint32Array) {
    const plan: string = model.planChunkedPrefillJson(ids.length, 1024, 2);
    const baseline: NativeCausalLmContext = model.prefillChunked(ids, 1024);
    try {
        const optimized: NativeCausalLmContext = model.prefillChunkedLastOutput(ids, 1024, 2);
        try {
            return {plan, baseline: baseline.nextLogits(), optimized: optimized.nextLogits()};
        } finally { optimized.free(); }
    } finally { baseline.free(); }
}

export function jointLine(geometry: NativeCausalLm, prompt: Uint32Array, flat: Uint32Array, lengths: Uint32Array) {
    const m = geometry.withLora(0, 2, 2);
    try {
        const g = m.lineAdaptationGradients(prompt, flat, lengths, 0, '{"kind":"set"}', 'joint');
        try {
            const promptId: string | undefined = g.linePromptId;
            void promptId;
            const step = m.stepLineGradientAtDistance(g, 1/256);
            const report: string = step.reportJson();
            void report;
            const n = step.intoModel();
            try { return n.withLoraJson(n.loraJson(), n.loraArtifactId!); }
            finally { n.free(); }
        } finally { g.free(); }
    } finally { m.free(); }
}

export function tryScheduledStep(s: NativeCausalLmLineTrainingSession): string | undefined {
    return s.attemptStepJson();
}

export function frozenPlacement(m: NativeCausalLm, path: string) {
    const base = m.freezeLora();
    try {
        const id: string | undefined = base.frozenLoraArtifactId;
        const weights: string = base.frozenLoraJson();
        return {id, weights, model: base.withSingleGeometryAt(path)};
    } finally { base.free(); }
}

export function resumeLine(origin: NativeCausalLm, plan: string, checkpoint: string, pin: string) {
    const s = NativeCausalLmLineTrainingSession.fromJson(origin,plan,checkpoint,pin);
    try {
        const step: string | undefined = s.stepJson();
        const next = s.checkpoint();
        try { return {step,payload:next.payload,id:next.id,updates:s.completedUpdates}; }
        finally { next.free(); }
    } finally { s.free(); }
}

export function update(config: string, weights: Uint8Array, geometry: string, id: string, wire: string) {
    const base = NativeCausalLm.fromGpt2(config, weights);
    const art = GeometryAdapterArtifact.fromJson(geometry, id, base.baseModelIdentity);
    const model = base.withGeometry(art);
    const batch = CausalLmDeclaredBatch.fromJson(wire);
    try {
        const g = model.geometryLineGradients(Uint32Array.of(2),Uint32Array.of(1,3),Uint32Array.of(1,1),0,'{"kind":"set"}', 256);
        try {
            const work: string = g.trainingWorkJson();
            const named: string = g.parameterGradientsJson();
            const loss: string = g.reportJson();
            void [work,named,loss];
            model.stepLineGeometrySgd(g, 0.01).free();
        } finally { g.free(); }
        const step = model.stepDeclaredSetGeometryAtDistance(batch, 1/65536);
        const receipt: string = step.reportJson();
        const result = step.intoModel();
        try {
            const ctx: NativeCausalLmContext = result.prefill(Uint32Array.of(2), 1024);
            let logits: Float32Array;
            let scores: string;
            try {
                scores = ctx.scoreLinesJson(Uint32Array.of(1, 1, 2), Uint32Array.of(1, 2), 0, 256);
                const child = ctx.withSuffix(Uint32Array.of(1, 0));
                try { logits = child.nextLogits(); } finally { child.free(); }
            } finally { ctx.free(); }
            const saved: GeometryAdapterArtifact | undefined = result.geometryArtifact();
            try { return {receipt, logits, scores, artifact: saved?.toJson()}; }
            finally { saved?.free(); }
        } finally { result.free(); }
    } finally { batch.free(); model.free(); art.free(); base.free(); }
}
