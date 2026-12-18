// Check the same calls against the packaged declarations and wasm-bindgen output.
'use strict';
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const packages = process.argv.slice(2);
if (packages.length === 1 && packages[0] === '--handwritten-only') {
    packages.pop();
} else if (packages.length === 0) {
    throw Error('expected a generated package.js path or --handwritten-only');
}

function contract(moduleName) {
    return `
import {MetricPairGradients, MetricPairParameters, ProjectedQueryMixture, ProjectedQueryGradients, ProjectedQueryAttention, ProjectedQueryAttentionGradients, NativeCausalLm, CausalLmRouterLoss, ProjectedQueryContext, QueryGeometryRouter} from ${JSON.stringify(moduleName)};
import type {ProductMetricRace, ProductMetricBudget, ProductMetricTracker, ProductMetricBank, ProductMetricRecall, ProductMetricAlignment, ProductMetricRefinement} from ${JSON.stringify(moduleName)};
const shape = [1, 1, 1, 1, 2] as const;
const pair = Float32Array.of(1, 3);
declare const lm: NativeCausalLm;
const encoder = lm.metricEncoder(0, 1, pair, pair, -1, 0.875);
const source: 'combined' | 'token' | 'position' = encoder.withChartSource('position').chartSource;
const productBasis: 'fisher_rao' | 'poincare' | 'complex_projective' = encoder.withProductMetric('complex_projective').productMetric;
// @ts-expect-error a chart source is not a product metric
encoder.withProductMetric('position');
const mask: Uint32Array = encoder.withMaskedChartTokens(Uint32Array.of(0)).maskedChartTokens;
// @ts-expect-error chart IDs must be unsigned
encoder.withMaskedChartTokens(Int32Array.of(1));
// @ts-expect-error a score basis is not a chart source
encoder.withChartSource('energy');
const encoded: Float32Array = encoder.coordinates(Uint32Array.of(1), 1, 1);
const trained = encoder.lossGradients(Uint32Array.of(1,2),1,2,Int32Array.of(-100,2));
const dk: number = trained.curvatureGradient;
const newEncoder = trained.sgd(1, 0, 0);
const newLogits: Float32Array = newEncoder.logits(Uint32Array.of(1),1,1,true);
const newCache = newEncoder.prefill(Uint32Array.of(1), 100);
const nextLogitsFromEncoder: Float32Array = newCache.withSuffix(Uint32Array.of(2)).nextLogits();
// @ts-expect-error a coordinate array is not an ID buffer
encoder.coordinates(encoded,1,1);
// @ts-expect-error three rates are required
trained.sgd(1);
const auto = lm.queryGeometry(0, pair, -1, 0.9, 0, 0.5);
const policyEncoder = encoder.withQueryPolicy(auto);
const product = policyEncoder.product(encoder.withChartSource('token'));
const [left, right] = product.lossGradients(Uint32Array.of(1,2),1,2);
const [pickedLeft, pickedRight, distance] = product.selectMetricGradients(Uint32Array.of(1,2),1,2,1);
const names: string[] = distance.metrics;
const candidateLosses: Float32Array = distance.losses;
const decision: number[] = [distance.selected, distance.targetTokens, distance.forwardPasses];
// @ts-expect-error a selection is immutable
distance.selected = 0;
distance.encoder.free();
distance.free();
pickedLeft.free();
pickedRight.free();
// @ts-expect-error the selected side is required
product.selectMetricGradients(Uint32Array.of(1,2),1,2);
const bank: ProductMetricBank = product.policyBank(0, 1, true);
const trainedBank: ProductMetricBank = bank.step(Uint32Array.of(1,2),1,2,0,1);
const checkpointBank = trainedBank.checkpoint();
const restoredBank: ProductMetricBank = bank.restoreCheckpoint(checkpointBank.payload, checkpointBank.id);
// @ts-expect-error a separately held ID is required
bank.restoreCheckpoint(checkpointBank.payload);
// @ts-expect-error checkpoint bytes are not a token buffer
bank.restoreCheckpoint(Uint32Array.of(1), checkpointBank.id);
restoredBank.free();
checkpointBank.free();
const bankWork: number[] = [bank.factor, bank.suffixLen, bank.contexts, bank.selected, bank.steps, bank.forwardPasses];
const separate: boolean = bank.separateGates;
const distancesInBank: string[] = bank.metrics;
const bankLosses: Float32Array = bank.losses;
const fitChart: ProductMetricRefinement = trainedBank.refineChart(Uint32Array.of(1,2), 1, 2, 0.125);
const tuned: ProductMetricBank = fitChart.bank;
const chartStats: number[] = [fitChart.before, fitChart.proposal, fitChart.gradientNorm, tuned.refinements];
const protectedFit: ProductMetricRefinement = trainedBank.refineChartProtected(
    Uint32Array.of(1,2), 1, 2, Uint32Array.of(3), 1, 1, 0.125);
const protectedStats: number[] = [protectedFit.protectedRank, protectedFit.anchorDrift];
protectedFit.free();
const ranked: ProductMetricRefinement = trainedBank.refineChartRanked(
    Uint32Array.of(1,2), 1, 2, Uint32Array.of(1), 1, 1, 0.125, 0.5);
const rankStats: number[] = [ranked.appliedRadius, ranked.rankRejections, ranked.trials];
const session = trainedBank.rankedChartSession(Uint32Array.of(1), 1, 1, 0.125, 0.995,
    null, undefined, undefined, undefined, 0.5, 'paired');
const advanced: typeof session = session.advance(Uint32Array.of(1,2), 1, 2);
const lastAttempt: ProductMetricRefinement | undefined = advanced.last;
const sessionBank: ProductMetricBank = advanced.bank;
const sessionCounts: number[] = [advanced.appliedSteps, advanced.remainingSteps, advanced.committedMargin];
lastAttempt?.free();
sessionBank.free();
advanced.free();
session.free();
// @ts-expect-error a reference batch must be a Uint32Array
trainedBank.rankedChartSession(new Float32Array(2), 1, 2, 0.125, 0.995);
const retained: number | undefined = ranked.retainedMargin;
const coverage: (number | undefined)[] = [ranked.referenceRank, ranked.visibleFraction, ranked.unseenNorm];
const rejected: number = ranked.visibilityRejections;
const direction: (number | undefined)[] = [ranked.marginGradientNorm, ranked.marginCosine];
const conflicts: number | undefined = ranked.marginConflicts;
const chosenScope: 'mean' | 'per_prompt' | undefined = ranked.appliedMarginScope;
const radii: number = ranked.radiiTried;
const seriesStats: number[] = [ranked.appliedSteps, ranked.initialLoss, ranked.finalLoss];
const committed: number | undefined = ranked.committedMargin;
const snapshotLogits: Float32Array = trainedBank.prefill(Uint32Array.of(1), 512).nextLogits();
ranked.free();
trainedBank.refineChartRanked(
    Uint32Array.of(1,2), 1, 2, Uint32Array.of(1,1), 2, 1, 0.125, 0, null, undefined, undefined, 0.04, 0.5, 'paired', 2).free();
// @ts-expect-error a step count must be numeric
trainedBank.refineChartRanked(Uint32Array.of(1,2), 1, 2, Uint32Array.of(1), 1, 1, 0.125, 0, null, undefined, undefined, 0.04, 0.5, 'paired', true);
trainedBank.refineChartRanked(
    Uint32Array.of(1,2), 1, 2, Uint32Array.of(1,1), 2, 1, 0.125, 0, null, undefined, undefined, 0.04, 0.5, 'paired').free();
trainedBank.refineChartRanked(
    Uint32Array.of(1,2), 1, 2, Uint32Array.of(1), 1, 1, 0.125, 0, null, undefined, undefined, 0.04, 0.5, 'per_prompt').free();
// @ts-expect-error unknown margin scopes cannot fall back to mean
trainedBank.refineChartRanked(Uint32Array.of(1,2), 1, 2, Uint32Array.of(1), 1, 1, 0.125, 0, null, undefined, undefined, 0.04, 0.5, 'other');
trainedBank.refineChartRanked(
    Uint32Array.of(1,2), 1, 2, Uint32Array.of(1), 1, 1, 0.125, 0, undefined, undefined, undefined, 0.04, 0.5).free();
// @ts-expect-error a steering strength must be numeric
trainedBank.refineChartRanked(Uint32Array.of(1,2), 1, 2, Uint32Array.of(1), 1, 1, 0.125, 0, null, undefined, undefined, 0.04, true);
trainedBank.refineChartRanked(
    Uint32Array.of(1,2), 1, 2, Uint32Array.of(1), 1, 1, 0.125, 0, undefined, undefined, undefined, 0.04).free();
// @ts-expect-error a supplied unseen slope limit must be numeric
trainedBank.refineChartRanked(Uint32Array.of(1,2), 1, 2, Uint32Array.of(1), 1, 1, 0.125, 0, null, undefined, undefined, "1");
trainedBank.refineChartRanked(
    Uint32Array.of(1,2), 1, 2, Uint32Array.of(1), 1, 1, 0.125, 0, Uint32Array.of(3), 1, 1).free();
// @ts-expect-error a numeric margin fraction is required
trainedBank.refineChartRanked(Uint32Array.of(1,2), 1, 2, Uint32Array.of(1), 1, 1, 0.125);
// @ts-expect-error references are token IDs
trainedBank.refineChartRanked(Uint32Array.of(1,2), 1, 2, new Float32Array(1), 1, 1, 0.125, 0);
// @ts-expect-error both anchor dimensions are required
trainedBank.refineChartProtected(Uint32Array.of(1,2), 1, 2, Uint32Array.of(3), 1, 0.125);
fitChart.free();
tuned.free();
// @ts-expect-error a numeric radius is required
trainedBank.refineChart(Uint32Array.of(1,2), 1, 2);
const [recalledLeft, recalledRight] = trainedBank.recall(Uint32Array.of(1));
const alignment: ProductMetricAlignment = trainedBank.alignChart(recalledRight, Uint32Array.of(2), Uint32Array.of(1), 0.25);
const alignmentStats: number[] = [alignment.pairedTokens, alignment.protectedRank, alignment.beforeSquared, alignment.proposalSquared, alignment.anchorDrift];
const applied: boolean = alignment.applied;
alignment.chart.free();
alignment.free();
// @ts-expect-error a positive ridge is required
trainedBank.alignChart(recalledRight, Uint32Array.of(2), Uint32Array.of(1));
const views: ProductMetricAlignment = trainedBank.alignViews(recalledRight, Uint32Array.of(2), Uint32Array.of(3), 0.25);
views.chart.free();
views.free();
// @ts-expect-error a positive ridge is required
trainedBank.alignViews(recalledRight, Uint32Array.of(2), Uint32Array.of(3));
const near: ProductMetricRecall = trainedBank.recallNearby(Uint32Array.of(2), recalledRight, 1, 0.1);
const origin: string = near.source;
const searchDistances: (number | undefined)[] = [near.nearestSquared, near.rivalSquared];
near.left.free();
near.right.free();
near.free();
// @ts-expect-error a gap threshold is required
bank.recallNearby(Uint32Array.of(2), recalledRight, 1);
// @ts-expect-error a boolean is required
product.policyBank(0, 1, 1);
// @ts-expect-error no label override in the last-token objective
bank.step(Uint32Array.of(1,2),1,2,0,1,Int32Array.of(-100,2));
bank.free();
trainedBank.free();
recalledLeft.product(recalledRight).free();
recalledLeft.free();
recalledRight.free();
const tracker: ProductMetricTracker = product.trackMetricPolicy(1, 0.25);
const tracked: ProductMetricTracker = tracker.step(Uint32Array.of(1,2),1,2,0,1);
tracker.free();
const evidence: Float64Array = tracked.credit;
const trackedLoss: Float32Array = tracked.losses;
const trackedNames: string[] = tracked.metrics;
const trackedWork: number[] = [tracked.steps, tracked.switches, tracked.factor, tracked.selected,
    tracked.switchCost, tracked.forwardPasses, tracked.targetTokens];
const trackedLeft = tracked.left, trackedRight = tracked.right;
// @ts-expect-error both rates are required
tracked.step(Uint32Array.of(1,2),1,2,1);
// @ts-expect-error cost is required
product.trackMetricPolicy(1);
tracked.free();
trackedLeft.product(trackedRight).free();
trackedLeft.free();
trackedRight.free();
const budget: ProductMetricBudget = product.budgetMetricPolicy(Uint32Array.of(1,2),1,2,1,16,0,1);
const horizons: Uint32Array = budget.horizons;
const tail: Float32Array = budget.continuation;
const reused: boolean = budget.reusedEndpoint;
const work: number[] = [budget.forwardPasses, budget.backwardPasses];
const budgetDecision: ProductMetricRace = budget.search;
const finalLeft = budget.left, finalRight = budget.right;
budget.free();
budgetDecision.free();
finalLeft.product(finalRight).free();
finalLeft.free();
finalRight.free();
// @ts-expect-error both rates are required
product.budgetMetricPolicy(Uint32Array.of(1,2),1,2,1,16,0);
const race = product.raceMetricPolicy(Uint32Array.of(1,2),1,2,1,3,0,1);
const raceUpdates: Uint32Array = race.updates;
const raceTrace: Float32Array = race.trace;
const raceWork: number[] = [race.selected, race.targetTokens, race.forwardPasses, race.backwardPasses];
const raceNames: string[] = race.metrics;
const raceLeft = race.left, raceRight = race.right;
race.free();
raceLeft.product(raceRight).free();
raceLeft.free();
raceRight.free();
// @ts-expect-error both rates are required
product.raceMetricPolicy(Uint32Array.of(1,2),1,2,1,3,0);
const policyFit = product.fitMetricPolicy(Uint32Array.of(1,2),1,2,1,3,0,1);
const fitLosses: Float32Array[] = [policyFit.losses, policyFit.trace];
const fitWork: number[] = [policyFit.selected, policyFit.steps, policyFit.targetTokens, policyFit.forwardPasses, policyFit.backwardPasses];
const fitNames: string[] = policyFit.metrics;
const fitLeft = policyFit.left, fitRight = policyFit.right;
policyFit.free();
fitLeft.product(fitRight).free();
fitLeft.free();
fitRight.free();
// @ts-expect-error both rates are required
product.fitMetricPolicy(Uint32Array.of(1,2),1,2,1,3,0);
// @ts-expect-error the selected candidate is immutable
policyFit.selected = 2;
const planeSlope: number = right.projectivePlaneGradient(1, 3);
const tangentSlopes: Float32Array = right.projectiveTangentGradients();
const [rayLeft, rayRight, ray] = product.searchProjectiveTangent(Uint32Array.of(1,2),1,2,1,0.25);
const rayLengths: Float64Array = ray.lengths;
const rayLosses: Float32Array = ray.losses;
const rayData: number[] = [ray.selected, ray.targetTokens, ray.gradientNorm, ray.forwardPasses, ray.backwardPasses];
// @ts-expect-error a measured step has immutable work counts
ray.forwardPasses = 4;
ray.encoder.free();
ray.free();
rayLeft.free();
rayRight.free();
// @ts-expect-error a numeric search radius is required
product.searchProjectiveTangent(Uint32Array.of(1,2),1,2,1,"0.25");
right.sgdProjectiveTangent(1, 0.25).free();
// @ts-expect-error a joint norm budget is required
right.sgdProjectiveTangent(1);
// @ts-expect-error the bound is a number
right.sgdProjectiveTangent(1, '0.25');
const [chosenLeft, chosenRight, selection] = product.selectProjectiveGradients(
    Uint32Array.of(1,2),1,2,1,0.25,2,Int32Array.of(-100,2)
);
const chosenAxes: Uint32Array = selection.axes;
const ranking: number[] = [selection.initialGradient, selection.candidates];
const selectedProbe = selection.probe;
selection.free();
selectedProbe?.free();
chosenLeft.free();
chosenRight.free();
// @ts-expect-error a plane budget is required
product.selectProjectiveGradients(Uint32Array.of(1,2),1,2,1,0.25);
// @ts-expect-error the selected plane may not have required probes
selectedProbe.free();
const planeProbe = product.probeProjectivePlane(Uint32Array.of(1,2),1,2,1,1,3,0.25);
const probeLosses: Float32Array = planeProbe.losses;
const probeScalars: number[] = [planeProbe.angle, planeProbe.angularCurvature, planeProbe.targetTokens];
planeProbe.encoder.free();
planeProbe.free();
const [adaptiveLeft, adaptiveRight, trial] = product.adaptiveProjectiveGradients(
    Uint32Array.of(1,2),1,2,1,1,3,0.25,Int32Array.of(-100,2)
);
const freshSlope: number = adaptiveRight.projectivePlaneGradient(1,3);
adaptiveLeft.free();
adaptiveRight.free();
if (trial !== null) trial.free();
// @ts-expect-error a trial may have been skipped
trial.free();
// @ts-expect-error labels must be signed
product.adaptiveProjectiveGradients(Uint32Array.of(1,2),1,2,1,1,3,0.25,Uint32Array.of(1,2));
// @ts-expect-error labels must be signed
product.probeProjectivePlane(Uint32Array.of(1,2),1,2,1,1,3,0.25,Uint32Array.of(1,2));
const rotated = right.sgdProjectivePlane(1, 3, 1).rotatedProjectivePlane(1, 3, planeSlope);
// @ts-expect-error angle must be numeric
rotated.rotatedProjectivePlane(1, 3, '0.5');
// @ts-expect-error a rate is required
right.sgdProjectivePlane(1, 3);
const composed = left.sgdJoint(1,0,0,1).product(right.sgd(1,0,0));
const nextProduct: Float32Array = composed.prefill(Uint32Array.of(1),512).withSuffix(Uint32Array.of(2)).nextLogits();
// @ts-expect-error a product accepts a metric encoder, not a gate
policyEncoder.product(auto);
const fixedMix = policyEncoder.withoutQueryPolicy();
const policyWeights: Float32Array = policyEncoder.forward(Uint32Array.of(1),1,1,true).weights;
const policyParameters: Float32Array | undefined = policyEncoder.policyParameters;
const decayControl: number | undefined = fixedMix.policyDecay;
const useEnergy: boolean | undefined = policyEncoder.policyUsesEnergy;
const policyLoss = policyEncoder.lossGradients(Uint32Array.of(1,2),1,2);
const policyGradient: Float32Array | undefined = policyLoss.policyGradients;
const learnedPolicy = policyLoss.sgdJoint(1,0,0,1);
const policyOnly: typeof learnedPolicy = policyLoss.sgdPolicy(0,1);
// @ts-expect-error slope rate is required
policyLoss.sgdPolicy(1);
// @ts-expect-error booleans are not rates
policyLoss.sgdPolicy(false,1);
const finalMix: Float32Array = learnedPolicy.prefill(Uint32Array.of(1),100).lastWeights;
// @ts-expect-error a metric encoder is not a query router
encoder.withQueryPolicy(fixedMix);
// @ts-expect-error policy rate is independent of the metric rates
policyLoss.sgdJoint(1,1,1);
const energy = lm.queryEnergy(0, pair, -1, 0.9, 0, 0.5);
const radial = energy.withSignedSourceEnergy();
const profiles: Float32Array = energy.prefixEnergy(Uint32Array.of(1,2),2,1);
const finalFeatures: Float32Array = energy.prefixFeatures(Uint32Array.of(1,2),2,1);
// @ts-expect-error input is token IDs, not feature values
energy.prefixFeatures(profiles, 2, 1);
const pivot: Float64Array = energy.prefixPivot(Uint32Array.of(1,2),2,1);
const odds: Float64Array = energy.pivotLogits(pivot);
const order: Uint32Array = QueryGeometryRouter.energyBatchOrder(profiles,2);
const bins: Uint32Array = QueryGeometryRouter.energyStrata(profiles,2);
// @ts-expect-error The profiles must be float32.
QueryGeometryRouter.energyStrata(Uint32Array.of(1,2),2);
// @ts-expect-error A list cannot masquerade as the f32 profile buffer.
QueryGeometryRouter.energyBatchOrder([0,1],2);
const angular = radial.withScoreBasis("signed_cosine");
const key: string = angular.scoreBasis;
energy.withScoreBasis(key).free();
angular.free();
// @ts-expect-error The score key must be a string.
energy.withScoreBasis(false);
const flags: boolean[] = [radial.usesInnovationEnergy, radial.usesSourceEnergy];
// @ts-expect-error Gate parameters must be a Float32Array.
lm.queryEnergy(0, [0,1], -1, 0.9, 0, 0.5);
radial.free();
energy.free();
const signed = auto.withSignedSourceAxis(0);
const axis: number | undefined = signed.sourceAxis;
signed.free();
// @ts-expect-error A source axis is numeric.
auto.withSignedSourceAxis(false);
const readQ = auto.forward(Uint32Array.of(1), 1, 1, true);
const lossQ = auto.lossGradients(Uint32Array.of(1,2), 1, 2, Int32Array.of(-100,2));
const nextQ = lossQ.sgd(0.5);
const joint = auto.qkvLossGradients(Uint32Array.of(1,2),1,2);
const opt = auto.adamw(0.9,0.999,1e-5);
const nextOpt = opt.step(joint,0.1,0.2,0,0.01);
const adamConfig: Float32Array = nextOpt.config;
const clocks: Uint32Array = nextOpt.steps;
const revision: number = nextOpt.revision;
const snapshot = nextOpt.checkpoint();
const loadedOpt = lm.restoreQueryAdamW(snapshot.payload, snapshot.id);
loadedOpt.router().free();
// @ts-expect-error not a query loss
opt.step(auto,0.1,0.1,0,0);
// @ts-expect-error a boolean must not freeze the gate
opt.step(joint,false,0.1,0,0);
// @ts-expect-error pin is mandatory
lm.restoreQueryAdamW(snapshot.payload);
loadedOpt.free();
snapshot.free();
nextOpt.free();
opt.free();
const qkv: Float32Array | undefined = joint.qkvGradients;
const jointGate = joint.sgdJoint(0.125, 0.25);
const weightsQkv: Float32Array = jointGate.qkvWeights;
const queryCheckpoint = jointGate.checkpoint();
const gatePayload: Uint8Array = queryCheckpoint.payload;
const gatePin: string = queryCheckpoint.id;
const resumedRouter: QueryGeometryRouter = lm.restoreQueryGeometry(gatePayload, gatePin);
resumedRouter.free();
// @ts-expect-error pin is mandatory
lm.restoreQueryGeometry(gatePayload);
// @ts-expect-error checkpoint data is a byte array, not the QKV matrix
lm.restoreQueryGeometry(weightsQkv, gatePin);
queryCheckpoint.free();
// @ts-expect-error SGD rates are numbers, not switches
joint.sgdJoint(0.1, false);
jointGate.free();
joint.free();
const centers: Float32Array = lossQ.featureCenters;
const variances: Float64Array = lossQ.featureVariances;
lossQ.stepAtDistance(0.1).free();
lossQ.stepCenteredAtDistance(0.1).free();
lossQ.stepPivotAtDistance(0.1,pivot,0).free();
lossQ.merge(lossQ).sgd(0.1).free();
// @ts-expect-error gradients alone are not a query geometry loss
lossQ.merge(lossQ.gradients);
// @ts-expect-error a single precision ordering profile is not a pivot
lossQ.stepPivotAtDistance(0.1,profiles,0);
// @ts-expect-error mobility is numeric, not a switch
lossQ.stepPivotAtDistance(0.1,pivot,false);
lossQ.stepVarianceAtDistance(0.1,0.02).free();
lossQ.stepVarianceAtDistance(0.1,0.02,variances[0]).free();
// @ts-expect-error Scalar reference variance must not coerce from a boolean.
lossQ.stepVarianceAtDistance(0.1,0.02,false);
lossQ.sgdCentered(0.5).free();
// @ts-expect-error Rates must be numeric.
lossQ.sgdCentered("0.5");
lossQ.sgdIntercepts(0.5).free();
// @ts-expect-error Rate must not be coerced from a boolean.
lossQ.sgdIntercepts(false);
const ctxQ = nextQ.prefill(Uint32Array.of(1), 1024);
const tailQ = ctxQ.withSuffix(Uint32Array.of(2));
const valuesQ: Float32Array[] = [readQ.weights,readQ.logits,auto.parameters,lossQ.gradients,tailQ.lastWeights,tailQ.nextLogits()];
const countsQ: number[] = [lossQ.loss,lossQ.targetTokens,tailQ.tokenCount,tailQ.cacheValues];
// @ts-expect-error Update labels can include -100.
auto.lossGradients(Uint32Array.of(1,2), 1, 2, Uint32Array.of(1,2));
// @ts-expect-error Suffix coordinates cannot be supplied from outside.
ctxQ.withSuffix(Uint32Array.of(2),pair);
for (const handle of [tailQ,ctxQ,nextQ,lossQ,readQ,auto]) handle.free();
const router = ProjectedQueryMixture.from_metric_pair([1,1,1,1], Float32Array.of(0), Float32Array.of(0), -1, pair);
const logits: Float32Array = lm.routerLogits(0, router, Uint32Array.of(1), true);
const loss: CausalLmRouterLoss = lm.routerLossGradients(0, router, Uint32Array.of(1, 2), Int32Array.of(-100, 2));
const targets: number = loss.targetTokens;
const routeGrad = loss.intoGradients();
const updated: Float32Array = routeGrad.sgd_shared_logits(1);
const metricGrad: MetricPairGradients = routeGrad.metric_gradients();
const candidate: MetricPairParameters = metricGrad.sgd(0.1, 0, 0.1);
const coordsAndGains: Float32Array[] = [metricGrad.coordinates, metricGrad.raw_gain, candidate.coordinates, candidate.raw_gain];
const curves: number[] = [metricGrad.curvature, candidate.curvature];
// @ts-expect-error Raw score gradients cannot be substituted for an SGD candidate.
const badMetric: MetricPairParameters = routeGrad;
// @ts-expect-error Every group requires a numeric rate.
metricGrad.sgd(true, 0, 0);
// @ts-expect-error Metric parameters are returned by the SGD method only.
new MetricPairParameters();
candidate.free();
metricGrad.free();
routeGrad.free();
const root: ProjectedQueryContext = lm.routerPrefill(0, router, Uint32Array.of(1), 1024);
const fork = root.withMetricSuffix(Uint32Array.of(2), Float32Array.of(0.25), pair);
const results: Float32Array[] = [fork.lastWeights, fork.nextLogits()];
const sizes: number[] = [root.tokenCount, fork.cacheValues];
// @ts-expect-error Inputs must be typed arrays.
root.withScoreSuffix(Uint32Array.of(2), [1,2,3,4], pair);
// @ts-expect-error Only a routed prefill yields this handle.
new ProjectedQueryContext();
fork.free();
root.free();
// @ts-expect-error Labels include the signed ignore sentinel.
lm.routerLossGradients(0, router, Uint32Array.of(1, 2), Uint32Array.of(1, 2));
// @ts-expect-error Only decoder training returns a loss handle.
new CausalLmRouterLoss();
router.free();
const tape = new ProjectedQueryMixture(shape, pair, pair);
const axes: Uint32Array = tape.shape;
const projectionShape: Uint32Array = tape.projection_shape;
const copy = new ProjectedQueryMixture(axes, pair, pair);
const backend: 'rust_f32_cpu' = copy.execution_backend;
const output: Float32Array = tape.output;
const weights: Float32Array = tape.weights;
const grad: ProjectedQueryGradients = copy.backward(Float32Array.of(1));
const components: Float32Array = grad.components;
const projection: Float32Array = grad.projection;
const shared: Float32Array = grad.sum_for_shared_logits();
const read: ProjectedQueryAttention = tape.causal_attention(pair, pair, pair, 2);
const readGrad: ProjectedQueryGradients = read.backward_router(read.output);
const jointRead: ProjectedQueryAttentionGradients = read.backward(read.output);
const qkvRead: Float32Array[] = [jointRead.query, jointRead.key, jointRead.value];
const routingRead: ProjectedQueryGradients = jointRead.intoRouter();
routingRead.free();
// @ts-expect-error Joint read gradients are not constructible.
new ProjectedQueryAttentionGradients();
// @ts-expect-error Joint read seeds must be binary32 arrays.
read.backward([1, 1]);
const table: Float32Array = readGrad.sgd_shared_logits(0.125);
tape.causal_attention(pair, pair, pair, 2, null, 1).free();
// @ts-expect-error Read seeds have the same Float32Array contract as Q/K/V.
read.backward_router([1, 1]);
// @ts-expect-error Learning rate must be a number.
readGrad.sgd_shared_logits(true);
// @ts-expect-error Only causal_attention creates a read tape.
new ProjectedQueryAttention();
readGrad.free();
read.free();
new ProjectedQueryMixture(axes, pair, pair, shared).free();
new ProjectedQueryMixture(axes, pair, pair, null).free();
// @ts-expect-error The shared table uses the same binary32 input contract.
new ProjectedQueryMixture(axes, pair, pair, new Float64Array(2));

// @ts-expect-error Ordinary shapes have exactly five axes.
new ProjectedQueryMixture([1, 1, 1, 2], pair, pair);
// @ts-expect-error Typed axes must be unsigned integers.
new ProjectedQueryMixture(pair, pair, pair);
// @ts-expect-error Scores are not ordinary arrays.
new ProjectedQueryMixture(shape, [1, 3], pair);
// @ts-expect-error Projected logits are not doubles.
new ProjectedQueryMixture(shape, pair, new Float64Array(2));
// @ts-expect-error Pullbacks also require binary32 input.
tape.backward([1]);
// @ts-expect-error Only backward() produces gradient handles.
new ProjectedQueryGradients();
// @ts-expect-error Snapshots do not have setters.
grad.projection = pair;
grad.free();
copy.free();
tape.free();
`;
}

const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'query-mixture-types-'));
try {
    const checks = ['spiraltorch-wasm', ...packages.map(file => path.resolve(file))];
    const sources = checks.map((name, i) => {
        const source = path.join(temporary, 'check-' + i + '.ts');
        fs.writeFileSync(source, contract(name));
        return source;
    });
    execFileSync('tsc', ['--noEmit', '--strict', '--skipLibCheck', '--target', 'es2022',
        '--module', 'esnext', '--moduleResolution', 'bundler', '--lib', 'es2022,dom,esnext.disposable',
        ...sources, path.resolve(__dirname, '../types/spiraltorch-wasm.d.ts')], {stdio: 'inherit'});
    console.log('Projected query TypeScript contracts passed:', checks.join(', '));
} finally {
    fs.rmSync(temporary, {recursive: true, force: true});
}
