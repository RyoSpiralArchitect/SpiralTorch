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
import {MetricPairGradients, MetricPairParameters, ProjectedQueryMixture, ProjectedQueryGradients, ProjectedQueryAttention, ProjectedQueryAttentionGradients, NativeCausalLm, CausalLmRouterLoss, ProjectedQueryContext, QueryGeometryRouter, QueryGeometryBlend} from ${JSON.stringify(moduleName)};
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
radial.withScoreBasis("odd_poincare").free();
radial.withScoreBasis("odd_past").free();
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
const pairLoss = auto.pairedLossGradients(Uint32Array.of(1,2,1,3), 2, 2, 0.5);
const pairUpdate = pairLoss.stepAtDistance(0.125);
const sharedGain: number = pairLoss.rawGainGradient;
const selfGradient: number = pairLoss.selfBiasGradient;
auto.withSelfBias(auto.selfBias + selfGradient).free();
pairLoss.stepWithGainAndSelfAtDistance(0.125).free();
// @ts-expect-error a boolean is not a score
auto.withSelfBias(false);
// @ts-expect-error a boolean is not a distance
pairLoss.stepWithGainAndSelfAtDistance(false);
pairLoss.stepWithGainAtDistance(0.125).free();
pairLoss.stepSplitGainAtDistance(0.125, 0.25).free();
// @ts-expect-error a boolean is not a squared distance share
pairLoss.stepSplitGainAtDistance(0.125, true);
auto.withRawGain(auto.rawGain + sharedGain).free();
// @ts-expect-error a boolean is not a gain
auto.withRawGain(false);
// @ts-expect-error a boolean is not a distance
pairLoss.stepWithGainAtDistance(false);
const trio = auto.blend(auto.withSignedSourceAxis(0), signed, new Float32Array(6));
const ordinaryTrio: typeof trio = trio.withoutQueryBias();
ordinaryTrio.free();
const tiltedTrio = trio.withKeyTilt();
const signedTrio = trio.withQueryAxis(0);
const queryAxis: number | undefined = signedTrio.queryAxis;
const projectedTrio = trio.fitQueryDirections(new Uint32Array(40), 8, 5, 0.5);
const directions: Float32Array | undefined = projectedTrio.queryDirections;
const queryFrame = new Float32Array(8);
const carriedBinding: Float32Array = trio.transportPairBinding(new Float32Array(8),queryFrame);
trio.withQueryFrame(queryFrame).free();
// @ts-expect-error a frame is a packed f32 tensor
trio.withQueryFrame([1,0,0,1]);
// @ts-expect-error map weights are f32, not signed token IDs
trio.transportPairBinding(new Int32Array(8),queryFrame);
if (directions) trio.withQueryDirections(directions).free();
const valueTrio = projectedTrio.withValueAlignment('signed');
projectedTrio.withValueAlignment('amplitude');
projectedTrio.withValueAlignment('competition');
projectedTrio.withValueAlignment('square');
projectedTrio.withValueAlignment('radial_odd');
projectedTrio.withValueAlignment('radial_even');
projectedTrio.withValueAlignment('amplitude').withAmplitudeInteraction(false).withoutAmplitudeInteraction();
projectedTrio.withValueAlignment('amplitude').withAmplitudeProxy(1, -8);
valueTrio.withoutValueAlignment().free();
valueTrio.free();
// @ts-expect-error value features require an explicit known mode
projectedTrio.withValueAlignment('arbitrary');
projectedTrio.free();
// @ts-expect-error directions must be a typed float array
trio.withQueryDirections([1]);
signedTrio.free();
// @ts-expect-error axis must be numeric
trio.withQueryAxis(true);
const taught = trio.expertContrastGradients(new Uint32Array(20), 4, 5, 0.5, 0.5);
const pairCosts: Float64Array | undefined = taught.expertPairRisks;
taught.free();
trio.expertLogRiskGradients(new Uint32Array(20), 4, 5, 0.5, 0.5, 1/256).free();
// @ts-expect-error offset must be a number
trio.expertLogRiskGradients(new Uint32Array(20), 4, 5, 0.5, 0.5, true);
// @ts-expect-error contrastMix must be a number
trio.expertContrastGradients(new Uint32Array(20), 4, 5, 0.5, true);
const selectedRead = trio.forwardTop1(Uint32Array.of(1), 1, 1, true);
const selectedWeights: Float32Array = selectedRead.weights;
selectedRead.free();
trio.prefillTop1(Uint32Array.of(1), 4096).free();
trio.forwardKeyMargin(Uint32Array.of(1), 1, 1, true, 0.5).free();
trio.prefillKeyMargin(Uint32Array.of(1), 4096, 0.5).free();
// @ts-expect-error retain is a numeric fraction
trio.forwardKeyMargin(Uint32Array.of(1), 1, 1, true, false);
// @ts-expect-error retain is required
trio.prefillKeyMargin(Uint32Array.of(1), 4096);
// @ts-expect-error lastOnly is a boolean
trio.forwardTop1(Uint32Array.of(1), 1, 1, 0);
const usesTilt: boolean = tiltedTrio.usesKeyTilt;
const residualTrio = trio.withKeyResidual(new Float32Array(3), false);
const featureKind: string = residualTrio.featureKind;
const keyLoss = residualTrio.pairedLossGradients(new Uint32Array(10), 2, 5, 0.5);
const keyUpdate = keyLoss.stepKeyResidualAtDistance(0.125);
keyUpdate.withoutKeyResidual().free();
const nonlinear = keyUpdate.withQuadraticResidual(new Float32Array(3), false);
const nonlinearLoss = nonlinear.pairedLossGradients(new Uint32Array(10), 2, 5, 0.5);
const nonlinearUpdate = nonlinearLoss.stepQuadraticResidualAtDistance(0.125);
nonlinearLoss.stepAmplitudeInteractionAtDistance(0.125);
nonlinearUpdate.withoutQuadraticResidual().free();
// @ts-expect-error radiusSquared must be a boolean
keyUpdate.withQuadraticResidual(new Float32Array(3), 0);
// @ts-expect-error steps require a numeric distance
nonlinearLoss.stepQuadraticResidualAtDistance(true);
nonlinearUpdate.free();
nonlinearLoss.free();
nonlinear.free();
// @ts-expect-error a boolean is not a distance
keyLoss.stepKeyResidualAtDistance(false);
keyUpdate.free();
keyLoss.free();
// @ts-expect-error magnitudeOnly is a boolean
trio.withKeyResidual(new Float32Array(3), 0);
residualTrio.free();
// @ts-expect-error the selector feature is immutable
tiltedTrio.usesKeyTilt = false;
tiltedTrio.free();
const selector = trio.pairedLossGradients(Uint32Array.of(1,2,1,3), 2, 2, 0.5);
const learnedPairs: Uint32Array = trio.discoverMassPairs(new Uint32Array(24), 8, 3, 2);
const controlledPairs: Uint32Array = trio.discoverControlledMassPairs(new Uint32Array(24), 8, 3, 2);
trio.pairMassLogits(new Float32Array(8), new Float32Array(8), Uint32Array.of(2,3));
const teacherRows: Float32Array = trio.composePairMassLogits(2, new Float32Array(16), new Float32Array(16), learnedPairs, new Float32Array(16), controlledPairs);
const switchFit: Float64Array = trio.fitSoftSwitchGate(2, teacherRows, teacherRows, new Uint32Array(2), new Uint32Array(2), new Float64Array(2));
const selectedRows: Float32Array = trio.switchGateLogits(2, teacherRows, teacherRows, switchFit[0]);
// @ts-expect-error a candidate read uses f32 logits
trio.switchGateLogits(2, teacherRows, new Float64Array(16), 0);
// @ts-expect-error soft targets require f64 probabilities
trio.fitSoftSwitchGate(2, teacherRows, teacherRows, new Uint32Array(2), new Uint32Array(2), new Float32Array(2));
const itemOffsets: Float32Array = trio.fitMatchedBindingPrior(2,teacherRows,teacherRows,new Uint32Array(2),controlledPairs);
const priorRead: Float32Array = trio.bindingPriorLogits(2,teacherRows,controlledPairs,itemOffsets);
// @ts-expect-error offsets are f32, not f64
trio.bindingPriorLogits(2,teacherRows,controlledPairs,new Float64Array(2));
const rescaled: Float32Array = trio.pairScaleLogits(2, teacherRows, controlledPairs, 1, 1);
const pairScaleGrads: Float64Array = trio.pairScaleGradients(2, rescaled, teacherRows, controlledPairs, 1, 1);
const pairFit: Float64Array = trio.fitPairScales(2, rescaled, teacherRows, controlledPairs, false);
const pairRows = trio.forwardPairRows(new Uint32Array(8),2,4);
const branchFit: Float64Array = trio.fitRoutedPairScales(2,pairRows.logits,teacherRows,controlledPairs,pairRows.signals);
const routed: Float32Array = trio.routedPairLogits(2,pairRows.logits,controlledPairs,pairRows.signals,branchFit);
// @ts-expect-error scales are f64, not a row of f32 logits
trio.routedPairLogits(2,pairRows.logits,controlledPairs,pairRows.signals,routed);
pairRows.free();
const pairPrefix = trio.prefillPair(Uint32Array.of(1),4096);
const pairEvidence = trio.forwardPairEvidence(new Uint32Array(8),2,4,controlledPairs);
const slots = Uint32Array.of(0,1,2);
const attentionSize: number = trio.bindingAttentionParameterCount();
const learnedPointer: Float32Array = trio.fitBindingAttention(new Uint32Array(8),2,4,new Uint32Array(2),controlledPairs,1);
const matchedPointer: Float32Array = trio.fitMatchedBindingAttention(new Uint32Array(8),2,4,new Uint32Array(2),controlledPairs,1);
const trustedPointer: Float32Array = trio.calibrateMatchedBindingAttention(new Uint32Array(8),2,4,new Uint32Array(2),controlledPairs,1,matchedPointer);
const pairedRead = trio.calibrateBindingReadout(new Uint32Array(8),2,4,new Uint32Array(2),controlledPairs,1,matchedPointer);
const readPin = pairedRead.checkpoint();
const restoredRead = trio.restoreBindingReadout(readPin.payload,readPin.id);
const massRead = restoredRead.calibrateItemMass(new Uint32Array(8),2,4,new Uint32Array(2),1);
const cueRead = restoredRead.calibrateGuardedItemMass(new Uint32Array(8),2,4,new Uint32Array(2),1,true);
const cueEnabled: boolean = cueRead.usesCueMatch;
const withCurve = restoredRead.calibrateCueMatch(new Uint32Array(8),2,4,Uint32Array.of(0,1),1);
const hasCurve: boolean = withCurve.hasCueCalibration;
const cuePresenceScores: Float32Array = withCurve.cueMatchScores(new Uint32Array(8),2,4,1);
const cueLags: Uint32Array = withCurve.cueMatchLags(new Uint32Array(8),2,4,1);
const laggedFit = restoredRead.calibrateLaggedCueMatch(new Uint32Array(8),2,4,Uint32Array.of(1,0),1);
const supportedLags: Uint32Array = laggedFit.calibratedCueLags;
const swappedReader = restoredRead.withCueSwap(0, 1);
const swapBlocks: Uint32Array = swappedReader.cueSwap;
const routeReader = swappedReader.calibrateCueRoute(new Uint32Array(80),8,10,new Uint32Array(8),8);
const routeWeight: number | undefined = routeReader.cueRouteWeight;
const roleReader = swappedReader.calibrateCueRouteFields(new Uint32Array(80),8,10,new Uint32Array(8),8,Uint32Array.of(0,1));
const eligibleFields: Uint32Array = roleReader.cueRouteFields;
// @ts-expect-error offsets are token positions
swappedReader.calibrateCueRouteFields(new Uint32Array(80),8,10,new Uint32Array(8),8,[0,1]);
// @ts-expect-error the schema belongs to the fitted checkpoint
roleReader.cueRouteFields = new Uint32Array(0);
const rankedRecords = routeReader.calibrateRecordContrast(new Uint32Array(80),8,10,new Uint32Array(8),8,2);
const recordGain: number = rankedRecords.recordContrastGain;
const feedbackReader = rankedRecords.calibrateRecordMass(new Uint32Array(80),8,10,new Uint32Array(8),8);
const recordMassMix: number = feedbackReader.recordMassMix;
const maxReadRows: number = feedbackReader.readBatchSize(960,11,9);
const transformed = feedbackReader.calibrateCueResponse(new Uint32Array(80),8,10,new Uint32Array(8),8,"mobius");
const cueShape: "mobius" | "clipped_linear" | undefined = transformed.cueResponse;
const cueMix: number = transformed.cueResponseMix;
const namedReader = transformed.calibrateRecordAliases(new Uint32Array(80),8,10,new Uint32Array(8),8,"mentioned");
const namedRule: "mentioned" | "pair_first" | undefined = namedReader.recordAliasRule;
const aliasGain: number = namedReader.recordAliasGain;
const boundary = namedReader.calibrateRecordBoundary(new Uint32Array(80),8,10,new Uint32Array(8),8,10,"radial");
const boundaryRule: "uniform" | "radial" | "reverse" | "signed_linear" | "signed_mobius" | "signed_geometric_mobius" | undefined = boundary.recordBoundaryRule;
const rejection: number | undefined = boundary.recordBoundaryReject;
const boundaryGain: number = boundary.recordBoundaryGain;
const signedBoundary = namedReader.calibrateRecordBoundary(new Uint32Array(80),8,10,new Uint32Array(8),8,10,"signed_mobius");
const geometricBoundary = namedReader.calibrateRecordBoundary(new Uint32Array(80),8,10,new Uint32Array(8),8,10,"signed_geometric_mobius");
const boundaryPivot: number | undefined = signedBoundary.recordBoundaryPivot;
const directed = signedBoundary.calibrateRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,Uint32Array.of(2,3));
const directionPairs: Uint32Array = directed.recordDirectionPairs;
const directionGain: number = directed.recordDirectionGain;
const fusedDirection = signedBoundary.calibrateFusedRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,Uint32Array.of(2,3));
const hasFusion: boolean = fusedDirection.usesFusedRecordDirection;
const consensus = signedBoundary.calibrateConsensusRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,Uint32Array.of(2,3,4));
const directionTriples: Uint32Array = consensus.recordDirectionTriples;
const fieldReader = signedBoundary.calibrateRecordQueryField(new Uint32Array(80),8,10,new Uint32Array(8),8,new Uint32Array(2),new Uint32Array(9),0.008,"parallel");
const fieldTable: Uint32Array[] = [fieldReader.recordQueryFieldAnchors, fieldReader.recordQueryFieldContrasts];
const fieldRule: 'ambient' | 'parallel' | undefined = fieldReader.recordQueryFieldRule;
const fieldTurn: number | undefined = fieldReader.recordQueryFieldMaxTurn;
const combinedReader = signedBoundary.withRecordQueryFallback(fieldReader);
const fallbackGain: number | undefined = combinedReader.recordQueryFallbackGain;
// @ts-expect-error a field reader is required, not the label table
signedBoundary.withRecordQueryFallback(new Uint32Array(9));
// @ts-expect-error invalid projection
signedBoundary.calibrateRecordQueryField(new Uint32Array(80),8,10,new Uint32Array(8),8,new Uint32Array(2),new Uint32Array(9),0.008,"raw");
// @ts-expect-error field metadata is read-only
fieldReader.recordQueryFieldAnchors = new Uint32Array(1);
const mixedGuard = signedBoundary.calibrateGuardedRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,new Uint32Array(20),new Uint32Array(9),0.008);
signedBoundary.calibrateNearbyRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,new Uint32Array(20),new Uint32Array(9),0.008);
signedBoundary.calibrateTransportedRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,new Uint32Array(20),new Uint32Array(9),0.008);
// @ts-expect-error a numeric turn bound is mandatory
signedBoundary.calibrateTransportedRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,new Uint32Array(20),new Uint32Array(9));
// @ts-expect-error require a typed contrast table
signedBoundary.calibrateNearbyRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,new Uint32Array(20),[],0.008);
const mixedRefs: Uint32Array[] = [mixedGuard.recordDirectionPairs, mixedGuard.recordDirectionTriples];
// @ts-expect-error no implicit source arrays
signedBoundary.calibrateGuardedRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,[],new Uint32Array(9),0);
// @ts-expect-error require radians
signedBoundary.calibrateGuardedRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,new Uint32Array(20),new Uint32Array(9));
const selectedDirections: Uint32Array = signedBoundary.resolveRecordDirections(new Uint32Array(20),new Uint32Array(9));
const guardedDirections: Uint32Array = signedBoundary.resolveRecordDirectionsWithDrift(new Uint32Array(20),new Uint32Array(9),0.002);
// @ts-expect-error drift is in radians, not text
signedBoundary.resolveRecordDirectionsWithDrift(new Uint32Array(20),new Uint32Array(9),"0.002");
// @ts-expect-error no implicit uncertainty budget
signedBoundary.resolveRecordDirectionsWithDrift(new Uint32Array(20),new Uint32Array(9));
for (const rule of ["strong_tangent", "cosine", "paired_cosine", "chord_cosine", "tangent_cosine", "tangent_agreement"] as const) {
    const chosen: Uint32Array = signedBoundary.resolveRecordDirectionsWithRule(new Uint32Array(20),new Uint32Array(9),rule);
}
// @ts-expect-error unrecognized source rule
signedBoundary.resolveRecordDirectionsWithRule(new Uint32Array(20),new Uint32Array(9),"nearest");
// @ts-expect-error provenance must be a typed array
signedBoundary.resolveRecordDirections([1,2,7,3,8],new Uint32Array(9));
// @ts-expect-error contrasts must be a typed array
signedBoundary.resolveRecordDirections(new Uint32Array(20),[1,4,5]);
// @ts-expect-error references must be a typed array
signedBoundary.calibrateConsensusRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,[1,2,3]);
// @ts-expect-error reference IDs are read-only
consensus.recordDirectionTriples = directionTriples;
// @ts-expect-error immutable calibration
fusedDirection.usesFusedRecordDirection = true;
// @ts-expect-error requires token IDs
signedBoundary.calibrateFusedRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,[1,2]);
// @ts-expect-error immutable calibration
directed.recordDirectionGain = 1;
// @ts-expect-error requires token IDs
signedBoundary.calibrateRecordDirection(new Uint32Array(80),8,10,new Uint32Array(8),8,[1,2]);
// @ts-expect-error immutable calibration
signedBoundary.recordBoundaryPivot = 0.1;
// @ts-expect-error unknown decision rule
namedReader.calibrateRecordBoundary(new Uint32Array(80),8,10,new Uint32Array(8),8,10,"auto");
// @ts-expect-error immutable decision
boundary.recordBoundaryReject = 0;
// @ts-expect-error unknown rule
transformed.calibrateRecordAliases(new Uint32Array(80),8,10,new Uint32Array(8),8,"target");
// @ts-expect-error frozen calibration
namedReader.recordAliasGain = 1;
// @ts-expect-error unknown response
feedbackReader.calibrateCueResponse(new Uint32Array(80),8,10,new Uint32Array(8),8,"linear");
// @ts-expect-error immutable response
transformed.cueResponseMix = 0;
// @ts-expect-error learned mixing weight is read-only
feedbackReader.recordMassMix = 1;
// @ts-expect-error target tokens must be uint32
rankedRecords.calibrateRecordMass(new Uint32Array(80),8,10,new Float32Array(8),8);
const recordOffset: number | undefined = rankedRecords.recordItemOffset;
// @ts-expect-error a record offset is mandatory
routeReader.calibrateRecordContrast(new Uint32Array(80),8,10,new Uint32Array(8),8);
// @ts-expect-error record gain cannot be assigned
rankedRecords.recordContrastGain = 1;
// @ts-expect-error learned weight is read-only
routeReader.cueRouteWeight = 0;
// @ts-expect-error cue labels must be integer arrays
swappedReader.calibrateCueRoute(new Uint32Array(80),8,10,new Float32Array(8),8);
const siteReader = restoredRead.withCueSwapSite(0, 4, 2);
const selectedSites: Uint32Array = siteReader.cueSites;
// @ts-expect-error immutable selector
siteReader.cueSites = selectedSites;
// @ts-expect-error missing site offset
restoredRead.withCueSwapSite(0, 4);
// @ts-expect-error configure the swap before calibration, not by assignment
swappedReader.cueSwap = swapBlocks;
swappedReader.free();
// @ts-expect-error fitted lags are not externally assigned
laggedFit.calibratedCueLags = cueLags;
laggedFit.free();
restoredRead.calibrateLaggedCueContrast(new Uint32Array(8),2,4,1).free();
// @ts-expect-error no position labels are accepted
restoredRead.calibrateLaggedCueContrast(new Uint32Array(8),2,4,1,cueLags);
restoredRead.calibrateSharedCueMatch(new Uint32Array(8),2,4,Uint32Array.of(1,0),1).free();
restoredRead.calibrateSharedCueContrast(new Uint32Array(8),2,4,1).free();
const cueSupport = restoredRead.cueMatchSupport(new Uint32Array(8),2,4,Uint32Array.of(1,0),1);
const eligibleCue: boolean = cueSupport.pooled === "eligible";
const localPositiveCount: number = restoredRead.cueContrastSupport(new Uint32Array(8),2,4,1).lags[0].positives;
// @ts-expect-error the reason is not a caller-defined label
cueSupport.lags[0].status = "unknown";
// @ts-expect-error presence labels are not continuous scores
restoredRead.cueMatchSupport(new Uint32Array(8),2,4,new Float32Array(2),1);
// @ts-expect-error no position labels are accepted
restoredRead.calibrateSharedCueContrast(new Uint32Array(8),2,4,1,cueLags);
const cueReplacements: Uint32Array = restoredRead.mineCueNegatives(new Uint32Array(8),2,4,1);
const minedCueReader = restoredRead.calibrateCueContrast(new Uint32Array(8),2,4,1);
const minedFlag: boolean = minedCueReader.hasCueCalibration;
minedCueReader.free();
// @ts-expect-error a contrast needs canonical token IDs
restoredRead.calibrateCueContrast(new Float32Array(8),2,4,1);
// @ts-expect-error labels are binary integers, not continuous scores
restoredRead.calibrateCueMatch(new Uint32Array(8),2,4,new Float32Array(2),1);
const excessRead = withCurve.calibrateExcessItemMass(new Uint32Array(8),2,4,new Uint32Array(2),1);
const usesExcess: boolean = excessRead.usesCueExcess;
const liftWeights: Float32Array = excessRead.cueLiftWeights(new Uint32Array(8),2,4,1);
const traced: [Float32Array, Float32Array, Float32Array, Uint32Array] = excessRead.forwardWithCue(new Uint32Array(8),2,4,1);
// @ts-expect-error token ids must be unsigned integers
excessRead.forwardWithCue(new Float32Array(8),2,4,1);
// @ts-expect-error fitted policies are immutable
excessRead.usesCueExcess = false;
// @ts-expect-error inputs must be canonical token IDs
excessRead.cueLiftWeights(new Float32Array(8),2,4,1);
excessRead.free();
// @ts-expect-error a numeric flag is not an explicit boolean
restoredRead.calibrateGuardedItemMass(new Uint32Array(8),2,4,new Uint32Array(2),1,1);
cueRead.free();
const massGain: number = massRead.itemMassGain;
const adaptiveRead = withCurve.calibrateAdaptiveItemMass(new Uint32Array(8),2,4,new Uint32Array(2),1);
const massMix: number = adaptiveRead.itemMassMix;
// @ts-expect-error fitted mix is immutable
adaptiveRead.itemMassMix = 0.5;
adaptiveRead.free();
withCurve.free();
// @ts-expect-error fitted gains are immutable
massRead.itemMassGain = 1;
// @ts-expect-error not a list of token ids
restoredRead.calibrateItemMass(new Uint32Array(8),2,4,new Float32Array(2),1);
massRead.free();
const savedOffsets: Float32Array = restoredRead.offsets;
const savedItems: Uint32Array = restoredRead.pairs;
const savedParams: Float32Array = restoredRead.parameters;
restoredRead.forward(new Uint32Array(4),1,4,1).free();
restoredRead.cached(pairPrefix,1).free();
// @ts-expect-error no second set of offsets at inference
restoredRead.cached(pairPrefix,1,savedOffsets);
restoredRead.free(); readPin.free(); pairedRead.free();
// @ts-expect-error a head must be binary32
trio.calibrateMatchedBindingAttention(new Uint32Array(8),2,4,new Uint32Array(2),controlledPairs,1,new Float64Array(9));
const fullPointer = trio.forwardBindingAttention(new Uint32Array(8),2,4,controlledPairs,1,learnedPointer);
const pointerWeights: Float32Array = fullPointer.weights;
fullPointer.free();
const boundRows = trio.forwardPairBinding(new Uint32Array(8),2,4,controlledPairs,slots);
const mapWeights: Float32Array = trio.fitPairBinding(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures);
const correspondence = trio.fitPairAlignment(2,controlledPairs,boundRows.bindingFeatures,boundRows.bindingFeatures);
const observedRanks: Uint32Array = correspondence.ranks;
const fitErrors: Float64Array = correspondence.maxRelativeErrors;
const completeFrame: Float32Array | undefined = correspondence.frame;
const learnedTransport: Float32Array = correspondence.transportPairBinding(mapWeights);
const orientation = trio.calibratePairBinding(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport);
const signedGain: number = orientation.gain;
const activeBindings: number = orientation.informativeRows;
const adjustedWeights: Float32Array = orientation.weights;
const commitments: Float64Array = trio.bindingPairCommitments(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures);
const bindingGains: Float64Array = trio.fitPairBindingProfile(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport);
const profiledScores: Float32Array = trio.profiledBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,bindingGains);
const guardedScores: Float32Array = trio.guardedBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,bindingGains,signedGain);
const concordances: Float64Array = trio.bindingPairConcordances(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport);
const factors: Float64Array = trio.bindingCurveFactors(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,0.1);
const itemTransport = trio.fitBindingInputTransport(2,controlledPairs,new Uint32Array(4),boundRows.bindingFeatures);
const itemRank: number = itemTransport.rank;
const itemPairs: Uint32Array = itemTransport.pairs;
const learnedAlignment: Float64Array = itemTransport.alignments(2,new Uint32Array(4),boundRows.bindingFeatures);
const orientedFeatures: Float32Array = itemTransport.orientFeatures(2,new Uint32Array(4),boundRows.bindingFeatures,.75);
// @ts-expect-error orientation is explicit and requires a threshold
itemTransport.orientFeatures(2,new Uint32Array(4),boundRows.bindingFeatures);
itemTransport.free();
const alignments: Float64Array = trio.bindingInputAlignments(2,controlledPairs,new Uint32Array(4),boundRows.bindingFeatures);
// @ts-expect-error slot token IDs must be unsigned integers
trio.bindingInputAlignments(2,controlledPairs,new Float32Array(4),boundRows.bindingFeatures);
const itemSpreads: Float64Array = trio.bindingItemSpreads(2,controlledPairs,boundRows.bindingFeatures);
// @ts-expect-error input features must be single precision
trio.bindingItemSpreads(2,controlledPairs,new Float64Array(2));
const affinities: Float64Array = trio.bindingSourceAffinities(2,boundRows.logits,controlledPairs);
const reassigned: Float32Array = trio.bindingSourceAffinityLogits(2,boundRows.logits,controlledPairs,affinities);
// @ts-expect-error target affinities are f64
trio.bindingSourceAffinityLogits(2,boundRows.logits,controlledPairs,reassigned);
trio.bindingCurveFactors(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,0.1,affinities);
const routedGains = trio.fitPairBindingCurve(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport,undefined,affinities);
const mixEnds: Float64Array = trio.fitPairBindingRouter(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,undefined,affinities);
const supportedWeights: Float64Array = trio.supportedBindingMixWeights(2,affinities,mixEnds,mixEnds,affinities,Float64Array.of(.25,.75));
// @ts-expect-error anchors must be double precision
trio.supportedBindingMixWeights(2,affinities,mixEnds,mixEnds,affinities,new Float32Array(2));
const softEnds: Float64Array = trio.fitSoftPairBindingRouter(2,boundRows.logits,new Uint32Array(2),new Uint32Array(2),affinities,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,undefined,affinities);
const fractions: Float64Array = trio.fitSoftPairBindingRetention(2,boundRows.logits,new Uint32Array(2),new Uint32Array(2),affinities,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,mixEnds,softEnds,affinities,undefined,affinities);
const retainedWeights: Float64Array = trio.retainedBindingMixWeights(2,affinities,mixEnds,softEnds,affinities,fractions);
const liftFit: Float64Array = trio.fitSoftPairBindingLift(2,boundRows.logits,new Uint32Array(2),new Uint32Array(2),affinities,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,retainedWeights,undefined,affinities);
const pathFit: Float64Array = trio.fitSoftPairBindingPath(2,boundRows.logits,new Uint32Array(2),new Uint32Array(2),affinities,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,retainedWeights,undefined,affinities);
const pathMix: Float64Array = trio.bindingPathMixWeights(2,affinities,retainedWeights,pathFit[0]);
// @ts-expect-error path endpoints use double precision
trio.bindingPathMixWeights(2,affinities,new Float32Array(2),.5);
const radialSpan = Float64Array.of(.25,.75);
const radialFit: Float64Array = trio.fitSoftPairBindingRadialPath(2,boundRows.logits,new Uint32Array(2),new Uint32Array(2),affinities,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,retainedWeights,affinities,radialSpan,undefined,affinities);
const radialMix: Float64Array = trio.radialBindingPathMixWeights(2,affinities,retainedWeights,affinities,radialSpan,radialFit.slice(0,2));
// @ts-expect-error center and edge must be a double-precision pair
trio.radialBindingPathMixWeights(2,affinities,retainedWeights,affinities,radialSpan,.5);
const signedFit: Float64Array = trio.fitSoftPairBindingSignedPath(2,boundRows.logits,new Uint32Array(2),new Uint32Array(2),affinities,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,retainedWeights,affinities,radialSpan,undefined,affinities);
const signedMix: Float64Array = trio.signedBindingPathMixWeights(2,affinities,retainedWeights,affinities,radialSpan,signedFit.slice(0,2));
const focusAxis: Float64Array = trio.bindingFocusCoordinates(2,affinities,radialSpan,32);
// @ts-expect-error position axis must be Float64Array
trio.bindingFocusCoordinates(2,new Float32Array(2),radialSpan,32);
// @ts-expect-error slope must be a number
trio.bindingFocusCoordinates(2,affinities,radialSpan,true);
// @ts-expect-error low and high must be a double-precision pair
trio.signedBindingPathMixWeights(2,affinities,retainedWeights,affinities,radialSpan,new Float32Array(2));
const widthKnots = Float64Array.of(.25,.375,.625,.75);
const fittedWidth: Float64Array = trio.fitSoftPairBindingWidth(2,boundRows.logits,new Uint32Array(2),new Uint32Array(2),affinities,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,mixEnds,softEnds,affinities,widthKnots,fractions,undefined,affinities);
// @ts-expect-error width calibration needs four double precision knots
trio.fitSoftPairBindingWidth(2,boundRows.logits,new Uint32Array(2),new Uint32Array(2),affinities,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,mixEnds,softEnds,affinities,new Float32Array(4),fractions);
const anchoredWeights: Float64Array = trio.anchoredBindingMixWeights(2,affinities,mixEnds,softEnds,affinities,Float64Array.of(.25,.375,.625,.75),fractions);
const transitionWeights: Float64Array = trio.anchoredBindingMixWeights(2,affinities,mixEnds,softEnds,affinities,Float64Array.of(.25,.375,.625,.75),fractions,.5);
// @ts-expect-error center width is one numeric fraction, not a row array
trio.anchoredBindingMixWeights(2,affinities,mixEnds,softEnds,affinities,Float64Array.of(.25,.375,.625,.75),fractions,affinities);
// @ts-expect-error knots must be a Float64Array
trio.anchoredBindingMixWeights(2,affinities,mixEnds,softEnds,affinities,new Float32Array(4),fractions);
// @ts-expect-error retention levels must be doubles
trio.fitSoftPairBindingRetention(2,boundRows.logits,new Uint32Array(2),new Uint32Array(2),affinities,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,mixEnds,softEnds,new Uint32Array(2));
// @ts-expect-error learned retention is a pair of fractions, not a scalar
trio.retainedBindingMixWeights(2,affinities,mixEnds,softEnds,affinities,.5);
// @ts-expect-error probabilities are doubles, not token IDs
trio.fitSoftPairBindingRouter(2,boundRows.logits,new Uint32Array(2),new Uint32Array(2),new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities);
const mixLifted: Float32Array = trio.liftedBindingMixLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,retainedWeights,liftFit[0],undefined,affinities);
// @ts-expect-error exposure must be one Float64Array entry per row
trio.liftedBindingMixLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,new Float32Array(2),0);
const mixRouted: Float32Array = trio.routedBindingMixLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,mixEnds,undefined,affinities);
// @ts-expect-error a scalar is not a two-endpoint router
trio.routedBindingMixLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities,0);
const mixtureWeight: number = trio.fitPairBindingMix(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,undefined,affinities);
const mixtureScores: Float32Array = trio.mixedBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,mixtureWeight,undefined,affinities);
// @ts-expect-error a weight is scalar
trio.mixedBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,routedGains,affinities);
trio.curvedBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,affinities);
// @ts-expect-error coordinates are f64
trio.curvedBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,routedGains,new Float32Array(2));
const chosenGroups: Uint32Array = QueryGeometryBlend.selectBindingCurveGroups(2,factors,0,2,1);
// @ts-expect-error design inputs retain double precision
QueryGeometryBlend.selectBindingCurveGroups(2,new Float32Array(4),0,2,1);
const directionalGains: Float64Array = trio.fitPairBindingConcordance(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport);
const concordantScores: Float32Array = trio.concordantBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,directionalGains,signedGain);
trio.concordantBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,directionalGains);
const opposedGains: Float64Array = trio.fitPairBindingOpposition(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport);
const opposedScores: Float32Array = trio.oppositionBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,opposedGains);
// @ts-expect-error endpoint gains must be double precision
trio.oppositionBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,new Float32Array(2));
const curveGains: Float64Array = trio.fitPairBindingCurve(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport);
trio.fitPairBindingCurve(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport,0.4);
trio.fitPairBindingOpposition(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport,0.4);
// @ts-expect-error a reference is a signed scalar, not a flag
trio.fitPairBindingCurve(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,learnedTransport,true);
const curveScores: Float32Array = trio.curvedBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,curveGains);
// @ts-expect-error curve gains are doubles, not model weights
trio.curvedBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,learnedTransport);
// @ts-expect-error fitted gains retain double precision
trio.profiledBindingLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,learnedTransport,new Float32Array(2));
// @ts-expect-error map weights must be f32
trio.calibratePairBinding(2,boundRows.logits,new Uint32Array(2),controlledPairs,boundRows.bindingFeatures,new Float64Array(2));
orientation.free();
// @ts-expect-error a frame cannot be learned from integer coordinates
trio.fitPairAlignment(2,controlledPairs,new Int32Array(2),boundRows.bindingFeatures);
correspondence.free();
const boundScores: Float32Array = trio.bindingPairLogits(2,boundRows.logits,controlledPairs,boundRows.bindingFeatures,mapWeights);
const cachedPointer = pairPrefix.bindingAttention(controlledPairs,1,learnedPointer);
const pointerLogits: Float32Array = cachedPointer.logits;
cachedPointer.free();
// @ts-expect-error pointer parameters must be f32
pairPrefix.bindingAttention(controlledPairs,1,new Float64Array(attentionSize));
const cacheSlots: Float32Array = pairPrefix.pairBindingFeatures(controlledPairs,slots);
const vContrast: Float32Array = pairPrefix.pairValueContrasts(controlledPairs);
const vGain: number = trio.fitPairResidual(2,pairEvidence.logits,teacherRows,controlledPairs,pairEvidence.signals,pairEvidence.contrasts);
const vAdjusted: Float32Array = trio.pairResidualLogits(2,pairEvidence.logits,controlledPairs,pairEvidence.signals,pairEvidence.contrasts,vGain);
// @ts-expect-error a scalar gain is not a switch
trio.pairResidualLogits(2,pairEvidence.logits,controlledPairs,pairEvidence.signals,pairEvidence.contrasts,true);
const tempering: number = trio.fitPairTempering(2,pairEvidence.logits,new Uint32Array(2),controlledPairs,pairEvidence.contrasts);
const tempered: Float32Array = trio.temperedPairLogits(2,pairEvidence.logits,controlledPairs,pairEvidence.contrasts,tempering);
// @ts-expect-error a strength is not an on/off switch
trio.temperedPairLogits(2,pairEvidence.logits,controlledPairs,pairEvidence.contrasts,true);
const anchors = new Float32Array(2);
const coupling: Float64Array = trio.fitPairCoupling(2,pairEvidence.logits,new Uint32Array(2),controlledPairs,pairEvidence.signals,anchors,pairEvidence.contrasts,true);
const coupled: Float32Array = trio.coupledPairLogits(2,pairEvidence.logits,controlledPairs,pairEvidence.signals,anchors,pairEvidence.contrasts,coupling,true);
// @ts-expect-error a coupling is not a float32 logit buffer
trio.coupledPairLogits(2,pairEvidence.logits,controlledPairs,pairEvidence.signals,anchors,pairEvidence.contrasts,anchors,true);
pairEvidence.free();
const signal: number | undefined = pairPrefix.pairSignal;
pairPrefix.free();
// @ts-expect-error tied must be a boolean, never a numeric switch
trio.fitPairScales(2, rescaled, teacherRows, controlledPairs, 1);
trio.distillLossGradients(new Uint32Array(8), 2, 4, teacherRows).gradients;
trio.pairedMassLossGradients(Uint32Array.of(1,2,1,3), 2, 2, 0.5, new Float32Array(16), Uint32Array.of(2,3));
const newTrio = selector.stepAtDistance(0.125, false);
const moments: Float64Array = selector.featureMeanSquares;
const selectorGram: Float64Array = selector.featureGram;
selector.stepGramAtDistance(0.125, 1/256).free();
// @ts-expect-error damping must be a number
selector.stepGramAtDistance(0.125, true);
selector.stepRmsAtDistance(0.125, 1/256).free();
// @ts-expect-error damping must be numeric
selector.stepRmsAtDistance(0.125, true);
selector.stepSlopeRmsAtDistance(0.125, 1/256).free();
// @ts-expect-error damping must be numeric
selector.stepSlopeRmsAtDistance(0.125, true);
const trioPin = newTrio.checkpoint();
const trioRestored = lm.restoreQueryBlend(trioPin.payload, trioPin.id);
const blendWeights: Float32Array = trioRestored.prefill(Uint32Array.of(1), 1024).lastWeights;
const calibration = trio.calibratePairs(new Uint32Array(16), 8, 2, 0.5);
const pairRisk: Float64Array = calibration.risks;
const radialFeatures: Float32Array = calibration.features;
const expertsByHead: Uint32Array = calibration.choices;
const singleExpert: number = calibration.bestExpert;
const fitParameters: Float32Array = calibration.selector(false).parameters;
const support = calibration.blockStability(2);
const blockCount: number = support.blocks;
const agreed: Uint32Array = support.agreements;
const keptChoices: Uint32Array = support.choices;
const guardedParameters: Float32Array = support.selector(true).parameters;
// @ts-expect-error a boolean is not a block size
calibration.blockStability(true);
// @ts-expect-error a swap flag must be boolean
support.selector(0);
support.free();
// @ts-expect-error swap flag is not an expert index
calibration.selector(1);
// @ts-expect-error a blend does not update the frozen QKV projection
selector.sgdJoint(0.1, 0.2);
// @ts-expect-error The mixture must be a number, not a boolean.
auto.pairedLossGradients(Uint32Array.of(1,2,1,3), 2, 2, false);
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
