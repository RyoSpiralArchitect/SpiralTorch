// SPDX-License-Identifier: AGPL-3.0-or-later
// Compile-only checks (including deliberate type errors). Runtime tests: choice_orbit.mjs.
import {
    choiceEventBoundsObject, choiceLimitedEventBoundsObject, choiceEventQuestionObject,
    type ChoiceTransportRequest, type ChoiceLimitedEventRequest,
    AutogradTensor, AutogradSgd, ChoiceTrace, ChoiceLedger, Hypergrad,
    choiceDecisionJson, choicePathsJson, choiceEventQuestionJson, choiceLimitedEventBoundsJson,
    choiceEventBoundsJson, choiceProbePlanObject, choiceTargetPlanJson, choiceTransportPenaltyObject,
    choiceWeavePlanJson, clipPoincareRows, poincareDistances, encodeZSpaceBatchObject,
    choiceOrbitOrders, dihedralChoiceOrbitOrders,
    choiceOrbitPenaltyJson, choiceOrbitPenaltyObject,
    zspaceChoiceOrbitJson, zspaceChoiceOrbitObject,
} from "spiraltorch-wasm";

const rows = [[1, 0], [0, 1]];
const x = new AutogradTensor(2, 2, new Float32Array(4), true);
const sparseLaw: AutogradTensor = x.rowEntmax15();
const remote: ChoiceTransportRequest = {
    logits: rows, transitions: [[1,0]], move_weight: 1, keep_weight: 0,
};
choiceTransportPenaltyObject(remote);
const localLoss: AutogradTensor = x.choiceTransportLoss({
    transitions: [[1,0]], move_weight: 1, keep_weight: 0,
});
// @ts-expect-error Tensor loss reads its own logits, even for a named request.
x.choiceTransportLoss(remote);
const inventory = {left: [1, 1], right: [1, 1], event: [[true, false], [false, true]]};
const question = {threshold: 1, questions: [{row: 0, column: 0, at_least: 1}]};
const limited: ChoiceLimitedEventRequest = {
    ...inventory, limits: [{row: 0, column: 0, upper: 1}, {row: 1, column: 1, lower: 0}],
};
choiceLimitedEventBoundsObject(limited);
choiceEventQuestionObject({...limited, ...question});
choiceEventQuestionObject({...inventory, ...question});
// @ts-expect-error Only the limited entry point accepts cell limits.
choiceEventBoundsObject(limited);
const patch = x.choicePatch(x, {candidates: rows, geometry: 'root', write_mask: [true,false]});
const ledger = new ChoiceLedger(patch, {write_mask: [true,false]});
const mask: boolean[] = ledger.writeMask();
const trace = new ChoiceTrace({starts: [0, 1], width: 2, paths: 2});
trace.advance({shared: [1, 0], maps: null});
trace.advance({maps: [[0, 1], [1, 0]], holders: [0, 1]});
// @ts-expect-error A shared move and per-path maps are mutually exclusive.
trace.advance({shared: [1, 0], maps: [[0, 1], [1, 0]]});
// @ts-expect-error Holders alone cannot specify a move.
trace.advance({holders: [0, 1]});
const selected: number[] = choiceProbePlanObject({likelihoods: rows, budget: 1}).selected;
const g: number[][] = choiceTransportPenaltyObject({
    logits: rows, transitions: [[1,0]], move_weight: 1, keep_weight: 0,
}).logit_gradient;
const rates: ConstructorParameters<typeof AutogradSgd> = [0.5];
const learned = (opt: AutogradSgd): AutogradTensor[] => opt.stepAndParameters();
const features: number[][] = encodeZSpaceBatchObject({texts: ['one'], width: 8}).rows;
const coords = clipPoincareRows(Float32Array.of(1,2),2,-1);
const d: Float64Array = poincareDistances(coords, coords, 2, -1);
const output: Float32Array = new Hypergrad(-1, .1, 1, 2).applyProjected(coords);
// Check the call sites too: a zero-argument function is assignable to a unary callback.
const json = (input: string): string[] => [
    choiceDecisionJson(input), choicePathsJson(input), choiceEventQuestionJson(input),
    choiceLimitedEventBoundsJson(input), choiceEventBoundsJson(input), choiceTargetPlanJson(input),
    choiceWeavePlanJson(input), zspaceChoiceOrbitJson(input), choiceOrbitPenaltyJson(input),
];
// @ts-expect-error A write mask has no numeric or truthy shorthand.
x.choicePatch(x,{candidates:rows,geometry:'root',write_mask:[1]});
// @ts-expect-error Geometry selectors use only strings.
x.choicePatch(x,{candidates:rows,geometry:{root:null}});
// @ts-expect-error Events cannot replace a ledger's write policy.
ledger.advance(x, {candidates:rows,geometry:'root',write_mask:[true,true]});
const read = zspaceChoiceOrbitObject({ rows, orders: choiceOrbitOrders(2) });
const decision: number | null = read.selected;
const stable: number | null | undefined = read.orientation?.stable_selected;
// @ts-expect-error This nested Rust payload has no WASM client tag.
read.coherence.execution_client;
// @ts-expect-error A tie does not supply a dominant channel.
read.coherence.partial.coherence_dominant.toFixed();
zspaceChoiceOrbitObject({ rows, orders: null });
// @ts-expect-error Omit orders or pass null, not an explicit undefined.
zspaceChoiceOrbitObject({ rows, orders: undefined });
const supervised = { rows, target: 0 };
// @ts-expect-error Even a variable must not carry a training target.
zspaceChoiceOrbitObject(supervised);
const alternate = { rows, logits: rows };
// @ts-expect-error Raw score rows and the training logits key are distinct.
zspaceChoiceOrbitObject(alternate);
const orders: number[][] = dihedralChoiceOrbitOrders(3);
const loss = choiceOrbitPenaltyObject({ logits: rows, target: 0, alignment: 1, consistency: 0 });
const gradient: number = loss.logit_gradient[0][1];
const mixed = { rows, logits: rows, target: 0, alignment: 1, consistency: 0 };
// @ts-expect-error A penalty request cannot also contain readout rows.
choiceOrbitPenaltyObject(mixed);
// @ts-expect-error Explicit undefined is not JSON.
choiceOrbitPenaltyObject({ logits: rows, orders: undefined, target: 0, alignment: 1, consistency: 0 });
// @ts-expect-error Supervision cannot be supplied to the readout.
zspaceChoiceOrbitObject({ rows, target: 0 });
// @ts-expect-error A tie is not a class index.
const forced: number = read.selected;
// @ts-expect-error Missing training target.
choiceOrbitPenaltyObject({ logits: rows, consistency: 1, alignment: 0 });
