// SPDX-License-Identifier: AGPL-3.0-or-later
import {
    choiceOrbitOrders, dihedralChoiceOrbitOrders,
    choiceOrbitPenaltyJson, choiceOrbitPenaltyObject,
    zspaceChoiceOrbitJson, zspaceChoiceOrbitObject,
} from "spiraltorch-wasm";

const rows = [[1, 0], [0, 1]];
const read = zspaceChoiceOrbitObject({ rows, orders: choiceOrbitOrders(2) });
const decision: number | null = read.selected;
const stable: number | null | undefined = read.orientation?.stable_selected;
const orders: number[][] = dihedralChoiceOrbitOrders(3);
const loss = choiceOrbitPenaltyObject({ logits: rows, target: 0, alignment: 1, consistency: 0 });
const gradient: number = loss.logit_gradient[0][1];
const encoded: string[] = [zspaceChoiceOrbitJson("{}"), choiceOrbitPenaltyJson("{}")];
// @ts-expect-error Supervision cannot be supplied to the readout.
zspaceChoiceOrbitObject({ rows, target: 0 });
// @ts-expect-error A tie is not a class index.
const forced: number = read.selected;
// @ts-expect-error Missing training target.
choiceOrbitPenaltyObject({ logits: rows, consistency: 1, alignment: 0 });
