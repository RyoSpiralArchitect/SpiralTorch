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
const encoded: string[] = [zspaceChoiceOrbitJson("{}"), choiceOrbitPenaltyJson("{}")];
// @ts-expect-error Supervision cannot be supplied to the readout.
zspaceChoiceOrbitObject({ rows, target: 0 });
// @ts-expect-error A tie is not a class index.
const forced: number = read.selected;
// @ts-expect-error Missing training target.
choiceOrbitPenaltyObject({ logits: rows, consistency: 1, alignment: 0 });
