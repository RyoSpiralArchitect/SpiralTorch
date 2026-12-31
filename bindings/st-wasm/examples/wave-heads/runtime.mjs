// SPDX-License-Identifier: AGPL-3.0-or-later
export let st;

export async function init() {
  st = await import("../../pkg/spiraltorch_wasm.js");
  await st.default();
}
