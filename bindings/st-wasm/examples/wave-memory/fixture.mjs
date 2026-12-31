// SPDX-License-Identifier: AGPL-3.0-or-later
// Exact tensor order and f32 values of bindings/st-py/examples/native_wave_history.py.
export function fixture() {
  const shape = {model_type: "gpt2", vocab_size: 8, n_positions: 8, n_embd: 8,
    n_head: 1, n_layer: 2, tie_word_embeddings: false};
  const header = {}, data = [];
  function add(name, dims, values) {
    const n = dims.reduce((a, b) => a * b, 1);
    if (values && values.length !== n) throw new RangeError(name);
    header[name] = {dtype: "F32", shape: dims, data_offsets: [4 * data.length, 4 * (data.length + n)]};
    data.push(...(values ?? Array(n).fill(0)));
  }
  function norm(name) {
    add(name + ".weight", [8], Array(8).fill(1));
    add(name + ".bias", [8]);
  }
  const input = new Float32Array(64);
  input.set([1, -1], 8);
  input.set([-1, 1], 16);
  for (const q of [3, 4]) input.set([1, -1], q * 8 + 6);
  add("wte.weight", [8, 8], input);
  add("wpe.weight", [8, 8]);
  for (const layer of [0, 1]) {
    const block = "h." + layer;
    norm(block + ".ln_1");
    norm(block + ".ln_2");
    // Score projections vanish. Each layer moves one signed value pair two slots.
    const qkv = new Float32Array(8 * 24);
    for (const i of [2 * layer, 2 * layer + 1]) qkv[i * 24 + 16 + i + 2] = 1;
    add(block + ".attn.c_attn.weight", [8, 24], qkv);
    add(block + ".attn.c_attn.bias", [24]);
    add(block + ".attn.c_proj.weight", [8, 8], Array.from({length: 64}, (_, i) => Number(i % 9 === 0)));
    add(block + ".attn.c_proj.bias", [8]);
    for (const [name, a, b] of [["c_fc", 8, 32], ["c_proj", 32, 8]]) {
      add(block + ".mlp." + name + ".weight", [a, b]);
      add(block + ".mlp." + name + ".bias", [b]);
    }
  }
  norm("ln_f");
  const axis = [0, 0, 0, 0, 1, -1, -.60, .60];
  add("lm_head.weight", [8, 8], [...Array(48).fill(0), ...axis, ...axis.map(v => -v)]);

  let json = JSON.stringify(header).replaceAll(":", ": ").replaceAll(",", ", ");
  json += " ".repeat((8 - json.length % 8) % 8);
  const bytes = new Uint8Array(8 + json.length + 4 * data.length);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, json.length, true);
  bytes.set(new TextEncoder().encode(json), 8);
  data.forEach((v, i) => view.setFloat32(8 + json.length + i * 4, v, true));

  const config = {curvature: -1, temperature: .55, window: 2, frame: [5, 1, 1],
    active: [true, true, true],
    symbols: ["left: ", "right: ", "ask? ", "also? "].map((text, i) => ({
      id: i + 1, text, index: [[0, 4, 2, 0][i], 0, 0],
    }))};
  return {shape, bytes, config};
}
