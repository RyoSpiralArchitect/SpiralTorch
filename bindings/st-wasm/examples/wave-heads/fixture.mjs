// Same manufactured decoder as bindings/st-py/examples/native_wave_head_edit.py.
// All tensor entries are specified here. No trained data, network or tokenizer.
export function fixture() {
  const shape = {model_type: "gpt2", vocab_size: 8, n_positions: 8, n_embd: 8,
    n_head: 2, n_layer: 1, tie_word_embeddings: false};
  const header = {}, data = [];
  function add(name, dims, values) {
    const n = dims.reduce((a, b) => a * b, 1);
    if (values && values.length !== n) throw new RangeError(name);
    header[name] = {dtype: "F32", shape: dims, data_offsets: [4 * data.length, 4 * (data.length + n)]};
    data.push(...(values ?? Array(n).fill(0)));
  }
  const token = new Float32Array(64);
  for (const i of [1, 2, 3, 4]) {
    const d = i % 2 ? 1 : -1;
    if (i <= 2) token.set([d, -d], i * 8);
    token.set([d, -d], i * 8 + 4);
  }
  token.set([1, -1], 46);
  add("wte.weight", [8, 8], token);
  add("wpe.weight", [8, 8]);
  for (const prefix of ["h.0.ln_1", "h.0.ln_2", "ln_f"]) {
    add(prefix + ".weight", [8], Array(8).fill(1));
    add(prefix + ".bias", [8]);
  }
  const qkv = new Float32Array(8 * 24);
  for (const i of [0, 1, 4, 5]) qkv[i * 24 + 16 + i] = 1;
  add("h.0.attn.c_attn.weight", [8, 24], qkv);
  add("h.0.attn.c_attn.bias", [24]);
  add("h.0.attn.c_proj.weight", [8, 8], Array.from({length: 64}, (_, i) => Number(i % 9 === 0)));
  add("h.0.attn.c_proj.bias", [8]);
  for (const [name, a, b] of [["c_fc", 8, 32], ["c_proj", 32, 8]]) {
    add("h.0.mlp." + name + ".weight", [a, b]);
    add("h.0.mlp." + name + ".bias", [b]);
  }
  const axis = [1, -1, 0, 0, 1, -1, -.02, .02];
  add("lm_head.weight", [8, 8], [...Array(48).fill(0), ...axis, ...axis.map(v => -v)]);

  // The generated header has only fixed ASCII keys and integer offsets.
  // Match the Python example's spacing and eight-byte alignment too.
  let json = JSON.stringify(header).replaceAll(":", ": ").replaceAll(",", ", ");
  json += " ".repeat((8 - json.length % 8) % 8);
  const bytes = new Uint8Array(8 + json.length + 4 * data.length);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, json.length, true);
  bytes.set(new TextEncoder().encode(json), 8);
  data.forEach((v, i) => view.setFloat32(8 + json.length + i * 4, v, true));

  const config = {curvature: -1, temperature: .55, window: 2, frame: [5, 5, 10],
    active: [true, true, true],
    symbols: Array.from("abcd?", (text, i) => ({
      id: i + 1, text, index: (i === 1 || i === 3) ? [4, 4, 4] : [0, 0, 0],
    }))};
  return {shape, bytes, config};
}
