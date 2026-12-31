# SpiralTorch WASM examples

These demos run SpiralTorch geometry/training primitives directly in the browser via
`spiraltorch-wasm`.

## Wave Atlas: change one answer, retain another

[Wave heads](wave-heads/index.html) is a Japanese-language, CPU-only example.
It constructs the same synthetic two-head decoder as the
[Python example](../../st-py/examples/native_wave_head_edit.py). The weights
and symbol table are generated in memory. There is no tokenizer, server-side
model, or network model download.

From the repository root, with wasm-pack and the wasm32 target installed:

```sh
wasm-pack build bindings/st-wasm --target web --dev -- --locked --no-default-features --features nn
node bindings/st-wasm/tests/wave_heads.mjs bindings/st-wasm/pkg
python3 -m http.server 8080 --bind 127.0.0.1 --directory bindings/st-wasm
```

Open [the bench](http://127.0.0.1:8080/examples/wave-heads/). The optional
Node 24 check exercises the web build, not a second implementation of the
optimizer. Each change starts from scratch. Switch between updating head 0,
head 1 and both, enable any subset of the three score columns, and compare
fixed learning rate with a matched proposal length. Dashed lines indicate
rollback. The reversed prompts never participate in the update or the
decision. A higher margin need not flip the winning ID.

Only the control prompt is protected. This decoder was deliberately built
to exhibit interference; this is a mechanism test, not a language benchmark.
See the [shared Rust/Python/WASM contract](../../../docs/python/native-wave-attention.md).

## Wave Memory: which queries teach the model?

After the same web build, open [the two-block instrument](wave-memory/index.html)
at [localhost](http://127.0.0.1:8080/examples/wave-memory/). Set the question,
the query rows to learn from, a protected input and the learning rate. Each
choice starts from the same zero coefficients. Switching the displayed
column does not change the proposal. The chart spans −2 to +2; the center
is zero, and only the horizontal position of a dot encodes its gradient.

The guard measures both prompts with the shared weights. A rejected
candidate is never used to measure the deployed state. The two Atlas
panels test different interventions: recomputing the full prompt versus
keeping the deployed prefix fixed. Neither is a quality benchmark. Rates
are fixed across query selections, **not** the update length.

```sh
node bindings/st-wasm/tests/wave_memory.mjs bindings/st-wasm/pkg
# Optional: with the matching native Python extension installed
node bindings/st-wasm/tests/wave_memory.mjs bindings/st-wasm/pkg | python3 bindings/st-wasm/tests/wave_memory.py
```

The second check compares the exact starting tensor bytes, 48 conditions,
both readouts and all eight column masks with the
[Python fixture](../../st-py/examples/native_wave_history.py). Use the
normal Python interpreter without `-O`, which would disable assertions.

## Quickstart (recommended)

From the repo root:

```bash
# One command: builds the wasm package, installs deps (first time), starts Vite.
bash scripts/wasm_demo.sh mellin-log-grid
```

Other demos:

```bash
bash scripts/wasm_demo.sh canvas-hypertrain
bash scripts/wasm_demo.sh cobol-console
```

## Static build + simple server

```bash
bash scripts/wasm_demo.sh mellin-log-grid build
python scripts/serve_wasm_demo.py bindings/st-wasm/examples/mellin-log-grid/dist --port 4174
```

## Notes

- If you see a browser error about `application/wasm`, use `scripts/serve_wasm_demo.py` (sets
  the correct MIME type + WASM-friendly headers).
- The wasm package is built by `scripts/build_wasm_web.sh` and synced into each example’s
  `pkg/` directory.
- `scripts/wasm_demo.sh` installs example dependencies with `npm ci` when the example has a
  `package-lock.json`, and falls back to `npm install` otherwise.
