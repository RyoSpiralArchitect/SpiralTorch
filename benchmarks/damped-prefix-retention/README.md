# Does learning the retention scalar change transfer?

This local CPU pilot compares *the same damped transport*, not geometry
against ordinary fine-tuning. Freeze only the retention logit in one arm.
Both arms train the gate and bias on the final GPT-2 small MLP. Base
weights do not change. The scalar has a factual gradient in both arms,
but only the learned arm gets an AdamW slot for it.

[First real-model result and score-only verification](RESULTS.md)

## Registered protocol

- Use the pinned GPT-2 small checkpoint and tokenizer in `pilot.py`.
  No network fetch, pretrained weight export, LoRA, GPU, or sampling.
- Each block describes two objects of different colors. Swap the colors
  and ask about each object, giving four completions per block. There are
  six training blocks (24 prompts) and four evaluation blocks (16 prompts).
  Evaluation uses different object descriptions and sentence templates.
  This is controlled, authored text, not a natural-language benchmark.
- A single target color token is supervised with full-vocabulary cross
  entropy; the prompt is masked. Both arms see every training example
  once in each of three paired orders, from identical weights. Use
  quarter-turn rotation, initial retention 0.75, residual strength 0.5,
  gate 0.125, zero bias, AdamW at 1/256 with no weight decay or clipping.
- Test the bare model and the common initial geometry once, then the
  six final models. Total: 144 updates and 128 held-out next-token
  predictions; no mid-run evaluation or retuning. Stop on the first
  error, a ten-minute process limit, or loss of the 4 GiB disk reserve.
  Retain partial journals; they are not complete results.
- Primary contrast: mean gold full-vocabulary NLL in nats, learned minus
  fixed, paired on the same prompts within each order. Call a directional
  pilot signal only if all three signed differences exceed 0.001 nats in
  the same direction. Also report earlier/later cue NLL, gold-minus-foil
  margin, and strict two-choice wins. The orders reuse the same four
  evaluation blocks; they are not independent replications.

## Reproduction

Prepare a new plan using the pinned local `tokenizer.json` with the
standalone `tokenizers` package. This step has no model calls. Its exact
byte digest is `cc58c0204459fdaa9b717ae2e1cba84c4e9a18af43789bc3696a07e2c9ba8b33`.
For execution, install a CPU SpiralTorch wheel built with
`portable-host-gelu,portable-host-attention-exp` in an isolated environment.
No Torch, NumPy, Transformers or tokenizer library is needed by the runner.

```sh
python -I -B pilot.py prepare "$GPT2" "$PLAN"
WHEEL_PY=/path/to/wheel-env/bin/python
EXT=$("$WHEEL_PY" -I -c 'import hashlib, pathlib, spiraltorch.spiraltorch as n; print(hashlib.sha256(pathlib.Path(n.__file__).read_bytes()).hexdigest())')
PIN=cc58c0204459fdaa9b717ae2e1cba84c4e9a18af43789bc3696a07e2c9ba8b33
# Run under a supervisor enforcing the wall-clock and free-space limits.
"$WHEEL_PY" -I -B pilot.py run "$PLAN" "$PIN" "$NEW_OUT" "$GPT2" "$EXT"
python -I -B pilot.py audit "$PLAN" "$PIN" "$NEW_OUT"
```

The runner creates a fresh directory, checks input and extension hashes,
validates the two initial artifacts differ only in the trainability bit,
and writes a journal before and after each call. The audit uses only the
plan, journal, and saved adapters; it does not run the model again.
