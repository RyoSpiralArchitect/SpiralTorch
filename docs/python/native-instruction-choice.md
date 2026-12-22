# Learn which source should answer

A command can ask for a span copied from a record or for a learned fallback.
The native fitter learns one scalar along an instruction embedding direction;
the decoder, span reader, original gate and fallback remain frozen. Rust owns
the loss and the deployed route; Python and WASM do not reimplement either.

Given a model, its source head, command gate, response expert and prepared
prefix, fit on two complete alternatives for the **same** record:

```python
fit = expert.instruction_pair_fit(
    model, head, gate, boundary_id=boundary, max_query_tokens=query_budget,
    first_command=8, second_command=9, max_ticks=1024,
)
fit.add_choice_pair(prefix, record_tail, [3, 6], [3, 7, 6],
                    first_choice=0, second_choice=1)
report, route = fit.propose_step("response")
```

These are example token IDs, not tokenizer conventions. Supply a record tail
without either command and two distinct answers ending at the configured
terminator. Each answer is teacher-forced on its own history, including that
terminator. With total token losses `C` (correct) and `R` (rival), the
per-command objective is `softplus(C - R)`, not mean token loss. The learned
route generates over the vocabulary; its choices are not limited to the two
training answers. A better ranking need not yield a correct completion.

Rust exposes `add_choice_pair`; WASM exposes `addChoicePairJson` on the same
fitter. The [self-contained Rust tests](../../crates/st-nn/src/causal_lm/keyed_readout_instruction_choice_tests.rs)
check four independent teacher histories, cache budgets and restored route
identity without downloaded weights.

## Pinned CPU deployment

The [Linux runtime builder](../../tools/native_lm_release_profile.py) records
the native extension and the whole Python client in a v2 receipt. Keep the
two hashes in a trusted place outside the runtime. An older extension-only
receipt does not cover the Python code; build a new runtime instead.

Run the [deployment example](../../examples/deploy_bound_role_gpt2.py) from a
trusted checkout using `python -ISB`, with `CUDA_VISIBLE_DEVICES` empty and
`OMP_NUM_THREADS`, `RAYON_NUM_THREADS` and `OPENBLAS_NUM_THREADS` set to 1.
Pass the builder's `py` directory as the client, the pinned extension hash as
`extension_sha256` and the client hash as `--client-sha256`. Keep that directory
immutable and free of symlinks and bytecode caches. This checks local bytes
before import; it does not authenticate the builder or provide a signature.
