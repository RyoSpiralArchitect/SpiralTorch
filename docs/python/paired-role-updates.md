# A role update with two protected margins

In a source build, a prepared language-model readout can propose a change to
an external role vector. The first prefix prefers token A over B; the second
prefers B over A. Rust evaluates the proposed **stored f32 vector** at the same
injection site as inference. It accepts only if neither realized logit margin
falls and at least one increases. It does not update the decoder, LoRA weights
or shared cue, and it does not restrict inference to two tokens.

Run this from the repository root with the matching Python extension installed.
The helper loads the tracked miniature GPT-2 fixture:

```python
from runpy import run_path

model = run_path("examples/learn_keyed_next_token_cue.py")["public_model"]()
model = model.with_forward_readout_storage("original_packed")
route = dict(position=0, positive_id=2, negative_id=5)
left, right = [
    model.prepare_token_routed_readout("transformer.h.1.mlp", prefix, **route)
    for prefix in ([2, 9, 7, 1, 4], [5, 9, 7, 1, 4])
]
shared, role = [0.25, -0.375, 0.125], [-0.125, 0.625, 0.375]
step = left.propose_paired_role_step(
    right, shared, role, 7, 4, 16.0,
    site="normalized", max_distance=1 / 1024, direction="common",
)
print(step["status"], step["margin_gains"], step["trial_distance"])
logits = left.role_cue_logits_at(shared, step["next_role"], 16.0, site="normalized")
```

`common` bisects normalized ascent directions; `weakest` follows the smaller
current margin. Use `raw_maximin` to maximize the **smaller predicted change**
in raw logit-margin units per unit of role travel. For example, for gradients
`(16, 0)` and `(0, 1)`, its ray is proportional to `(1, 16)` instead of the
equal-angle `(1, 1)`. A zero gradient, exact opposition or an unresolved
numerical certificate produces no trial. All policies still check the two
actual margins after rounding. `next_role` is the original role on refusal;
a nonzero `trial_distance` describes the **trial**, not a committed
change. The guards apply to these two prefixes only, not to unseen text.

Rust exposes `NativeCausalLmKeyedReadout::propose_paired_role_step`. WASM
exposes `proposePairedRoleStepJson` on the matching prepared readout. Both
clients use the Rust implementation. The [Python test](../../bindings/st-py/tests/test_native_paired_role_step.py)
and [WASM comparison](../../bindings/st-wasm/tests/run_paired_role_step.mjs)
exercise the same fixture at the history, residual and normalized sites.
