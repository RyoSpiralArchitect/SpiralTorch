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

**Source compatibility:** the direction type now has a third case. Existing
calls using `common` or `weakest` keep their behavior, but exhaustive Rust
matches need a `CausalLmPairedRoleDirection::RawMaximin` arm. TypeScript
switches and records must handle the same new case, for example:

```ts
import type { PairedRoleDirection } from "spiraltorch-wasm";

const labels: Record<PairedRoleDirection, string> = {
  common: "equal angle",
  weakest: "weaker current margin",
  raw_maximin: "best worst predicted gain",
};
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

Rust callers with an exhaustive `match` on `CausalLmPairedRoleDirection`
need a third arm. Keep the new direction distinct from `Common`, for example:

```rust
use st_nn::causal_lm::CausalLmPairedRoleDirection;

fn label(direction: CausalLmPairedRoleDirection) -> &'static str {
    match direction {
        CausalLmPairedRoleDirection::Common => "common",
        CausalLmPairedRoleDirection::Weakest => "weakest",
        CausalLmPairedRoleDirection::RawMaximin => "raw_maximin",
    }
}
```

Rust exposes `NativeCausalLmKeyedReadout::propose_paired_role_step`. WASM
exposes `proposePairedRoleStepJson` on the matching prepared readout. Both
clients use the Rust implementation. The [Python test](../../bindings/st-py/tests/test_native_paired_role_step.py)
and [WASM comparison](../../bindings/st-wasm/tests/run_paired_role_step.mjs)
exercise the same fixture at the history, residual and normalized sites.

## Protect more than one prefix pair

One pair can propose a change that a second pair vetoes. With the readouts
above, deliberately reverse the preferred tokens on the same prefixes:

```python
from spiraltorch import propose_paired_role_bank_step, propose_paired_role_common_step

pairs = [(left, right, 7, 4), (left, right, 4, 7)]
opts = dict(site="normalized", max_distance=1 / 1024)
guarded = propose_paired_role_bank_step(pairs, 0, shared, role, 16.0, **opts)
joint = propose_paired_role_common_step(pairs, shared, role, 16.0, **opts)
assert guarded["next_role"] == joint["next_role"] == role
```

The first call lets pair 0 pick a direction, then checks the rounded trial on
all pairs if the primary accepted. The second searches using all active margin
gradients. A failed search is not proof that no improving update exists. In
this example any strict gain for one ordering is a loss for its reverse.
Neither call mutates the model, readouts or input arrays.

The WASM bank shares the same Rust operations. With matching token-routed
readouts and `Float32Array` cues, use:

```js
const bank = new wasm.NativeCausalLmPairedRoleBank();
try {
    bank.add(left, right, 7, 4);
    bank.add(left, right, 4, 7);
    const args = [shared, role, 16, "normalized", 1 / 1024];
    const guarded = JSON.parse(bank.proposeStepJson(0, ...args, "common"));
    const joint = JSON.parse(bank.proposeCommonStepJson(...args));
    console.log(guarded.status, joint.status);
} finally {
    bank.free();
}
```

The bank retains the prepared prefixes, not the JS wrappers. Free the two
readout handles separately when done. A failed append leaves the bank intact.
Rust checks the 64-pair limit, model, selector, arithmetic and token contrasts.
Use `CausalLmRoleBankPair::validate_bank` to preflight a borrowed bank in Rust.

### When the cue moves between templates

By default all pairs read the same position and use the same anchor IDs.
If the second template puts its instruction in a different slot, prepare
that pair with its own selector and opt in to `pair_local`:

```python
second = [
    model.prepare_token_routed_readout(
        "transformer.h.1.mlp", ids, **dict(route, position=1)
    )
    for ids in ([5, 2, 7, 4, 1], [2, 5, 7, 4, 1])
]
mixed = [(left, right, 7, 4), (*second, 7, 4)]
trial = propose_paired_role_common_step(
    mixed, shared, role, 16.0, **opts, route_policy="pair_local"
)
if trial["status"] == "accepted":
    print(second[0].role_cue_logits_at(
        shared, trial["next_role"], 16.0, site="normalized"
    )[7])
```

Here the first two markers have opposite signs. Reading the wrong position
reverses both lanes in the second pair. The policy does not find the right
position for you. It permits a different selector **between** pairs while
still requiring a match **within** each pair and one runtime across the bank.
All pairs act on the same role vector. The same keyword works on
`propose_paired_role_bank_step`; omitting it keeps `bank_wide`.

In WASM use `wasm.NativeCausalLmPairedRoleBank.withRoutePolicy("pair_local")`
instead of the default constructor. Its `routePolicy` is read-only. In Rust
pass `CausalLmBoundRoleRoutePolicy::PairLocal` as the last argument to
`propose_paired_role_bank_step_with_route_policy` or
`propose_paired_role_common_step_with_route_policy`.

### Compare the clients

Use the same revision and enable `portable-host-attention-exp` and
`portable-host-gelu` on both clients. The WASM web build also needs `nn`.
The fixture uses the byte-array importer, not the optional Blob importer.
Use Node with `JSON.rawJSON` and fresh result paths. First check the bank
signatures in the generated web package, not just the hand-written types:

```sh
tsc --noEmit --strict --target es2022 --lib es2022,dom,esnext.disposable \
    --module esnext --moduleResolution bundler \
    bindings/st-wasm/tests/native_paired_role_surface_types.ts
python bindings/st-py/tests/test_native_paired_role_step.py --emit-bridge python.json --banks
node bindings/st-wasm/tests/run_paired_role_step.mjs bindings/st-wasm/pkg/spiraltorch_wasm.js python.json wasm.json --banks
```

Both commands use the v2 bank comparison. Omit `--banks` on both for
the single-pair v1 comparison. Both modes take their readout settings
from the [same case](../../bindings/st-wasm/tests/native_paired_role_step_case.json):
`original_packed` storage, `f32` accumulation and a budget of 256 cache
values per prepared prefix. This is a limit, not an allocation count.
Use fresh Python output: a receipt without `case.readout` describes an
older comparison and is rejected before the WASM module loads. Bank
mode also requires all 16 reports, including the three repeated-pair
reports. In v2, `case.role` is the origin of the single-pair `sites`;
the 16 `banks` reports use `guard_case.origin_role` (including its initial
negative zero). Use the latter to recompute bank step distances. Both
profiles must match `guard_case.arithmetic`, not just each other.
Regenerate older v2 receipts that lack these fields or reports.

On this fixture the three policies can land on the same normalized
update. Both comparison modes check the residual site to catch a direction
accidentally mapped to another. The Python test also checks this ordering
with ordinary host math; matching exact results across clients still calls
for portable builds. Bank mode additionally checks two copies of the same
pair. At matched trial distances, `raw_maximin` improves the smaller gain at the
expense of the larger one relative to `common`. The `weakest` trial hurts
one margin and must be refused. These are controls for this fixture,
not general rankings of the policies.

The bank fixture also changes the context and contrasts tokens 8 and 6
instead of 7 and 4. On these synthetic prefixes, the two normalized
directions have a negative dot product but are not opposites. The test
requires a veto of the primary-only proposal and strictly positive realized
gains on both pairs after joint search. Repeating the primary three times
makes the initial average hurt the guard: the search must move beyond it.

Both clients also test `[primary, guard, primary, primary]` with primary
index 2. They compare complete reports using shared readouts against
separately prepared copies. Vetoes and joint steps must retain all four
positions; a zero-distance refusal must report only index 2.

The position control first switches to `pair_local` **without** moving
either selector. Both reports must stay unchanged. Moving only the second
selector then reverses both of its signed axes. For each lane, compare the
ideal axis from `normalized_role_contrast` with the stored f32 gradient
from `role_cue_margin_gradient_at`. The ideal linear change is not a
substitute for rescoring the rounded logits.

Run `node --test bindings/st-wasm/tests/paired_role_guard.test.mjs` to check
the geometry from the tied weight rows alone. The test also uses integer
rounding boundaries to check the last in-radius f32 vector along the
stored gradient. On this particular fixture the ideal axis and the f32
gradient reach different rounding cells. This standalone check does not
exercise either binding or measure generalization to unseen instructions.

## Rotate a learned source plane

A different intervention uses two coordinates: a common gain and a cue-routed
gain. With the same miniature `model` and `route` from above, fit those gains to
one observed answer, then change their direction without retraining the decoder:

```python
from spiraltorch import NativeCausalLmBoundRoleArtifact

view = model.prepare_bound_role_readout(
    "transformer.h.1.mlp", [2, 1, 7, 0, 4], **route,
    bind_positions=[2, 4], axes=[0, 1, 2], max_cache_values=256,
)
plane = NativeCausalLmBoundRoleArtifact.from_readouts(
    [view], shared, [0.0] * 9, 0.0, site="normalized",
).with_source_plane()
teacher = view.prepare_continuation('{"targets":[{"token_id":5}]}')
report, fitted = teacher.propose_source_plane_step(plane, [7, 4, 5, 1], max_distance=1/64)
if fitted is not None:  # A refused trial has no new artifact.
    turned = fitted.with_source_plane_turn(0.25)
    cursor = turned.greedy_generator(view, 2)
    payload, pin = cursor.checkpoint_with_id()
    resumed = turned.restore_generator(view, payload, expected_id=pin)
    a, row_a = cursor.step_with_logits()
    b, row_b = resumed.step_with_logits()
    assert a["token_id"] == b["token_id"] and row_a.to_f32le_bytes() == row_b.to_f32le_bytes()
```

Rust exposes `with_source_plane_turn`; WASM exposes `withSourcePlaneTurn`.
A quarter turn sends `(common, routed)` to `(-routed, common)`. This rotates the
stored gains, not the logits themselves. Other angles can round to `f32`: the
distance to the rotated target must not exceed `2 * f32::EPSILON` times the
original vector length. A nonzero turn of a nonzero vector must change it.
Out-of-range gains are rejected rather than clipped.
Even an exact turn is not guaranteed to improve the answer.
