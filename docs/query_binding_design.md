# Selecting calibration groups before labeling them

The [fixed-reference binding curve](query_binding_exposure.md) has two
free controls. You can ask which **groups** of inputs would constrain
them, without supplying candidate answers. This is a local information
criterion, not a prediction of mistakes or improvement in held-out loss.

## Python

Use the original binding map B (not the weights already multiplied by
the scalar). Keep the same decoder, answer pairs, slot convention and
reference r for the observed and candidate rows. Supply flat pre-binding
logits after any source adjustments. Both calls below return ordinary
lists; the selector operates on the concatenated factors, not on logits.

```python
known = blend.binding_curve_factors(n, train_z, pairs, train_f, B, r)
pool = blend.binding_curve_factors(m, candidate_z, pairs, candidate_f, B, r)

# Each pair of consecutive candidate rows is one switch experiment.
groups = blend.select_binding_curve_groups(known + pool, n, 2, budget)
candidate_rows = [2*i + side for i in groups for side in (0, 1)]
```

Here m must be even. Gather **both** rows of each selected group, request
labels, and append the selected logits, features and targets to the
training data in the same order. Call `fit_pair_binding_curve` with
`reference_gain=r` on that combined set. Do not pass evaluation rows
to selection or fitting. If selecting separately within strata, carry
the factors of earlier choices into the next known prefix.

## Rust and WASM

```rust
use st_nn::causal_lm::QueryGeometryBlend;

let mut factors = blend.binding_curve_factors(n, train_z, pairs, train_f, weights, r)?;
factors.extend(blend.binding_curve_factors(m, pool_z, pairs, pool_f, weights, r)?);
let groups = QueryGeometryBlend::select_binding_curve_groups(&factors, n, 2, budget)?;
```

```js
const known = blend.bindingCurveFactors(n, trainZ, pairs, trainF, weights, r);
const pool = blend.bindingCurveFactors(m, poolZ, pairs, poolF, weights, r);
const factors = new Float64Array(known.length + pool.length);
factors.set(known);
factors.set(pool, known.length);
const groups = QueryGeometryBlend.selectBindingCurveGroups(n + m, factors, n, 2, budget);
```

WASM also takes the total **row count** to check the Float64Array
before copying. It returns a Uint32Array. In all clients, indices are
zero-based relative to the candidate **groups**, not the known rows.
Order is greedy selection order. The earlier group wins exact ties.
A zero budget is valid. Zero-information groups are skipped, so the
result can be shorter than the budget. The selector allows at most
131072 total rows and 2^24 candidate rows times budget. Supply complete
groups of a fixed positive size. A budget exceeding their count is an
error. Factor generation can be batched using the usual binding limits.

## Why two numbers per row?

Let a be opposition, d_i the unscaled binding score times the signed
value for pair i, and m_i the pre-binding mass of that pair. At
weak = strong = r, define

```text
p_i = m_i exp(r d_i) / sum_j m_j exp(r d_j)
u   = sqrt(Var_p(d)) [a (1-a), a^2]
```

For a target in the answer pairs, the only nonlinear term of token
cross-entropy in the two controls is the log normalizer over the pair
union. The target contributes an affine term. Hence the local Hessian
is the outer product u u^T, independent of which paired answer was
labeled. The flat factors are [u0, u1] per row. Agreement, a zero
reference, or no variation in d gives zero information. Treat repeated
copies used to integrate synthetic label noise as one original input,
not independent observations.

For a [separate control coordinate](query_binding_coordinates.md) t,
use u = sqrt(Var_p(d)) a [1-t, t] instead. The selector is unchanged.

Initialize M = I + sum u u^T over known rows. Greedily add the group
maximizing the determinant of M after all its rows are incorporated.
The Rust implementation accumulates the determinant increments from
rank-one updates. It keeps both switches together and needs only a
two-by-two matrix, not a covariance over model weights. An increase
in this determinant can coexist with worse calibration: the criterion
does not estimate the label noise or the deployment distribution.

## Synthetic procedure

Use the [exposure training artifact](query_binding_exposure.md#reproducing-the-synthetic-comparison)
and the same pinned upstream inputs. The prior candidate reads have
already been collected. This is retrospective subsampling, not evidence
of savings in actual annotation cost.

```bash
tool=bindings/st-py/tests/query_pair_design.py
inputs=(cross.json "$cross_sha256" binding.json "$binding_sha256" exposure.json "$exposure_sha256" temper.json "$temper_sha256")
python "$tool" "${inputs[@]}" --select > selected.json
sha256sum selected.json
python "$tool" "${inputs[@]}" --fit selected.json "$selected_sha256" > design.json
sha256sum design.json
python "$tool" "${inputs[@]}" --score design.json "$design_sha256" > design_reads.json
```

The selection step is label-free given the frozen map and reference;
the input artifacts themselves are not blinded. All policies keep
complete two-row switches and use equal quotas by pressure and cue.
The original and all-candidate fits are context controls, not matched
budget comparisons.

## Synthetic results

The information criterion **did not beat both budget controls**. On a
frozen one-layer, width-24 decoder, select 64 of 512 groups (192 with
nonzero information) per training order. The design and maximum-opposition
selections shared 64, 56 and 64 groups respectively. All methods got
both switches right on all 8,192 new pairs in each of the three orders.
These are repeated measurements on the same inputs, not independent trials.

Mean expected token NLL in nats, using the same label law for fitting
and evaluation (lower is better):

| Item flips | Design | Fixed shuffle | Max opposition |
| --- | ---: | ---: | ---: |
| 1/8 at every level | 0.79847031 | 0.79846584 | 0.79847028 |
| 2/8 at levels 3-4 only | 0.80446812 | 0.80462847 | 0.80446815 |
| 2/8 at levels 1-2 only | 0.77939982 | 0.77917853 | 0.77939969 |

Under uniform flips, only one of six order-by-control comparisons
met the required improvement of at least 1e-6 nats without a lost pair.
All six high-pressure checks met the separate no-regression tolerance
of 1e-6. The low-pressure comparison was exploratory. The design
increased the determinant more than the fixed shuffle in every order,
but that did not guarantee lower loss. Keep the selector opt-in; this
test does not establish an advantage on natural language.
