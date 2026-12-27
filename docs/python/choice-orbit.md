# Choice orbits: is the answer following the option or the slot?

Use a matching source build of SpiralTorch **including the native extension**,
even to preview the prompts. The default example is local, with no network,
provider SDK, API key, Torch or NumPy:

```bash
python bindings/st-py/examples/api_llm_choice_orbit.py
```

[The offline scorer](../../bindings/st-py/examples/api_llm_choice_orbit.py)
rewards the neighbor just before "crab". Every rotation agrees, but reversing
the ring changes the winner. The pooled decision is "tern"; the stricter
`orientation_choice` abstains. Neither agreement nor abstention proves quality.

## Local scores and controls

```python
import spiraltorch as st

# Always choosing the leftmost option: different people under rotation.
rows = [[1, 0, 0]] * 3
rotated = st.zspace_choice_orbit(rows)
fixed = st.zspace_choice_orbit(rows, orders=[[0, 1, 2]] * 3)
assert rotated["selected"] is None
assert fixed["selected"] == 0 and not fixed["balanced"]
assert rotated["orientation"] is None  # No reverse cycle to compare.

views = st.choice_orbit_views("Choose a color.", ["red", "blue", "green"], mirrored=True)
assert views[1].displayed == ("blue", "green", "red")
assert views[1].order == (1, 2, 0)
orders = [v.order for v in views]
red = [[int(i == 0) for i in order] for order in orders]
agreed = st.zspace_choice_orbit(red, orders=orders)
assert agreed["orientation"]["stable_selected"] == 0  # Red, not an abstention.

# The reverse cycle weakly prefers blue. Pooling still picks red.
reverse = [[(4, 6, 0)[i] for i in order] for order in orders[3:]]
split = st.zspace_choice_orbit(red[:3] + reverse, orders=orders)
assert split["selected"] == 0
assert split["orientation"]["stable_selected"] is None  # Measured, but abstained.
```

For the strict decision, the hosted wrapper's `orientation_choice` gives the
choice text. With local scores, check `result["orientation"] is not None`
first, then use its `stable_selected` **index** only if it `is not None`.
It requires the forward, reverse and pooled winners to agree. Do not fall
back to `selected` on abstention or treat index zero as false.

Each `order[slot]` is the canonical index in the original list, **not** its inverse.
Use `view.displayed` for a local model. Pass one score row in **display order** per
view, with `orders=[v.order for v in views]`. Without explicit orders the rows
must be one left rotation per option. Use `input_kind="logits"` for real logits
instead of nonnegative weights. Never softmax weights a second time.

- Default plan: 2–64 options. Explicit plans: 2–64 views; repeated views count
  repeatedly. `balanced` checks slot counts, not statistical independence.
- `mirrored=True` adds a second cycle (3–32 options). This covers all six
  permutations of three choices, not all permutations in general. Only a
  complete non-repeated double cycle produces the orientation contrast.
- For each aligned probability vector take its elementwise square root. If
  their mean is m, the readout squares m and divides by its squared norm.
  `dispersion` is the mean squared distance to **unprojected** m.
  `orientation.within + orientation.between` recovers the same dispersion.
- The result includes an arithmetic control. For one-hot weights, normalized
  squared vote counts have the same ordering as vote counts, but a 2:1 split
  becomes 0.8:0.2. This is not confidence calibration. Tied top choices abstain.
- Only logit input yields the derivative of dispersion in display slots.
  This does not differentiate through a hosted model.

## Hosted calls and replay

`ApiLLMZSpaceRuntime.call_choice_orbit` prepares 2–26 lettered choices,
checks the budget before sending anything and stops at the first error.
The example requires **both** `--live` and `--model MODEL` to send six paid
OpenAI Responses requests. It uses the SDK's environment configuration.
Use a model supporting the request fields and output budget. Built-in
Responses, Chat Completions and Messages adapters do not strip parameters or
retry here. A supplied client must expose `max_retries=0`. A custom callback must honor
the prompt and enforce its own transport limits: `max_calls` counts invocations.

The expected response is one completed JSON object with exactly the displayed
letter keys and integer weights 0–100, at least one positive. These are
**reported weights**, not provider probabilities. With a custom callback
return an SDK-style response, e.g. `{"output_text": text, "status": "completed"}`.
For structured Responses output, a single completed assistant message must
contain one output-text block. Split answers and refusals are not scored.
Do not put the answer key in the prompt or adapter.

Use `ApiLLMChoiceOrbit.from_traces(question, choices, result.traces)` or
`ApiLLMChoiceOrbit.from_events(question, choices, events)` for a contiguous
slice from `load_api_llm_trace_events`. Supply the same `mirrored` setting and
any original context adapter and `context_prompt=True` when used. Orbit traces
store the **effective user prompt** and distinguish the runtime label, the
requested model, and the observed model (a provider may resolve an alias).
For a custom callback only an explicit `model` argument is a request;
SpiralTorch cannot inspect the callback's internal defaults. Older receipts
could record the runtime label as the request. Replay checks the run,
prompt and text digests, endpoint family and model consistency. It reconstructs
the decision, not a posterior, wire request or proof of authenticity. A
partial mirror run cannot be replayed as a complete forward-only run. Bare
traces without orbit receipts cannot be replayed as a verified orbit.
See [private trace handling](hosted-api-traces.md).
For labeled **local** logits see [learning from complete choice groups](choice-orbit-learning.md).

`result.partial()` carries coherence, margin and dispersion but not the winner
index. Use `context_partials=[result.partial()]` on a subsequent runtime call for
local fusion; setting `context_prompt=True` also sends that context to the
provider. The default does not change model internals or provider weights.

## Rust and WebAssembly

Rust's `st_core::inference::choice_orbit::ChoiceOrbit` owns the permutations,
transport, readout and derivative. In WASM use `choiceOrbitOrders(n)` or
`dihedralChoiceOrbitOrders(n)`, then `zspaceChoiceOrbitObject({rows, orders})`
or `zspaceChoiceOrbitJson(jsonString)`. Set `input: "logits"` for local logits.
The object and JSON entry points use the same Rust input validation and
bounded ingress. [Executable checks](../../bindings/st-wasm/tests/choice_orbit.mjs)
work against Node or web builds.
