# Hosted model traces

These examples use a matching source build. No API key, network or provider SDK
is needed. Measure cost separately from an answer's quality or route score.

## Reported versus estimated usage

```python
import spiraltorch as st

reply = {"output_text": "ok", "status": "completed", "usage": {"input_tokens": 0}}
observed = st.api_llm_usage_from_response(reply, derive_total=False)
assert observed == {"prompt_tokens": 0.0}
runtime = st.ApiLLMZSpaceRuntime([0.1, 0.2], create_session=False)
trace = runtime.record_response(reply, prompt="ready?")
assert "total_tokens" not in trace.usage
```

- `derive_total=False` keeps reported zeroes and omits missing, negative,
  boolean and fractional counts. The default helper still sums available
  components for compatibility. That estimate is not a measured cost.
- In a runtime trace an explicit total takes precedence. Otherwise a total
  needs **both** input and output and no nonzero separate cache counters.
  Cache accounting is provider-specific; do not assume those counters add.
  When available, serialized usage counters on both the response and its
  usage record take precedence over SDK convenience properties. A positive
  cache property can prevent inference, not override a reported zero.
  Contradictory serialized totals are omitted. Transport errors marked
  `client_error` retain their reported counters but cannot supply a price.
- If any observation lacks a complete total, the run total is `None`.
  Per-counter summaries still show how many observations were available.
  Compare complete runs on the same accounting basis, not partial sums.
- New JSONL events use `spiraltorch.api_llm_trace.v2`. Loading retains v1
  payloads. Summaries exclude ambiguous v1 totals equal to a partial sum,
  including a lone zero: older writers also emitted those for missing usage.

## Comparisons

Matrix labels are for display. Two files in the same directory, or two
identically labeled runs, still contribute their own report to the comparison.
In `api_llm_topos_sweep_report`, `max_samples_per_route` limits previews and
their pairwise comparisons, not route statistics or selection. Even at zero,
all recorded responses count, including missing usage and incomplete answers.
For Responses output, only message text contributes to text-derived metrics;
reasoning and tool items are not appended to the answer.

**Compatibility:** Topos winner `total_tokens` and `latency_ms_mean` can now
be `None` (JSON/TypeScript `null`) instead of a placeholder zero. Check for
missing values before formatting or ranking; a measured zero is still valid.
For saved sweep comparisons, `latency_ms_count` and `total_tokens_count`
must cover every request for that counter to qualify. A token total also
requires an explicit zero `client_error_count`; the most frequent stop reason
alone cannot rule out transport failures. Composites of an uncertified cost
are excluded, including saved ranks and profile recommendations. A missing
best trace score is `None`, not zero. Recompute from the original JSONL
when available rather than filling missing counts.

Do not train from cached selection rows that include these old composites.
The rewards API raises `ValueError` on such compact reports. Pass the original
sweep to `api_llm_topos_sweep_report` first; its previews alone cannot recover
the missing observations. Reusing an already trained policy does not need
these cached scores: route selection returns the policy's own reward and
omits the uncertified `selection_row`.

Trace files can contain prompts, generated text and identifying metadata.
Keep them private unless independently reviewed for disclosure.
