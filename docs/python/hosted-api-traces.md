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

Trace files can contain prompts, generated text and identifying metadata.
Keep them private unless independently reviewed for disclosure.
