# Can my Python run this example?

Start with the exact interpreter that will run your code. Version strings
alone cannot distinguish a release wheel from a local build with the same
metadata. These checks are offline and require no weights or API key.

```python
import spiraltorch as st

print(st.find_examples("linear_regression"))  # no need to know "linear-fit"
print(st.find_examples("inventory"))
report = st.check_example("keyed-prefix-transport")
print(report["status"], report["missing"], report["warnings"])
if report["alternative"]:
    print(report["alternative"]["limit"])
```

With a matching build, list the recipes and inspect one:

```sh
python -m spiraltorch.example_check
python -m spiraltorch.example_check --find regression
python -m spiraltorch.example_check --find "history VJP"
python -m spiraltorch.example_check --find "履歴 VJP"
python -m spiraltorch.example_check --find inventory --language ja
python -m spiraltorch.example_check --suggest "お届け先の訂正"
python -m spiraltorch.example_check choice-sensitivity --show
python -m spiraltorch.example_check choice-question --show
python -m spiraltorch.example_check --all
python -m spiraltorch.example_check trainers --show
python -m spiraltorch.example_check linear-fit --show
python -m spiraltorch.example_check choice-trace
python -m spiraltorch.example_check training-basics --show
python -m spiraltorch.example_check sgd --show
python -m spiraltorch.example_check choice-target --show
```

No argument lists names. `--find` searches names and both English and
Japanese descriptions. It matches all terms in any order (NFKC and
case folding, hyphens and underscores in the query become spaces).
Use short terms, not full sentences; there is no tokenizer or remote search.
Use `st.find_examples()` for the whole catalogue. A match does **not**
check your installation.

ASCII queries after normalization get English descriptions by default;
others get Japanese. Override only the display language with
`st.find_examples("inventory", language="ja")` or `--language ja` alongside
`--find`. Names, results and example code are shared. The language option
does not translate code or runtime errors. On legacy consoles the CLI
escapes non-ASCII characters in JSON; a JSON reader restores the text.

**日本語で探す。** 「在庫」だけなら範囲、制約、追加質問の三つ。「在庫 閾値」なら
判定に必要な一問を探す例です。名前のキーは `name` ではなく `example`。
[在庫・訂正・配点の短い実例](task-examples-ja.md)も参照してください。

```python
import spiraltorch as st

for hit in st.find_examples("在庫 閾値"):
    name = hit["example"]
    print(name, hit["description"], st.check_example(name)["status"])
    if hit["has_source"]:
        print(st.example_source(name))  # display only
```

In `choice-question`, the selected question index can be zero. A branch
of `None` contradicts the records; a feasible branch with a decision of
`None` needs more information. In `choice-orbit`, zero is an option index;
check for `None` before using it. In `choice-sensitivity`, an earlier
route can still be in the history while its current sensitivity is zero.
Search matches substrings, not whole words: `hold` also matches
`threshold`. Search `abstain` or `費用 保留` for `choice-decide`; its
priced example ties the cost of guessing and holding, not the vote count.

**No hits?** Use `st.suggest_example_terms(query)` or `--suggest WORDS` to
get up to three shorter terms. The terms must occur in the query and in
the curated catalogue vocabulary. English terms match whole tokens;
Japanese terms also match inside a phrase. Terms with fewer matching
examples come first. If the original search succeeds or no such terms
are known, this returns an empty list. This does not assign a meaning to
the whole query or silently broaden the search.

```python
import spiraltorch as st

query = "お届け先の訂正"
print(st.find_examples(query))  # []
for term in st.suggest_example_terms(query):
    print(term, [hit["example"] for hit in st.find_examples(term)])
```

An interactive `--find` miss also shows a hint on terminal stderr.
Stdout still contains just the JSON list. Use `--suggest` for JSON hints,
not `--language`, which is only for `--find` descriptions.

`--all` prints one JSON array; a missing or
unverified example gives a nonzero exit code. For records with
`has_source: true`, `--show` prints a self-contained Python example,
**not** the result of a check. It never runs it. From a notebook use
`print(st.example_source("sgd"))`. Start with `linear-fit` for the
single linear model. The `training-basics` and `sgd` snippets show how
to build a schedule on an unprepared model and how to keep fresh SGD
parameters respectively. Both check predictions off the training grid.
Their different initializations and updates are not a benchmark. See
[training basics](../getting-started.md#training-basics) before enabling
the default Hypergrad map on a task requiring unconstrained weights.

For an older wheel lacking this command, run the checker file from a
checkout using **your installed environment** instead. This does not
replace your installation. Use a virtual environment **outside the checkout**
and `-I` to avoid importing from the working directory or user site. Older
builds may look for native libraries in parent directories even with `-I`.
Use `--paths` locally and check that the facade and native extension come
from the expected installation; exit status alone does not check identity:

```sh
/path/to/venv/bin/python -I bindings/st-py/spiraltorch/example_check.py keyed-prefix-transport --paths
```

- **available**: the named entry points and explicitly checked keywords
  can be found. Not proof of a working model, numerical quality, device,
  provider access or a successful forward pass.
- **missing**: the listed symbol, required keyword or native contract is
  absent. A related recipe may still work but is not a semantic substitute.
- **unverified**: the callable exists but its signature cannot establish
  all requested keywords. The CLI exits nonzero for both of the latter cases.
- Distribution metadata, imported Python version and native build version
  are separate. A source build can be usable with a path warning. Use
  `include_paths=True` or `--paths` for local diagnosis; these paths can
  reveal your user and project names.

## Local examples

| Recipe | What to try |
| --- | --- |
| `autograd` / `training-basics` | [Tensors, prediction rows and class IDs](../getting-started.md#training-basics) |
| `trainers` | [Which ModuleTrainer do I need?](../getting-started.md#pick-a-python-trainer) |
| `linear-fit` | [Train and predict from nested rows without the optional NN module](../getting-started.md#pick-a-python-trainer) |
| `sgd` | [Reuse the updated weights](../getting-started.md#python-reuse-the-updated-weights) |
| `native-generation` | [Supported frozen decoder and CPU generation](native-generation.md) |
| `keyed-prefix-transport` | [A query-dependent prefix and geometry save/load](keyed-prefix-transport.md) |
| `choice-orbit` | [Reorder a finite choice set and compare local scores](choice-orbit.md) |
| `choice-patch` | [Protect known rows from a correction](choice-patch.md) |
| `choice-ledger` | [Keep the same receipt through repeated edits](choice-patch.md#keep-a-receipt-through-many-edits) |
| `choice-credit` | [Skip one edit and inspect the live route history](choice-patch.md#skip-one-edit-without-locking-the-next) |
| `choice-sensitivity` | [Measure a particular vote's influence even when two rows have the same history](choice-patch.md#skip-one-edit-without-locking-the-next) |
| `choice-handoff` | [Transfer exact values and write permissions](choice-patch.md#handoff-between-shifts) |
| `choice-weighted` | [Get probabilities with the right outcomes](choice-trace.md#keep-labels-with-their-probabilities) |
| `choice-event-bounds` | [Find a counterexample to a guaranteed photograph](choice-event-bounds.md) |
| `choice-limits` | [Require or exclude observed pairings](choice-event-bounds.md#what-if-a-sensor-rules-out-a-pairing) |
| `choice-question` | [Ask one decisive question without enumerating every table](choice-event-bounds.md#ask-one-decisive-question) |
| `choice-probes` | [Choose which binary questions to ask next](choice-probes.md) |
| `choice-target` | [Choose questions for a specific downstream event](choice-probes.md#plan-for-a-particular-decision) |
| `choice-decide` | [Act or hold after receiving deterministic answers](choice-probes.md#decide-or-hold-after-observing-checks) |
| `choice-trace` | [Track a single box and learn correlated readouts](choice-trace.md) |
| `choice-weave` | [Fit a dependence rule while preserving both observed histograms](choice-weave.md) |
| `zspace-text` | [Compare strings in a fixed width and inspect collisions](zspace-text.md) |
| `zspace-lifted` | [Distinguish high code-point bits without a larger tensor](zspace-text.md#keep-the-high-bits) |
| `poincare-rows` | [Measure row distances and preserve interior weights](poincare-rows.md) |
| `usage-provenance` | Parse only reported usage with `st.api_llm_usage_from_response(response, derive_total=False)` |
