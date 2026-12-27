# Fixed-width Z-space text

The wave encoder produces **two coordinates per Unicode scalar**, not per
byte, token, or displayed character. When comparing names or embedding rows
in a fixed-size model, choose one width for every batch. Keep curvature,
temperature, normalization, encoding and width alongside the model. Appending
the same number of zero coordinates to two rows preserves their L2 distance,
but a downstream model, or a distance that averages over columns, may change.

```python
import spiraltorch as st

names = ["abc\u304b\u3099", "abc\u304b", "abc\u304c"]
check = st.z.inspect_texts(names, width=8)
assert check["overflow"] == [{"index": 0, "suffix": "\u3099"}]
assert [check["widths"][o["index"]] for o in check["overflow"]] == [10]
assert check["prefix_collisions"] == [[0, 1]]
# A scalar-value window would silently lose the combining sound mark.
# NFC instead joins the two spellings of the voiced syllable.
batch = st.z.encode_many(names, width=8, normalization="nfc")
assert batch.widths == (8, 8, 8)
assert batch.tensor.shape() == (3, 8)
assert batch.report["normalized_collisions"] == [[0, 2]]
assert batch.report["coordinate_collisions"] == [[0, 2]]
```

- Default `"none"` preserves input spelling. Use `"nfc"` to compose canonical
  equivalents or `"nfkc"` only if compatibility folding is appropriate.
  For example, NFKC merges "room1" and "room\u2460" (circled digit one).
  Normalization is not fuzzy matching or identity verification.
- Inspection does not compute coordinates. `prefix_collisions` groups rows
  equal under a **hypothetical** window of width/2 scalars.
  `normalized_collisions` compares the complete normalized strings.
  Both include duplicate rows. The report contains normalized text and any
  suffixes: treat it as input data, not anonymous metrics.
- Encoding rejects overflow, runs the existing encoder on each complete
  normalized string, and appends zeros on the right **after** projection.
  Padding with spaces before encoding is different. Width is never inferred.
- `coordinate_collisions` is null until encoding; then it reports identical
  padded f32 rows (both signs of zero compare equal). There is no tolerance.
  The default wave input uses code points modulo 1024, so even unlike letters
  such as "A" and "\u3041" can coincide. Keep original IDs; do not identify
  entities by their coordinates alone.
- Pass a list or tuple of 1..512 nonempty strings. Width must be even,
  2..2048; at most 262144 output cells, 256 KiB of original UTF-8 text, and
  sum of squared normalized lengths at most 8388608 for the direct
  transform. The JSON envelope has a separate bound of 1581056 bytes,
  including escaping. Split large batches without changing the width.

## Keep the high bits

`symbol_collisions` compares the complete **input symbols** before scaling
and projection. Default `encoding="bucket"` reproduces the original wave.
For `"lifted"`, the real signal retains the same low ten bits and positional
envelope; its imaginary part is `temperature * floor(code_point / 1024) / 1088`.
The shared complex Fourier transform still uses two output coordinates per
scalar. Texts entirely below U+0400 use the original computation. No extra
normalization is implied.

```python
import spiraltorch as st

labels = ["\u661f", "\u821f", "a\u0301", "\u00e1"]  # star, boat, two spellings of a-acute
params = dict(width=2, normalization="nfc")
assert st.z.inspect_texts(labels, **params)["symbol_collisions"] == [[0, 1], [2, 3]]
lifted = st.z.encode_many(labels, **params, encoding="lifted")
assert lifted.report["symbol_collisions"] == [[2, 3]]
assert lifted.report["coordinate_collisions"] == [[2, 3]]
encoder = st.LanguageWaveEncoder(-1., .5)
assert lifted.tensor.tolist()[0] == encoder.encode_lifted_z_space(labels[0]).tolist()[0]
```

Different input symbols need not stay distinct under finite precision,
projection or a nearest-neighbor decision. This is a spelling signal,
not a semantic similarity model. Re-encode the **whole** table and queries
in the same mode; do not reuse a model fitted to a different encoding.
The low-level Rust and Python `encode_lifted_wave` and
`encode_lifted_z_space` methods take raw strings without batch normalization.
Non-finite spectra are rejected before the radial map can conceal overflow.
On an earlier development extension the original batch methods may work
without `encoding` and `symbol_collisions` in the report. Check
`st.check_example("zspace-lifted")["status"]` before using those fields.
In Rust use `ZSpaceTextSpec::new(texts, width)` to inherit wire defaults;
older development struct literals need the new `encoding` field.

Python also exports `st.inspect_zspace_texts` and `st.encode_zspace_batch`.
Rust: `st_core::inference::zspace_text::ZSpaceTextSpec` has `inspect` and
`encode`. WebAssembly uses the same keys, validation and normalization;
the tensor is serialized as rows. Expect small platform-specific differences
in trigonometric operations.

```js
const spec = {texts:["moth", "cicada"], width:18, temperature:0.4};
const preview = st.inspectZSpaceTextsObject(spec);
const {rows, report} = st.encodeZSpaceBatchObject(spec);
console.log(report.widths, rows[0].length); // [8,12] 18
```
