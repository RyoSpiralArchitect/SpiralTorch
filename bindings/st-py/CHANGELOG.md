# SpiralTorch (Python) changelog

## 0.4.35

These notes describe the source, not a wheel qualification or publication
receipt. Check the [installed APIs](../../docs/python/example-check.md) with
`python -m spiraltorch.example_check --all` before picking an example.
Without an argument the command lists the catalogue; it does not check support.

- Carry forward the changes below from the unpublished 0.4.34 tag. Measure
  checkpoint file reads in an isolated CPython process, including on 3.8.
  The ordinary Linux CI floor now covers the release wheel's 3.8 tests.

- **Before loading older weights**, check the
  [storage layout migration guide](../../docs/python/choice-patch.md#resuming-across-storage-layouts).
  New JSON and bincode state dictionaries store logical row-major values.
  For ambiguous untagged weights, pass verified per-parameter `legacy_layouts`
  to `st.nn.load` rather than guessing. Keep the originals. Migrating weights
  does not recover ambiguous optimizer history or guarantee exact resume.

- Use `AutogradTensor.tolist()` for rows or `.item()` for one scalar.
  [Batch text](../../docs/python/zspace-text.md) at a fixed width with
  optional Unicode normalization. Opt into `encoding="lifted"` for high
  code-point bits and inspect symbol and coordinate collisions separately.
- Use [strict row distances](../../docs/python/poincare-rows.md) from the
  attention geometry and opt into standalone `Hypergrad.apply_projected`
  to avoid the final tanh rewrite of interior weights.
- Find [CPU examples](../../docs/python/example-check.md) by purpose with
  `st.find_examples("regression")` or `python -m spiraltorch.example_check --find VJP`.
  Search Japanese or mixed terms (`st.find_examples("履歴 VJP")`) or
  request Japanese descriptions with `language="ja"`.
  After a miss use `st.suggest_example_terms(query)` or `--suggest` for
  shorter search terms without changing the original results.
  Inspect a specific vote's sensitivity with `choice-sensitivity`.
  Discover `tensor` and `label_tensor` in `dir(spiraltorch)`. Show source with
  `python -m spiraltorch.example_check training-basics --show`.
  `LinearTrainer` names the built-in linear model trainer and
  `NetworkTrainer` (NN builds) names the supplied-module trainer.
  Both original `ModuleTrainer` names still work on full builds. In a
  build without NN, the namespace no longer substitutes the incompatible
  root trainer. Try `python -m spiraltorch.example_check linear-fit --show`.
  Mixed Hypergrad and Realgrad updates validate both tapes before
  committing a parameter. This does not roll back an entire module.
  Rebind updated [SGD parameters](../../docs/getting-started.md#python-reuse-the-updated-weights)
  with `step_and_parameters()`; old handles do not follow the optimizer.
- [Edit selected relations](../../docs/python/choice-patch.md) with an
  explicit write mask, learn [transport](../../docs/python/choice-transport.md)
  or address a [relay](../../docs/python/choice-relay.md) through current
  predictions. Keep a fixed mask across edits with `choice_ledger`,
  seal more rows with `restrict` or [hand off exact logits and locks](../../docs/python/choice-patch.md#handoff-between-shifts).
  Select a single edit with `event_mask` without changing the persistent
  policy. A fully skipped event validates the request but attaches no
  route to the graph. `route_history()` returns one cumulative participation
  flag per row, not an event log or a promise of nonzero gradients.
  A soft identity preference alone is not write protection.
- Keep alternative histories together using [paths](../../docs/python/choice-paths.md)
  or a [trace](../../docs/python/choice-trace.md) of selected identities;
  `weighted()` returns probabilities with labels and contributing paths.
  Bound an [event](../../docs/python/choice-event-bounds.md) from two
  inventories, optionally with cell `limits` and an infeasibility
  certificate, or [plan binary observations](../../docs/python/choice-probes.md)
  without reading the answers. Use `choice_target_plan` to focus the
  design on particular downstream events rather than all directions.
  Both planners expose `near_best` along the selected prefix.
  `choice_decision` requires all matching outcomes to agree by default.
  With both `mistake_cost` and `hold_cost`, it can choose a uniquely
  cheapest action even when outcomes disagree. Missing observations,
  no matches and ties for the lowest cost always result in a hold.
  `choice_event_question` tests which single cell observation can settle
  an event threshold over every feasible pairing of two inventories.
  Fit [dependence between two choices](../../docs/python/choice-weave.md)
  without altering the supplied marginals. These are bounded local tensor
  graphs, not resident GPU execution or an implicit language parser.
- Compare [reordered choices](../../docs/python/choice-orbit.md) and
  [train an aligned readout](../../docs/python/choice-orbit-learning.md).
  To distinguish a missing provider token total from a derived one, pass
  `derive_total=False` to `api_llm_usage_from_response`.
- Use [keyed prefix transport](../../docs/python/keyed-prefix-transport.md)
  with supported native CPU decoder configurations. Frozen base weights,
  optional integrations and full-model fine-tuning remain distinct.
- Large Metal attention backward passes now split work across command
  buffers in one submission. This does not establish a cause for prior
  GPU failures. Source tests and [final-wheel qualification](../../docs/ops/byte-release-qualification.md)
  answer different questions; neither demonstrates a language quality gain.

## 0.4.34 (not published)

The [first wheel run](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/52461881913)
stopped at the Linux CPython 3.8 allocation test before signing. No wheels
from this tag were admitted for GPU qualification or published.

## 0.4.33

This section describes the source release contents, not a publication receipt.
Final-wheel qualification and availability are tracked in the
[release runbook](../../docs/ops/release.md) and
[PyPI release history](https://pypi.org/project/spiraltorch/#history).

- Include the native weight loader, supported frozen GPT-2 execution,
  geometry-only language-loss learning, corpus evaluation and resumable
  generation developed after 0.4.32. Rust owns computation; Python transports
  inputs without mandatory Torch or NumPy. Arbitrary HF architectures,
  full-model fine-tuning and native PEFT import remain outside this contract.
- Integrate the reviewed TLS dependency refresh and finite, same-wheel release
  qualification. Signed wheel preparation is separate from publication; no
  tolerance change or implicit retry is permitted. Publication reuses the
  qualified wheel bytes instead of rebuilding them.
  The separately recorded GPU resume discrepancy remains unresolved in
  [#2289](https://github.com/RyoSpiralArchitect/SpiralTorch/issues/2289).
- Record the actual pinned Rust/maturin build identities and preserve original
  unqualified wheels before smoke tests, with separate installed-byte receipts.
  Publication still requires the success-only final-wheel gates. This improves
  evidence retention; it does not recover missing historical binaries or explain
  the earlier numerical failures.

### Implementation History

The entries below record additions since 0.4.32. Their earlier "source-only"
and fixed-candidate labels describe the development-time boundary: those
additions were not part of the immutable 0.4.32 wheels.

- Avoid overflowing the shifted-logit subtraction in resident headwise/querywise
  mixture softmax. Opposite-sign extreme logits receive zero mass before the
  subtraction only where their exponential is already below f32 range; ordinary
  masses and large-component router pullbacks retain the existing contract.
  Separately retain exact prepared-study SGD replay failures. This portability
  fix is not an identified cause or repair of the unresolved GPU study failures.

- Harden installed-wheel qualification: verify clipped byte-decoder method and
  shipped stub signatures without acquiring a GPU, forbid foreign ML imports
  in the shared native smoke, and run standalone geometry AdamW in manual and
  minimum-Python wheel checks. Retain bounded GPU/runtime/library identity only
  on an exact contextual-resume mismatch. No arithmetic change, numerical fix,
  new package version or publication is implied.

- Integrate native projection/readout policy, repetition learning, clipping and
  corpus evaluation. Evaluation reports the active readout accumulator and
  stays unsmoothed NLL without repetition penalties; combined learning/evaluation
  resume tests cover both f32 and opt-in f64 vocabulary-head accumulation.

- Add `NativeCausalLm.evaluate_documents`: native, read-only corpus NLL and
  perplexity for the supported decoder and attached geometry. Rust covers
  within-document targets including short tails, masks selected labels and
  reduces by target count. Python only transports bounded documents. The corpus
  training example can score a separate corpus periodically without Torch or
  changing optimizer/cursor state. Source-only after 0.4.32; no release or
  resolution of the independent contextual-study CI discrepancy is implied.

- Expose resident byte-decoder `sgd_with_rates_clipped` and
  `adamw_with_rates_clipped` directly to Python. Shared Rust/WGPU kernels
  compute one norm over nonzero-rate gradients before SGD or AdamW moments;
  frozen derivatives still validate and zero rates preserve weights/moments/
  clocks. No Torch or host-gradient scaling is involved. Clipping/rates remain
  explicit caller state after checkpoint restoration. The packaged geometric
  byte-LM example accepts `--optimizer`, `--rate`, and `--max-norm`.
  Source-only after 0.4.32; this does not resolve the separately recorded
  contextual-study CI resume discrepancy or qualify a new release.

- Align native Linear/LoRA parameter and accumulated-gradient layouts before
  SGD, Realgrad or AmegaHypergrad updates, canonicalizing storage to row-major
  during nonempty backward. Column-major state now follows the
  same logical update as row-major state, including warmed projection caches
  and multiple microbatches. Add installed-wheel learning gates with foreign ML
  imports forbidden and remove the legacy Linear/LoRA test's fake Torch module.
  This fixes native layer primitives; it does not add PEFT import or LoRA
  placement/learning inside `NativeCausalLm`.

- Add opt-in native repetition-unlikelihood learning for the frozen GPT-2
  decoder and attached geometry. Shared Rust tensor loss/VJP and candidate
  selection feed decoder gradients, independently normalized accumulation,
  SGD/AdamW and pinned trainer continuation. Python transports a versioned
  `repetition` recipe; it performs no Torch/NumPy computation. Three candidate
  sources are supported with deterministic native proposal ties. Default CE
  and checkpoint formats are unchanged; legacy HF v3 remains an explicit
  foreign-model path. No language-quality or speed improvement is claimed.
  Qualify the public corpus-to-generation examples through separate-process
  continuation; generation summaries identify the effective full-prefix/KV
  execution instead of always claiming no cache.

- Optimize ordinary packed CPU projections across eight independent columns,
  retaining each default f32 dot's reduction order; advance autotuning to v7.
  Add opt-in `NativeCausalLm.with_readout_accumulator("f64")` for the vocabulary
  head and its input-gradient projection, with f32 storage/output. Rust owns
  arithmetic and policy binding across loss, geometry learning, KV contexts
  and trainer/generator continuation. Cross-policy gradients/checkpoints reject;
  default f32 checkpoint bytes remain unchanged. Scoped GPT-2 comparisons and
  exact native resume checks are recorded separately from quality and speed
  claims. Installed-wheel gates cover the new API on all release platforms and
  the Linux CPython 3.8 floor; existing published wheels are unchanged.

- Add `NativeCausalLmGenerator` for Rust-owned greedy/seeded sampling, EOS,
  ordinary or Z-Space token control, and pinned continuation. Explicit
  `execution.kind="kv_cache"` reuses native K/V through `NativeCausalLmContext`;
  default full-prefix v1 checkpoint bytes remain unchanged. Row-local geometry
  evaluates new rows; causal geometry retains and replays its native input
  history. Atomic updates preserve context on errors, and cached resume rebuilds
  the original prefill/append chronology. No Torch/NumPy fallback, GPU serving
  claim or change to the already-published 0.4.32 wheels.

- Add Rust-owned `NativeCausalLmTrainer` for fixed-order document-safe geometry
  learning, token-weighted microbatch groups and atomic model/optimizer/cursor
  updates. Native checkpoints bind base, complete tokens/labels, recipe and
  accepted-update position. Expose thin Python handles and an offline example;
  no Torch fallback, shuffle or base-weight FT is implied.

- Compact native selected-label readout before final normalization and the
  vocabulary head, including reverse scatter into the unchanged full decoder
  context. Logit budgets now cover actual scored rows after bounded label
  extraction; ordinary full/last-only forward admission is unchanged. Reuse
  shared row-gather/scatter kernels, with no added gather when all targets
  participate. Unrequested vocabulary overflow cannot suppress a valid loss.
  CPU autotuning v6 retains exact small row counts instead of treating 1/4 rows
  as an 8-row trial; old cached selections are not reused.
  This is source-only after 0.4.32, not GPU or whole-training speed evidence.

- Add optional unshifted causal `labels` and `label_smoothing` to native LM
  loss/geometry learning. Shared Rust CE/VJP handles `-100` exclusions and
  uniform smoothing; input context is not removed. Accumulation weights by
  non-ignored shifted targets and rejects mixed smoothing objectives. Default
  full-target behavior is unchanged. No padding/attention mask is inferred,
  and fully ignored microbatches fail before decoder execution. Source-only
  after 0.4.32; the optional HF Trainer remains an explicit foreign client.

- Add Rust-owned `NativeCausalLmAccumulator` for token-weighted geometry
  learning over variable-length, unpadded microbatches. Loss and parameter
  means accumulate without Python tensor arithmetic or retained decoder tapes;
  shared SGD/AdamW applies once per group, with clipping after reduction.
  Invalid additions are atomic, and stale model snapshots are rejected.
  Pending accumulations are not checkpointed; resume at optimizer boundaries.
  Source-only after 0.4.32, not full-model FT or a memory/speed measurement.

- Add `NativeGeometryAdamW` for standalone geometry and frozen GPT-2
  language-loss learning. The shared Rust AdamW/global-norm kernels own
  adaptive updates; Python only transports inputs. Atomic model/optimizer
  pairs preserve frozen and absent placements, reject invalid candidates,
  and resume from pinned geometry plus bounded moment/clock checkpoints.
  Zero rate freezes values, moments and clocks by the existing ST contract.
  Source-only after the immutable 0.4.32 release; no whole-model FT or GPU
  optimizer execution is claimed.

- Add native `vjp_parameters` / `vjp_parameters_buffer` for all 14 geometry
  recipe configurations. Shared Rust pullbacks omit unused input adjoints in
  standalone SGD and at the earliest frozen-GPT-2 geometry site, preventing
  discarded input-gradient overflow from suppressing valid learning. Complete
  VJPs remain available for preceding-site propagation; required parameter
  validation and atomic updates are unchanged. Source-only after the fixed
  0.4.32 candidate, not a new Torch dependency or measured speedup.

- Add end-to-end native language-loss gradients for geometry fine-tuning on
  the frozen GPT-2 decoder. Rust owns full decoder pullback and atomic
  multi-placement SGD, with sealed snapshot-bound gradients, artifact restore,
  block checkpoint recomputation, cached packed transposes and input-only
  LayerNorm gradients. Python remains transport only; optional Torch/HF tests
  compare all 14 recipe configurations. No base-weight FT, padding or KV cache
  is implied. This remains after the fixed 0.4.32 candidate.

- Add `NativeCausalLm` with an explicit GPT-2 safetensors importer: complete
  frozen token-ID-to-logits/NLL/greedy execution in Rust, prepacked CPU
  projections, tied/untied output heads and validated native geometry output
  placements. Config/checkpoint identity and work budgets are enforced before
  execution. This does not convert arbitrary HF architectures or provide
  padding, KV cache, dropout or full-model backward/FT. Source-only after the
  fixed 0.4.32 release candidate.

- Add Rust-owned bounded safetensors ingress and Python `SafeTensorArchive` /
  `NdTensor` handles. F32/F16/BF16 weights reach native host tensors with shapes
  preserved, explicit rank-two conversion, strict header validation and finite
  materialization. No Python safetensors, NumPy or Torch is required. This is a
  source-only weight loader after the fixed 0.4.32 candidate, not a whole HF
  executor or automatic checkpoint-to-model conversion.

- Extend the native geometry artifact runtime to pointwise and fixed-anchor
  elliptic adapters. Rust owns input projection, chart construction, readout,
  complete first-order pullback and SGD; Python transports the same saved
  artifact without Torch or NumPy. This source-only extension is not part of the original
  0.4.32 candidate qualification and does not change existing HF wrappers.
- Add explicit full-context native sequence forward/MSE APIs for causal and
  gated-causal elliptic artifacts, with captured batch/sequence shape, shared
  native residual/SGD semantics and pre-extraction row/value/score-pair limits.
  Existing pointwise recipes can use the same sequence entry. Full unpadded
  contexts only: no padding mask or KV cache, and no implicit row flattening
  into one causal stream. This extension is also source-only after the candidate.
- Recover Topos resonance and all five fractional adapter compositions into
  the same native runtime. Rust owns gates, residuals, log-order/angle controls,
  complete VJPs and atomic SGD, reusing `st-core`/`st-frac` kernels. Fractional
  recipes require explicit sequence boundaries and enforce value/product
  budgets before Python input extraction, including zero-strength calls.
  This source-only extension does not change the fixed 0.4.32 candidate or
  imply Torch-free execution of a whole HF model.

## 0.4.32

0.4.32 was published and its three official wheel hashes verified on 2026-10-18.
See the [release receipt](../../docs/ops/release.md). The newer native LM,
AdamW and accumulation APIs above are not included in those immutable wheels.

- Add `NativeGeometryRuntime` and immutable `NativeGeometryBatch` to execute
  portable channel-affine and WaveGate v1/v2 placements without Torch, NumPy or
  Transformers. Rust owns residual composition, first-order pullbacks, mean-MSE
  and atomic stateless SGD, sharing existing kernels and artifact validators.
  Stale snapshots and invalid updates fail without changing the current state;
  fixed buffers and frozen parameters remain unchanged. This is an f32 CPU
  adapter runtime, not a whole HF model loader or resident-GPU speed claim.
- Gate the installed package on native learning/save/reload tests with Torch
  imports forbidden, while keeping optional Torch transport parity separate.

- Add Rust-owned `ByteCorpusServingGate`, `ResidentByteServing` and
  `ResidentByteCandidate`: fixed evaluation windows/limits, actual paired loss
  and geometry/router measurements, slot/generation-bound activation and exact
  one-step rollback. Python and the standalone WASM client share the same
  implementation. Reports cannot be imported as permits. This is local serving
  mechanics, not a registry, HF executor or quality claim. Source-only after 0.4.31.
- Add source-bound `ByteCorpusModelArtifact` and policy-constrained
  `ResidentByteInference`. Rust binds selected model/geometry, all-case study
  identity and explicit `fixed_window_frozen.v1` policy; exact artifact bytes
  require a caller-pinned ID at import. Forwards carry the originating ID and
  expose no parameter updates or external biases. This is not promotion,
  training attestation or a language-quality result. Source-only after 0.4.31.
- Add CPU-only `ByteCorpusStudy.case_checkpoint` to hand an explicitly selected
  case to the existing typed byte-decoder restore API after Rust validates the
  entire request-bound study. Preserve learned geometry, routers and revision;
  retain the full study for provenance and policy-correct resume. Extraction is
  not a model-promotion or language-quality decision. Source-only after 0.4.31.

## 0.4.31

Published on 2026-10-14. The three platform wheels on
[PyPI](https://pypi.org/project/spiraltorch/0.4.31/) were verified against the signed
[release manifest](https://github.com/RyoSpiralArchitect/SpiralTorch/releases/tag/v0.4.31)
and an isolated public-index installation. Later source additions described
above are not part of those immutable wheels.

- Expose the shared Rust/WASM byte-corpus runner through eight `spiraltorch.nn`
  classes: bounded exact-byte study requests, immutable request-bound experiment
  checkpoints, accepted-update segments, and existing calibration/headwise/
  shared-mixture/contextual preparation. No Python training semantics are added.
- Make Rust study preflight and checkpoint validation usable without WGPU.
  CPU wheels expose the same contracts and structural query preparation, while
  measured preparation and execution explicitly require a real WGPU device.
  These APIs require 0.4.31 or a source build; they are absent from 0.4.30.
- Gate all installed release wheels on the new native study exports, exact-byte
  request identity, and CPU-only segment preflight without optional ML packages.
  Retain separate real-WGPU learning/resume and historical native/WASM checkpoint
  qualification. This is API/numerical compatibility, not a new learning-quality
  result or a GPU-speed claim.

## 0.4.30

Published to PyPI after the signed release and installed-wheel verification.

- Expose the Rust-owned complete byte decoder through `spiraltorch.nn`:
  immutable byte batches, model/geometry plans, owning resident forward/VJP
  handles, explicit next-byte loss, atomic SGD and per-parameter rates.
  Transfers and acceptance reads remain explicit; there is no implicit CPU
  fallback for this resident training API.
- Connect Poincare, Euclidean chord, categorical Fisher-Rao and complex
  projective chord metrics, headwise routing, shared mixtures and causal
  query-position-conditioned mixtures. Wave decay/phase, geometric projection,
  gains and routers train under the same full-model owner as QKV and Topos.
  The contextual router uses geometry coordinates, not the projected Q tensor.
- Expose the existing Rust/WASM checkpoint schemas through bounded JSON,
  immutable captures and fresh-owner restore. Preserve attempted revisions;
  data cursors, external biases, kernel choices and rate/stop-gradient policies
  remain explicit caller state. Checkpoints do not claim Adam/optimizer resume.
- Add portable construction/type-discovery checks, opt-in real-GPU learning
  and resume tests, an installed-wheel smoke and a dependency-light example.
  These tiny mechanics checks do not establish language-quality improvements,
  a pretrained HF integration, streaming KV caches, or a PyTorch speedup.

## 0.4.29

- Carry forward the learning, geometry, resident execution, Python compatibility,
  and documentation changes described under 0.4.28 below. The 0.4.28 tag's three
  wheels built successfully, but release attachment failed before signing and
  that version was not uploaded to PyPI. Keep its tag unchanged; this version
  requires a fresh official build, signed release assets, and verified upload.
- Validate tracked Cargo/Python license metadata before wheel builds. Declare
  the active benchmark fixture's existing AGPL license and supplement three
  exact historical fixture hashes without changing their evidence bytes.
  Preserve the frozen manifest bytes under Windows checkout conversion.
- Refresh the grouped Rust dependency updates for bitflags, crossbeam-channel,
  uuid, smallvec, and the wasm-bindgen/web-sys family. Align the WASM JavaScript
  generator with the locked Rust schema at 0.2.129, with an early mismatch
  regression and source-specific replay instructions. Historical benchmark
  toolchain pins remain historical; this is not a new performance comparison.

Package version metadata is preparation, not confirmation of publication.
Consult the [release runbook](../../docs/ops/release.md) and PyPI release history.

## 0.4.28

Source milestone; not published to PyPI because release attachment failed.

### Learning And Geometry

- Connect Rust-owned Topos resonance, WaveGate, elliptic/Lie, and causal
  fractional-history operators to native Python and scalar WASM clients, with
  owned captures, typed-buffer transport, and first-order derivatives. Add
  optional Torch/HF adapters, explicit placement and checkpoint-continuation
  helpers. The Torch geometry bridges execute Rust f32 on CPU even for MPS/CUDA
  inputs; they are not GPU-resident HF training, higher-order autograd, AMP, or
  `torch.compile` support.
- Preserve the actual host `nn.Sequential` forward activations for backward,
  including stochastic masks and stateful child pullbacks. Repeated cotangents
  and gradient clearing can reuse a valid capture; only the latest successful
  forward is authoritative. **Migration:** prepare the trainer before forward;
  after parameter/mode/structure changes or state loading, run forward again
  before backward. Use `forward_untracked()` for explicit inference without
  container activation retention. Captures retain additional host memory;
  failed backward does not roll back gradients already accumulated by children.
- Add shared-feature Topos gates to native NN learning and the v5 resident
  inference/training plan. Keep explicit resident updates and checked weight
  handoff separate from automatic `ModuleTrainer` routing or optimizer resume.

### Resident Execution And Interoperability

- Expose owning N-D WGPU tensors, views and chained operations with explicit
  upload/readback boundaries. Lower supported high-level NN modules into
  reusable resident graphs, including Linear/GELU, LayerNorm and shared-row
  Topos inside `Sequential`. Unsupported layers reject rather than silently
  executing on the host; ordinary host `Tensor` remains a different route.
- Extend explicit resident loss/VJP/SGD, classification and microbatch training,
  clipping/momentum, and vision convolution/backbone training clients. Python
  and separately built WASM clients share Rust semantics and checked
  weight/input checkpoint boundaries, not a general optimizer-state resume.
- Harden parameter-pack/cache invalidation, foreign DLPack ownership, tensor
  layouts and numerical guards. Retain matched backend comparisons and rejected
  optimizations without claiming a universal PyTorch speedup. Geometry effects
  and pretrained-model learning quality require separate controlled evidence.

### Documentation And Release Gates

- Restore the normal import path on Python 3.8/3.9 by avoiding their unsupported
  dataclass `slots` keyword for `ZMetrics`; retain slots on Python 3.10+ and
  preserve fields, defaults and `dataclasses.replace`. Gate the installed Linux
  wheel on CPython 3.8 learning-stack smoke in CI and both wheel-build paths,
  without rebuilding Rust or claiming optional-HF/all-platform compatibility.
- Keep eager HF callback type aliases importable on Python 3.8/3.9 with
  `typing` generics, `Optional`, and forward-referenced subprocess annotations;
  optional HF runtimes are still not required for the normal import path.
- Gate installed wheels on native Sequential captures, shared-Topos learning
  and weight handoff, WaveGate/Elliptic/fractional-history derivatives, and
  resident plan round-tripping. These bounded CPU mechanics checks require no
  optional ML packages and do not claim GPU execution or LLM quality gains.
- Require the direct manual PyPI job to wait for successful signed-asset
  attachment and verified GitHub Release publication, not only wheel builds.
  A failure in signing or release finalization now prevents that upload path.
  Reject tagless publish requests before building; retain tagless build-only
  preflights.

- Shorten the repository and PyPI entry points; relocate detailed APIs, training
  recipes, browser examples, and build validation to indexed topic guides.
  Preserve the README Python smoke surface after the move. Centralize the
  reviewed-source -> immutable tag -> signed wheels -> verified PyPI checklist
  in the release runbook, keeping source-only APIs distinct from shipped wheels.

See the [learning bridge](../../docs/geometric_learning_bridge.md),
[Topos capture and migration notes](../../docs/topos_learning.md),
[resident module boundary](../../docs/module_resident_forward.md), and
[release runbook](../../docs/ops/release.md) for supported routes and validation
scope. A source version bump is not evidence of published platform wheels.

## 0.4.27

- Deliver the native LayerNorm autograd APIs from 0.4.26 through a corrected
  immutable-release workflow. Version 0.4.26 was tagged but was not published
  to PyPI: its empty GitHub Release was finalized before attaching assets.
- Stage signed assets on a draft, require matching asset names, sizes and
  SHA-256 digests, then publish last. Refuse already-published releases and
  conflicting draft assets instead of replacing them or moving tags.

## 0.4.26

- Expose affine LayerNorm on the Rust-owned autograd graph through Python and
  WASM. Add a graph-free Python Tensor VJP and complete the related WASM
  nonlinear/classification TypeScript declarations.
- Share the input/gamma/beta VJP with native `nn.LayerNorm`. Preserve explicit
  affine-only scaling in `st-nn`; autograd sums affine gradients without a
  second batch average. Keep CPU intermediates in f64 and retain the existing
  hybrid WGPU tensor-utility path.
- Cover frozen/shared parents, finite large cancellation, tiny variance,
  invalid inputs and failure atomicity. Validate against finite differences,
  PyTorch float64 and a normalized residual classifier; run a 400-step native
  LayerNorm fixture in Python, WASM and release-wheel smoke tests.

## 0.4.25

- Correct affine LayerNorm variance on CPU and WGPU for large offsets and wide
  finite ranges. Use centered f64 CPU moments and scaled Welford GPU reductions;
  avoid overflowing/subnormal GPU reciprocals without a CPU fallback.
- Share the same normalized rows and inverse standard deviations with
  `nn.LayerNorm.backward()`, preserving its existing gradient backend routes and
  affine-gradient scaling. Expose `Tensor.layer_norm_stats(epsilon=...)` in
  Rust and Python for native training-state reuse.
- Reject undefined constant-row/zero-epsilon normalization and overflowing
  fused residual values before dispatch. Add numerical, gradient translation,
  real-WGPU receipt, NumPy/PyTorch, and installed-wheel regression checks.

## 0.4.21

- Extend the Rust-owned autograd graph with broadcast row bias, ReLU,
  tanh-approximate GELU, and the full row-softmax VJP. Python and WASM expose
  the same Rust operations; add a deterministic 600-step nonlinear learning
  fixture and finite-difference/PyTorch gradient parity tests.
- Protect graph values and committed gradients from pre-existing mutable
  DLPack aliases. Native snapshots share read-only versioned exports and copy
  for legacy consumers; uniquely owned Rust buffers retain their no-copy
  capture path. Expose Tensor.snapshot() and Tensor.is_snapshot() in Python.
- Normalize graph leaves and VJP seeds to logical row-major order. Handle empty GELU
  backward tensors as explicit no-ops, reject non-finite seeds/results, and
  stabilize saturated GELU derivatives on both CPU and WGPU.
- Accumulate CPU row reductions in f64 before final f32 validation so large
  cancelling cotangents remain valid. Share the canonical tensor GELU derivative
  with the upper-layer CPU fallback instead of maintaining a second formula.

## 0.4.20

- Add Rust-owned DLPack 1.0 versioned interchange with a safe RAII handle for
  direct Rust callers, read-only foreign storage, explicit copy policies, and
  matching Python `max_version`, `dl_device`, and `copy` export arguments.
  Preserve legacy zero-copy exports for writable CPU f32 tensors. Accept empty
  axes, reject overflowing byte spans, and fix the 64-bit byte-offset ABI on
  WASM32. Cover real NumPy/PyTorch ownership and single-use capsule transfers.
- Use the shipped Python helper implementation for the source-checkout fallback
  bridge and load native export helpers only on demand. Keep helper submodules
  from replacing the hypergrad factory.
- Keep source-only ecosystem inspection helpers importable without a native
  build; require the native Tensor only when conversion is requested, and keep
  both cross-entropy import aliases available without simulating the Rust loss.
  Defer native model imports in fine-tuning examples until execution, so help
  and checkpoint-shape inspection remain usable before building the extension.
- Repair NumPy-backed DLPack capsule imports and restore module/import state
  even when test setup fails. Run the previously separated NumPy tensor suites
  and import-boundary regressions in CI.

## 0.4.19

- Upgrade the native binding and embedded-Python benchmarks from PyO3 0.24.2
  to 0.29.2, removing deprecated object-conversion and interpreter-attachment
  shims. The Python 3.8+ abi3 wheel contract, public API, and default backend
  feature policy remain unchanged. Both native module entrypoints explicitly
  retain the existing GIL requirement rather than silently opting into PyO3's
  new free-threaded default.
- Make cloned Python-class extraction explicit, propagate fallible object
  conversions, and preserve callback and DLPack ownership across the Rust/Python
  boundary without a crate-wide deprecation suppression.
- Add native lifetime regressions for state-dict extraction, retained callback
  arguments, callback exceptions, and single-use DLPack transfers, plus optional
  real-PyTorch interop. CI now also type-checks the embedded Python benchmark.

## 0.4.18

- Add Rust-owned complex Schrodinger steps that preserve both quadratures,
  including analytic real Euclidean VJPs for real/imaginary state and shared
  potential. Config and noise remain fixed witnesses; real-input v1 is unchanged.
- Expose the identical bounded request in Python and WASM, include the complex
  lifecycle in runtime catalog v4 and installed-wheel smoke, and add a
  three-step potential-fitting example with full reverse trajectory gradients.
- Pin the complex kernel's transcendental implementation to Rust libm 0.2.16:
  a real native/WASM expf rounding mismatch was found and fixed without weakening
  replay equality. Include the failing witness as a golden-bits regression.

## 0.4.17

- Promote the existing Rust stochastic Schrodinger kernel into a direct,
  content-addressed cross-client protocol. Forward receipts bind the complete
  shape, state, potential, configuration, and explicit standard-normal noise
  witness; omitting noise records a zero witness instead of sampling an
  implicit RNG.
- Add a replayable analytic VJP of the real quadrature with respect to input and
  potential. Standard-normal noise and configuration remain fixed witnesses;
  Rust recomputes phase from the canonical forward request and never accepts
  browser- or Python-supplied phase evidence. Changed requests, outputs,
  gradients, audits, or identities fail closed.
- Expose the same bounded semantics through passive Python containers and
  JSON-only WASM entrypoints, add complete PEP 561 and TypeScript declarations,
  and publish the lifecycle as runtime protocol catalog v3. Installed-wheel
  smoke now executes forward, replay, VJP, and VJP replay before release.

## 0.4.16

- Promote token periodicity into runtime protocol catalog v2 as the fourth
  Rust-owned cross-client lifecycle. The content-addressed catalog now records
  each Rust, Python, and WASM surface's normal-admission profile and guarantee;
  serialized Python/WASM surfaces also carry protocol-specific byte/node/depth
  limits instead of relying on binding-local documentation.
- Harden normal periodicity ingress before materialization. Python snapshots only
  passive `list`/`tuple` token containers and `dict` reports without invoking
  subclass hooks, while WASM JSON entrypoints reject oversized strings,
  duplicate keys, excessive nodes, and excessive depth before serde. WASM Object
  helpers remain explicitly trusted-local.
- Make `st-core` the single source of generation-evidence, periodicity,
  repetition-unlikelihood, and semantic-review ingress limits. Python and WASM
  bindings consume those constants directly, and installed-wheel release smoke
  now executes all four protocol lifecycles.

## 0.4.15

- Add a content-addressed Rust-owned runtime protocol catalog that records the
  exact Rust, Python, and WASM operations for generation evidence, repetition
  unlikelihood, and blinded semantic review. Catalog replay fails closed on
  drift, and binding tests prove every advertised Python/WASM operation exists.
- Expose generation-evidence construction and replay through WASM JSON and
  trusted-local object APIs, with browser-number compatibility and the same
  canonical Rust evidence identity used by direct Rust and Python clients.
  Catalogued JSON routes now bound bytes, nodes, and depth before parsing;
  active-object transports are deliberately outside the hostile-input claim.
- Bound repetition-unlikelihood work and materialized plan size before heavy
  planning, preserve explicit trusted historical replay only in Rust/Python,
  and keep all WASM ingress on the current bounded contract.
- Complete semantic-review packet sealing, map commitment, draft validation,
  unblinding, and receipt replay across Python and WASM. Aggregate text,
  mapping, node, depth, duplicate-key, getter/Proxy, and dict-subclass ingress
  paths now fail closed before unbounded materialization.
- Make both normal and release wheel workflows run the installed wheel through
  the catalog and all three protocol lifecycles before artifacts can be
  uploaded or published.
- Bound normal generation, repetition, and semantic-review Python ingress
  before serde materialization. Facade snapshots accept passive
  `dict`/`list`/`tuple` containers, bypass subclass overrides, reject arbitrary
  mapping/sequence type and enumeration hooks (including `__class__` proxies),
  and preserve tuple inputs without copying complete token trees. Trusted legacy
  replay retains its historical converter and budget semantics without
  inspecting active outer containers. Public annotations and PEP 561 stubs now
  declare those concrete passive containers rather than promising arbitrary
  active protocols.

## 0.4.14

- HF optimizer feedback ablation: add a resumable three-arm
  `observe` / `raw_unguarded` / `raw_loss_guard` study that replays one
  Rust-owned raw trajectory, seals the complete Rust-resolved feedback config
  and loaded native binary, verifies per-update feedback lineage and measured
  dose, and reports bounded guarded-versus-unguarded contrasts without turning
  them into a general efficacy claim. The HF bridge also gains an explicit,
  Transformers-version-aware CPU training route for exact matched recipes and
  a side-effect-free argument-validation receipt used before plans are sealed;
  feedback studies also require a non-empty tokenized evaluation split before
  Trainer construction.
- Runtime execution plan v8 and capability observation v4: make row broadcast,
  axis-0 sum, and scaled axis-0 sum Rust-owned typed workloads alongside max
  readout. Mean/Sum GNN readouts now execute forward and backward under one
  exact workload plan, with the same receipt contract exposed to Python and
  WASM. Axis-0 sum wrappers no longer reconstruct unchecked CPU results after
  a Rust validation or execution-contract failure.
- Runtime-device route v4: retain canonical evidence in the Rust payload, bind
  the request and derived decision with domain-separated SHA-256 commitments,
  reject cross-report effective-backend readiness drift, and expose Rust-owned
  self-validation and request replay to Python and WASM. Python no longer keeps
  a second copy of the contract identity constants.
- Z-space trace schema v2: record the complete Rust-owned coherence simplex as
  a versioned distribution witness, decode stable plugin records before trainer
  replay, and reject missing, contradictory, or non-Rust evidence. Python and
  WASM expose the same witness build/validate APIs without host-language
  entropy or concentration formulas.
- Z-space coherence projection v2: validate entropy, support counts, dominant
  channel, and raw response mean against their supplied Rust-side evidence;
  reject non-finite symmetry probes; and expose the same validation formula and
  failures through Python and WASM without host-language repair.
- Topos Z-space projection v2: the Rust payload now names its six-axis gradient
  basis, exact resize rule, and ordered semantic channels. Python and WASM
  transport that identity into posterior controls instead of attaching an
  unlabelled positional vector.
- Z-space posterior v2: replace raw one-sided FFT magnitudes with a
  Parseval-normalized spectral contract, make fractional and drift ratios
  scale-consistent down to nonzero tiny states, and make latent-gradient
  normalization continuous and bounded. Rust now computes residual over only
  observed metrics, applies telemetry as conservative confidence reliability,
  and preserves every external gradient as a basis-tagged `control_gradient`
  instead of resizing it into latent coordinates. Python and WASM expose the
  same diagnostics, gradient identities, and fail-closed request rules.
- Z-space partial fusion v3: add Rust-owned gradient basis identity, reject
  equal-length vectors with incompatible semantics, expose the canonical
  metric-cycle projector to Python and WASM, and route API response/distortion
  gradients through that projector. API runtime fusion now combines named
  metrics first and performs one Rust-owned runtime-width projection, replacing
  heterogeneous positional context gradients with explicit audit fields that
  remain attached to `ZSpaceInference.fusion` and API traces.
- Runtime-device route v3: move payload-level execution readiness into the
  Rust-owned contract, preserve `ready` / `not_ready` / `unknown` evidence,
  expose the all-required versus any-ready basis to Python and WASM, and make
  HF preflight reject host-language readiness reconstructions.
- Runtime-device route v2: preserve native and effective readiness as explicit
  `ready` / `not_ready` / `unknown` evidence states in the Rust-owned contract,
  keep execution gates fail-closed, and distinguish unknown-evidence failures
  across the Python and WASM clients.
- Geometry-health continuation gates: promotion chains now carry live
  distortion pressure, desire stability, and psi telemetry from each run card.
  Optional thresholds fail closed on missing evidence, stop unsafe selected
  tips, and remain sealed into executor generation-plan identity across CLI,
  detached launch, and Python APIs. Desire/psi-gated scale-up now provisions
  trainer telemetry automatically, removes conflicting trace-disable switches,
  and preflight-verifies the resulting command contract.
- Durable geometry telemetry receipts: executor postflight now verifies the
  emitted trainer trace, requires telemetry events and configured desire/psi
  aggregates, cross-checks chain-node metrics, and records trace/evidence
  digests. Missing evidence fails postflight, policy-limit evidence remains an
  auditable stop, and later trace mutation is rejected when state is loaded.
- Live trainer geometry guard: desire/psi continuation thresholds now flow into
  the Transformers callback, where running-mean desire stability and maximum
  psi can request a graceful early stop after a bounded observation warm-up and
  breach patience. Scale-up/preflight seal the guard command, traces retain its
  decisions, and postflight requires matching live guard frames.
- Geometry-guard horizon contract: guarded runs now prove that `max_steps` and
  `logging_steps` can emit enough telemetry to arm the callback. Scale-up
  automatically tightens sparse logging cadence, direct bridge use validates
  the horizon, and preflight fails closed when total steps are insufficient.
- Resume-aware geometry-guard horizon: exact checkpoint continuation now uses
  `trainer_state.json` `global_step` as the guarded segment's initial step and
  proves remaining steps and future log events rather than reusing the full
  historical horizon. Bridge launch, callback traces, scale-up artifacts, and
  execution preflight fail closed on a resume segment that cannot arm.
- Immutable resume trace segments: exact checkpoint continuation now writes a
  collision-safe `.resume-step-...attempt-N.jsonl` instead of truncating prior
  Trainer telemetry. Run cards seal parent/current digests and segment lineage;
  bridge preflight rejects a changed prior receipt, while adapter-chain and
  executor audits revalidate the sealed files and keep legacy cards readable.
- Cumulative trainer-trace lineage: rebuild and revalidate ordered trace
  segments from run cards or receipts, load rows with segment annotations, and
  summarize complete loss/eval/telemetry curves across exact resumes. Bridge
  run cards persist lineage reports and cumulative summaries; generation curves,
  milestone handoffs, artifact manifests, adapter chains, sweeps, and executor
  evidence now carry the verified lineage ID and active tip. Same-checkpoint
  retries remain valid but expose step-overlap/rewind warnings and counters.
- Live geometry-guard arming receipts: guard traces now distinguish warm-up
  from fully armed coverage per desire/psi axis and emit one arm transition.
  Adapter promotion, chain audit, and continuation postflight reject early
  unarmed exits unless a consistent guard-trigger receipt proves intervention;
  the shared verifier is also public through the model-neutral Python façade.
- Adapter generation-transition audit: promotion chains now expose explicit
  parent-to-child rows for depth/root/base continuity, parent fingerprints,
  changed weights, eval handoff and improvement, promotion revalidation, and
  isolated-probe process evidence. Scale-up commands and preflights retain the
  selected transition. The Pythia 70M sample records a real second generation
  plus a policy stop after its observed negative eval improvement.
- Executor transition provenance: continuation executor state, pending plans,
  attempts, recovery, and postflight reports retain the selected parent-child
  edge. Postflight now fails closed on missing or non-ready transitions and
  verifies parent/child identity, depth, parent fingerprint, and changed
  weights before recording a promoted generation. Read-only status and runtime
  lines expose transition evidence, fail health checks for explicitly non-ready
  evidence, and identify pre-transition states as legacy rather than breaking
  their observability.
- Wheel-native continuation runtime: scale-up recognizes recorded generic and
  legacy HF bridge scripts plus the installed `spiral-hf-finetune` command and
  rewrites them to the current interpreter's
  `python -m spiraltorch.hf_finetune_entrypoint`. Command artifacts retain the
  source prefix, preflight checks module importability, executor plan/attempt/
  status output records the selected runtime, and unknown custom launchers are
  left unchanged. Installed entrypoints also write the canonical module prefix
  into new run cards. The Pythia 70M sample now includes real depth-two through
  depth-four executor promotions, independent chain audits, and an idempotent
  depth-five plan from a module-native parent.
- Cryptographic continuation input gate: scale-up and executor commands now pin
  the expected parent adapter ID, lineage depth, and root ID; the FT bridge
  fingerprints local config/weights before model load and again after load,
  failing before dataset or Trainer work on a mismatch. Run cards, transitions,
  executor state/status, and public Python reports retain the observed contract.
  Recorded `launch_cwd` also makes relative model-config, corpus, validation,
  distortion, and checkpoint inputs portable across wheel-installed executor
  working directories. The Pythia 70M sample includes the real promoted fifth
  generation that passed both identity observations from a fresh wheel.
- Content-addressed FT input bundles: fingerprint ordered local model-config,
  train/validation, inference-distortion, and recursive resume-checkpoint
  inputs without binding their absolute locations. Scale-up pins the bundle as
  `--expected-training-input-id`; the bridge revalidates it before model load
  and after load but before dataset/Trainer work, while run cards, lineage
  transitions, executor state/status, and public Python reports retain the
  evidence. The Pythia 70M sample now includes a sixth promoted generation
  whose three-file bundle passed both observations from a fresh wheel.
- Exact dataset materialization identity: hash every selected train/eval text
  row in order after split, shuffle, validation fallback, and sample limits are
  applied. Canonical launch commands adopt
  `--expected-dataset-materialization-id`; replay, adapter lineage, promotion
  transitions, scale-up, and executor state fail closed when actual row bytes
  drift even if the Hub repository commit is unchanged. Public Python reports
  expose split row/byte digests without retaining corpus text.
- Exact tokenized Trainer-input identity: hash every post-grouping train/eval
  block, column, typed value, split boundary, and row order after the eval block
  cap is applied. Training launch commands adopt
  `--expected-tokenized-dataset-id`; replay, adapter lineage, promotion
  transitions, scale-up, and executor state fail before model preparation or
  Trainer construction when `input_ids`, masks, labels, or block boundaries
  drift despite unchanged raw rows and tokenizer references. New
  `--tokenize-only` performs this full audit without constructing Trainer and
  emits a canonical `--train` replay command carrying the adopted identity.
- Effective HF training-recipe identity: fingerprint instantiated
  `TrainingArguments` optimizer/scheduler, batch/seed/precision/dataloader
  controls, applied full-FT or LoRA trainability, model dtype, checkpoint-resume
  state, causal-LM collator, and loss guard after defaults resolve but before
  `Trainer` construction. `--training-recipe-only` adopts the path-independent
  ID without optimizing; canonical replays enforce
  `--expected-training-recipe-id`, while intentional scale-up strips the parent
  ID, records an audited reissue, and lets the child adopt its changed recipe.
- Composite HF fine-tune replay identity: bind adapter lineage, local or Hub
  source identity, exact materialized rows, exact tokenized blocks,
  model/tokenizer runtime, software/device execution, and effective recipe into
  one path-independent final Trainer-boundary ID. Adoption commands add
  `--expected-finetune-replay-id` alongside the layer-specific gates; scale-up
  strips and audits a composite reissue instead of inheriting the parent run.
- Generation-scoped replay lineage: adapter lineage and promotion-chain edges
  now validate the composite fine-tune replay report and final contract. Legacy
  nodes without composite evidence remain compatible, but descendants of an
  adopted node must publish a different verified ID; dropping or reusing the
  parent composite blocks continuation. Executor plan, attempt, postflight, and
  live-status artifacts retain both recipe and composite reissue contracts plus
  their source IDs without pinning those source IDs into the child command.
- Deterministic PEFT continuation recipes: runtime adapter configs now
  canonicalize unordered sets such as `target_modules` into sorted JSON lists
  before recipe hashing, preventing process hash randomization from producing a
  false recipe/composite drift during exact adapter replay.
- Audited dataset scale-up reissue: selection changes reissue raw-row and
  tokenized identities instead of incorrectly enforcing the parent's smaller
  materialization, while post-tokenization block-size/eval-block changes reissue
  only the tokenized layer. Command artifacts record every changed flag/value;
  preflight recomputes the exact source/target delta and rejects missing,
  partial, or falsified reissue declarations. Promotion transitions apply the
  same layer-specific boundary, while unchanged layers still require exact
  parent identity continuity.
- Python wheels now exclude `__pycache__`, `.pyc`, and `.pyo` files even when
  local build trees contain them, and CI inspects the archive before install.
- Content-addressed HF runtime inputs: fingerprint the effective base-model
  basis and tokenizer, pin remote config resolution to its observed Hub commit
  for tokenizer/model loading, and fail before model weights load when an
  expected bundle changes. Run cards adopt the first ready identity, canonical
  continuation commands pin it with `--expected-runtime-input-id`, and lineage,
  scale-up, executor, and status reports enforce parent-to-child continuity.
  The Pythia 70M sample now records a fresh-wheel depth-seven adoption and a
  depth-eight enforced promotion with matching pre/post-load identity evidence.
- PyPI propagation guard: keep polling after uploaded wheels appear until the
  project latest-version index also exposes the release, avoiding false-red
  publication runs during the short CDN propagation window.
- Release source contract: require every automatic release tag to equal the
  Python package version exactly, require manual recovery to build the named
  release tag rather than a moving branch, and use that same source for wheel
  construction, validation, provenance manifests, signing, and publication.
  Matrix build jobs now receive read-only repository permissions.
- Model-neutral HF artifact probe: add `hf_causal_lm_artifact_probe_report(...)`
  and `spiral-hf-artifact-probe` to reconstruct full models or PEFT adapters,
  run bounded generation, and archive device/token/timing/runtime evidence. A
  real Pythia 70M LoRA sample now covers non-GPT-2 train, promotion, reload, and
  MPS generation.
- Promotion-qualified artifact reload: Trainer outputs now retain their
  tokenizer, while `--adapter-promotion-gate` releases the trained model and
  accelerator cache, then requires a local-only fresh PEFT reload plus
  deterministic bounded generation. Sweep, run-card,
  promotion-chain, and scale-up artifacts preserve and revalidate the probe
  path, device, candidate identity, and generated-token evidence.
- Isolated artifact qualification: `spiral-hf-artifact-probe`, the importable
  subprocess probe API, and promotion-gated Trainer runs now reconstruct the
  saved artifact in a dedicated Python worker. Request JSON avoids repeating
  prompts in the worker argv, while PID, parent PID, exit code, timeout, and
  worker-module evidence are revalidated by promotion chains and retained by
  scale-up handoffs.
- Rust-owned token periodicity: promote the bounded periodic-suffix kernel into
  a content-addressed request/report contract with exact Rust recomputation
  validation, then expose the same structural token-ID evidence to Python and
  WASM without duplicating period search, tie-breaking, or ratio semantics.
  Unsafe integers, unbounded work, report tampering, and cross-client JSON
  drift fail closed; a positive suffix deliberately makes no semantic-quality,
  future-loop, or model-efficacy claim.

## 0.4.13

- HF PEFT runtime: add lazy `spiraltorch.hf_peft` helpers plus
  `prepare_hf_finetune_model(...)` for model-family-aware LoRA target
  resolution, parameter-freeze audits, gradient checkpointing, and adapter
  attachment without making PEFT an eager import dependency.
- HF adapter lifecycle: detect local adapter-only artifacts, reconstruct their
  base model/tokenizer/PEFT stack through `load_hf_causal_lm_artifact(...)`,
  expose compact load provenance to local trace, Z-Space inference/generation,
  and checkpoint audit, and add `spiral-hf-adapter-export` for atomic safe-merge
  export to a standalone full model.
- HF adapter continuation: let `spiral-hf-finetune` consume local or declared
  remote PEFT artifacts as trainable inputs, reuse their active adapter without
  double attachment, and preserve artifact/base/tokenizer/runtime-config
  provenance in the run card and model-profile surfaces.
- HF adapter lineage and promotion: fingerprint adapter config/weight content,
  write parent/root/run-card provenance after successful LoRA saves, expose
  `spiral-hf-adapter-lineage` / `spiral-hf-adapter-promote`, and optionally fail
  FT runs unless weights changed and before/after eval stays within a configured
  loss-regression bound.
- Promotion-aware HF sweeps: forward LoRA artifact/mode/promotion policy through
  every bridge command, retain blocked candidates in comparison evidence, and
  restrict selection, resume reuse, and scale-up command generation to adapters
  whose promotion gate is ready.
- Adapter-continuing HF scale-up: resolve promotion-ready sweep winners as the
  parent PEFT artifact by default, preserve lineage provenance through command
  replay, expose `auto` / `replay` / `continue` policy, and preflight local
  adapter weights plus lineage/promotion fingerprint and depth consistency.
- Multi-generation adapter chains: add `spiral-hf-adapter-chain` plus importable
  DAG reports that revalidate fingerprints, parent/root/depth continuity,
  promotion gates, run-card digests, forks, rejected generations, and a unique
  continuation tip. FT run cards now retain their exact launch command, and
  `spiral-hf-scale-up` accepts a ready chain report directly for the next depth.
- Evidence-driven adapter continuation: add opt-in maximum-depth, target-loss,
  and minimum-improvement/patience policies to promotion chains. Decisions are
  separately inspectable and persistable, missing eval evidence fails closed,
  and scale-up refuses to emit another generation after a policy stop.
- Resumable adapter executor: add `spiral-hf-adapter-executor` and an importable
  state machine that closes audit, policy, scale-up, preflight, execution, and
  live postflight promotion verification into one atomic artifact. Successful,
  failed, interrupted, and resumed generations retain command and lineage
  evidence, while per-invocation generation limits prevent accidental runaway.
- Executor observability: persist a unique owner-only combined subprocess log
  plus PID, hostname, and working-directory provenance for every real
  generation, and add `spiral-hf-adapter-executor-status` for read-only local
  liveness, artifact, and state-age checks. Quiet terminal mode keeps the
  durable log, while remote
  and legacy process identity remains explicitly unverified; recorded live or
  remote child processes and a per-output-root single-writer lock prevent
  duplicate FT launches.
- Executor stop control: add invocation-scoped, owner-only stop requests plus
  `spiral-hf-adapter-executor-stop`. The executor that owns the subprocess
  cooperatively terminates its isolated process group without signalling an
  unverified external PID, records in-flight work as cancelled, preserves
  completed promotion at generation boundaries, and fails closed when
  cancellation leaves partial output. Status reports expose healthy `stopping`
  transitions and durable request evidence.
- Detached executor lifecycle: let `spiral-hf-adapter-executor --run --detach`
  launch an isolated background executor, prove handoff through a new
  invocation plus matching single-writer-lock ownership, and retain owner-only
  launcher logs and durable launch history. Duplicate starts fail closed on
  unverified ownership, PID reuse alone does not block recovery, and
  `spiral-hf-adapter-executor-launch-status` combines launcher and executor
  health without mutating either artifact.
- Audited executor recovery: add
  `spiral-hf-adapter-executor-quarantine` plus importable plan/execute helpers
  for failed, cancelled, and postflight-failed outputs. Recovery CAS-checks the
  attempt ID, acquires the executor lock, atomically moves data into a sibling
  quarantine outside that executor root's chain discovery, rejects special
  filesystem entries, persists and revalidates a tree-metadata digest plus
  idempotent resolution history, blocks executor re-entry while an intent is
  unfinished or inconsistent, and returns status to a healthy
  `output_quarantined` / `resume_executor` handoff.
- Interrupted executor recovery: the same quarantine flow can now claim a
  stale `running` subprocess only after proving both its local leader PID and
  isolated POSIX process group are absent. The proof is rechecked under lock,
  persisted through intent/resolution history, exposed in live status, and
  remains fail-closed for remote, custom, live, or process-scope-unverified
  attempts.
- Durable executor resume: add `spiral-hf-adapter-executor-resume` and
  importable plan/execute helpers that replay the exact argv and working
  directory retained by detached launch history. New launches persist a
  SHA-256 replay contract binding argv, output root, executor state, and cwd;
  resume CAS-checks its source launch under the launch lock, requires a healthy
  terminal executor whose durable action is `resume_executor`, and rejects
  modified, stale, live, locked, policy-stopped, or cwd-missing requests.
- Bounded executor supervision: add
  `spiral-hf-adapter-executor-supervise` plus importable decision and execution
  helpers that wait across detached invocations and automatically replay only
  the exact `max_generations_per_invocation_reached` boundary. Resume budgets,
  timeout, a stale-reapable single-owner lock, atomic transition history, and
  launcher/executor handoff identity checks keep unattended continuation
  bounded; operator stop, policy stop, recovery, failed launch, remote owner,
  and unhealthy artifacts remain explicit terminal or manual boundaries.
- Detached supervisor control: extend the supervisor CLI with `--detach`, a
  durable launch history, PID-plus-lock handoff verification, idempotent
  duplicate launch handling, and separate launch/runtime status commands. A
  run-targeted cooperative stop artifact lets operators stop the controller
  without signalling a PID or terminating the independently owned executor;
  stale requests cannot cross into a restarted supervisor run.
- Integrated executor runtime control: add one read-only report over executor,
  launcher, supervision, supervisor, and detached-supervisor launch state with
  cross-layer path identity checks. Running
  `spiral-hf-adapter-executor-runtime --reconcile` idempotently starts an
  unmanaged controller, while any prior stop, timeout, interruption, or
  resume-budget boundary requires the explicit `--restart-supervisor` opt-in
  before a new bounded run can begin.
- Self-contained HF wheel CLIs: package every direct and transitive Python
  payload behind the installed `spiral-hf-*` and inference-distortion commands,
  validate that manifest before PyPI publication, and execute all 35 console
  entrypoints in the installed-wheel CI smoke. Generic run status now accepts
  the documented `--run-dir` form, while milestone capture spawns packaged
  sibling commands instead of repository-relative scripts. Adapter continuation
  also accepts an audited lineage-depth-zero seed without a promotion report and
  injects the promotion gate into required child scale-up commands.
- Release payload gate: reuse the manifest-backed wheel validator in both PyPI
  upload workflows and smoke every installed HF/Z-Space console command across
  the Linux, macOS, and Windows release matrix before publication.
- Trainer resume audit: add `hf_finetune_checkpoint_resume_report(...)` and
  compact lines for optimizer/scheduler/RNG state availability, saved versus
  requested step horizons, and the exhausted-scheduler case where adapter
  weights-only warm start is safer than extending exact Trainer resume.
- Transformers compatibility: apply the generation `batch_size` compatibility
  shim through nested PEFT base models so adapter-backed generation-control
  sweeps follow the same path as full models.
- Generic HF bridge: add `--finetune-mode full|lora`, LoRA rank/alpha/dropout/
  target/module-save controls, adapter-aware profile launch preflight, and run
  card evidence for matched modules, trainable ratio, artifact kind, and saved
  adapter files. Built-in Pythia, GPT-2, Qwen2, and SmolLM2 LoRA profiles make
  local adapter smoke runs config-driven rather than script-specific.
- Packaging/preflight: add `hf-peft-finetune` as the adapter-training contract
  that combines PEFT with datasets, pyarrow, tqdm, and Trainer dependencies;
  keep `hf-peft` as the narrower adapter load/attach surface.
- Python API: add `spiraltorch.hf_ft` plus top-level
  `hf_gpt2_finetune_preflight_report(...)`,
  `hf_gpt2_finetune_rust_dependency_report(...)`,
  `hf_gpt2_finetune_zspace_probe(...)`, and
  `write_hf_gpt2_finetune_run_card(...)` helpers for local GPT-2-scale
  fine-tuning handoffs.
- Examples: add `examples/hf_gpt2_finetune_bridge.py`, a local
  `AutoModelForCausalLM` / `Trainer` bridge that records the `hf-gpt2-ft`
  dependency contract, SpiralTorch WGPU/CPU runtime readiness, optional
  Z-Space token probe metrics, and a JSON run card before long FT runs.
- Trainer trace: add HF Trainer callback helpers that write SpiralTorch JSONL
  rows for train/log/evaluate/save/end events and summarize loss/eval-loss
  telemetry back into the GPT-2 FT run card.
- Local corpus: let `examples/hf_gpt2_finetune_bridge.py` train from repeated
  `--train-file` / `--validation-file` inputs via the Hugging Face
  `text`/`json`/`csv` dataset builders, with lightweight file manifests and
  fingerprints written into the run card.
- Corpus scan: add `hf_gpt2_finetune_corpus_scan_report(...)` and
  `--corpus-scan` so large local GPT-2 FT runs can record streamed line/byte,
  empty-line, sample-text, and rough token-shape evidence before Trainer work.
- FT runtime hardening: make `--allow-remote` temporarily override local
  Hugging Face offline environment flags, record model-load/train failures into
  run cards, and filter `TrainingArguments` kwargs against the installed
  Transformers signature for 4.x/5.x compatibility.
- Dataset fit: add `hf_gpt2_finetune_dataset_fit_report(...)` and run-card
  `dataset_fit_report` so tokenized train/eval block counts, empty eval splits,
  and non-trainable block-size/data combinations are explicit before Trainer
  work proceeds.
- Generation samples: add `hf_gpt2_finetune_generation_report(...)` plus
  `--generation-prompt` / `--generation-max-new-tokens` so local GPT-2 FT run
  cards can compare before/after generated text, continuation text, token
  deltas, and hashes beside numeric Trainer telemetry.
- Eval reports: add `hf_gpt2_finetune_eval_report(...)`,
  `--eval-before-train`, and final run-card eval reports so local GPT-2 FT runs
  can compare eval loss/perplexity before and after training.
- Run-card comparison: add `load_hf_gpt2_finetune_run_card(...)`,
  `summarize_hf_gpt2_finetune_run_card(...)`, and
  `compare_hf_gpt2_finetune_run_cards(...)` so multiple local FT runs can be
  ranked by eval deltas, generation-sample changes, and trainer telemetry.
- FT sweep runner: add `examples/hf_gpt2_finetune_sweep.py` to execute local
  GPT-2 bridge grids across block size, learning rate, step budget, and seed,
  carrying corpus scans, generation/eval reports, Z-Space probes, WGPU gates,
  and run-card comparisons into `sweep-plan.json` / `sweep-report.json`.
- Sweep summaries: add `load_hf_gpt2_finetune_sweep_report(...)`,
  `summarize_hf_gpt2_finetune_sweep_report(...)`, and
  `summarize_hf_gpt2_finetune_sweep_report_lines(...)`; sweep reports now
  embed a compact status/top-run/scale-up-candidate summary.
- Sweep resume: add `--resume-existing` / `--force` to
  `examples/hf_gpt2_finetune_sweep.py` so interrupted local GPT-2 FT sweeps can
  reuse successful run cards, run only missing/failed rows, and still compare
  reused plus newly completed runs in one report.
- FT run-card hardening: keep Z-Space probes aligned with the current
  `OpenCartesianTopos` constructor and native Tensor `.tolist()` export, and
  make generation samples tolerate patched Hugging Face
  `_prepare_special_tokens(..., batch_size=...)` call sites without falling
  back to manual forward generation.
- FT eval controls: add `--max-eval-blocks`,
  `--eval-after-train-policy skip-if-final-step-eval`,
  `--dataloader-pin-memory auto|true|false`, `--dataloader-num-workers`, and
  `--eval-accumulation-steps` to make longer local GPT-2 FT runs easier to
  resume, audit, and keep responsive on MPS/CPU machines; sweep summaries use
  the final trainer-trace eval loss as the effective after-train loss when the
  duplicate final eval pass is intentionally skipped.
- FT trace telemetry: trainer trace summaries now include wall-clock duration,
  log-interval step/sec statistics, eval-loss series points, and eval-runtime
  stats so long local GPT-2 runs can expose throughput wobble beside loss
  improvements; sweep top-run summaries surface the same throughput/eval-series
  fields next to eval deltas.
- FT generation sample: add a sanitized local GPT-2 long-run sample artifact
  showing a fixed prompt shift from generic Torch/Tor wording before training
  toward SpiralTorch runtime / Python bindings wording after 640/1280/2560
  steps, with eval-loss and throughput evidence beside the text.
- HF generation control: add `spiraltorch.hf_generation` with
  `ZSpaceRepressionLogitsProcessor` and bridge/sweep
  `--generation-zspace-softmax` flags so local GPT-2 samples can apply a
  repetition-repression field before Z-Space entropy-temperature softmax and
  record bounded `generation_control` telemetry in run cards; run-card and
  sweep summaries surface top-token-change, entropy, temperature, and backend
  fields, and include a sanitized 2560-step GPT-2 generation-control sample
  artifact.
- HF generation sweep: add `examples/hf_gpt2_zspace_generation_control_sweep.py`
  for generation-only Z-Space/repression grids against an existing
  `AutoModelForCausalLM`, with generated text, loopiness metrics, and bounded
  control telemetry emitted without running Trainer or loading datasets; include
  a compact local GPT-2 2560-step grid sample showing softmax-only versus
  repression-driven loop relaxation, plus Python helpers to load and summarize
  those sweep artifacts with recommended processor kwargs plus bridge/sweep CLI
  arguments for the next decode run.
- Documentation: clarify the hard dependency boundary for larger local GPT-2
  FT runs: Rust keeps tensor/nn/text/logic/frac/rl/WGPU surfaces in the wheel,
  while Python explicitly brings Transformers, Torch, datasets, pyarrow,
  accelerate, safetensors, PEFT, and evaluation packages.

## 0.4.12

- Packaging: add Hugging Face / PyTorch optional dependency extras for local
  fine-tuning handoffs: `hf-runtime`, `hf-finetune`, `hf-peft`,
  `hf-gpt2-ft`, and `hf-trl-sft`.
- Runtime preflight: add `hf-gpt2-ft` and `hf-trl-sft` import presets so
  local GPT-2-scale FT runs can require `torch`, `transformers`,
  `tokenizers`, `datasets`, `accelerate`, `safetensors`, `pyarrow`, and
  related adapter/evaluation modules before a long run starts.

## 0.4.11

- Python API: expose runtime import preflight helpers directly from
  `spiraltorch`, including `runtime_import_preflight_report(...)`,
  `runtime_import_preflight_summary_lines(...)`, and
  `write_runtime_import_preflight_report(...)`, so fine-tune and interop
  notebooks can validate optional `torch` / `transformers` / `tokenizers`
  dependencies without importing the lower-level helper module first.
- Documentation: refresh the pip-facing README path around WGPU-first wheels,
  `SpiralSession`, Transformers co-import evidence, tokenizerless byte-LM
  diagnostics, and reload-pair/sweep runtime contracts.

## 0.4.10

- Packaging: pin the canonical root license and wheel license payload to LF
  line endings so Windows-built wheels embed the exact AGPL bytes checked by
  the release license report.

## 0.4.9

- Packaging: include the canonical AGPL license payload in wheels via
  `project.license-files` and require `maturin>=1.9` for PEP 639 support.
- Release: bump Python binding metadata to 0.4.9 after the unsigned 0.4.8
  recovery path exposed missing wheel license payloads.

## 0.4.7

- `nn`: add training-mode handling, norm-state propagation, and gradient-clipping support in module training workflows.
- `spiralk`: re-export `MaxwellFingerprint`, `MeaningGate`, `SequentialZ`, `MaxwellPulse`, `MaxwellProjector`, and the expectation helpers (`required_blocks`, `expected_z_curve`, `polarisation_slope`) at the top level so `import spiraltorch as st` quickstarts work as documented.
- Wheels CI: add Maxwell quickstart coverage in smoke tests and remove brittle trace/live-server checks from the cross-platform `Wheels` workflow.

## 0.4.6

- Wheels CI: replace the deprecated `--universal2` flag with `--target universal2-apple-darwin` (matches current maturin) on macOS, and switch Linux builds to `--compatibility manylinux2014 --zig` (with `maturin[zig]`) for more reliable cross-compilation. Applied to both `release_wheels.yml` and `wheels.yml`. No API changes.

## 0.4.5

- Wheels CI: install macOS cross-compilation targets (`aarch64-apple-darwin`, `x86_64-apple-darwin`) before building universal2 wheels — the prior pipeline assumed the targets were already present and failed on fresh runners. Mirrored in both `wheels.yml` and `release_wheels.yml`. No API changes.

## 0.4.4

- Wheels CI: consolidate the macOS matrix to a single `macos-latest` / macosx14 / universal2 wheel (covering arm64 + x86_64), drop the separate `macos-15-intel` and macosx11-arm64 jobs, and thread a `universal2` flag through the matrix. Linux (ubuntu-22.04) and Windows (windows-2022) entries unchanged. README install instructions updated to match the new wheel matrix. No API changes.

## 0.4.3

- _No source changes._ Version metadata + README pin bump only; re-publish of 0.4.2 to align wheel artifacts with the tagged version.

## 0.4.2

- _No source changes._ Version metadata + README pin bump only.

## 0.4.1

- Model zoo: add runnable Python baselines for `vision_conv_pool_classification.py` and `zspace_vae_reconstruction.py`.
- `nn`: expose `MellinBasis` + `ZSpaceVae` for the Coherence VAE reconstruction loop.

## 0.4.0

- DesirePipeline: surface `indices`/`probabilities`/`logit_offsets` in `step(...)` so callers can apply desire feedback during sampling.
- Model zoo: new attentionless character LLM baseline (`llm_char_wave_rnn_mixer.py`) built from `WaveRnn` + `ZSpaceMixer` + `WaveGate`.
- `nn`: expose `WaveGate`, `WaveRnn`, `ZSpaceMixer`, and `FeatureReorder2d` in the Python bindings.
- Dev: when running from a source checkout, auto-load the freshest native extension from `target/` after `cargo build -p spiraltorch-py`.
- Telemetry: add `trainer_events_to_atlas_route(...)` helpers and export them from `spiraltorch`.

## 0.3.9

- WGPU: remove unsupported WGSL `enable ...;` directives and harden compute-pipeline creation against validation panics.
- SpiralK: add `SpiralKContext.eval_with_trace(...)` and `RankPlan.rewrite_with_spiralk_explain(...)` for notebook-friendly explainability.
- Add `write_kdsl_trace_html(...)` / `write_kdsl_trace_jsonl(...)` + demo viewer.

## 0.3.8

- Fix `serve_zspace_trace(...)` live viewer (no PyO3 cross-thread `PluginQueue` panic).
- Fix HTML viewers (`write_zspace_trace_html`, live viewer) f-string escaping for JS template literals.
- Add wheel smoke coverage for trace viewers.

## 0.3.7

- Stream Z-space trace events into Python (payload + timestamp on `spiraltorch.plugin` custom events).
- Add `ZSpaceCoherenceSequencer.install_trace_recorder(...)` + `ZSpaceTraceRecorder` bindings.
- Add `write_zspace_trace_html(...)` / `serve_zspace_trace(...)` for notebook-friendly visualization (HTML + live SSE viewer).
- Add `zspace_trace_to_atlas_route(...)` to merge traces into `telemetry.AtlasRoute`.

## 0.3.6

- Route `nn.LayerNorm` forward through the tensor-layer `layer_norm` op (WGPU kernel available when the backend is enabled).
- Expose `Tensor.layer_norm_affine` / `Tensor.layer_norm_affine_add` for direct call sites in notebooks.
- Build `wgpu` with native backends enabled (Metal/Vulkan/DX12) so GPU adapter discovery works in release wheels.

## 0.3.5

- Add ops sugar (`ops.signature`, flexible `ops.register`) and allow variadic inputs for Python-registered operators.
- Add `ops.describe` plus varargs support for `ops.execute`.
- Add `plugin.record(...)` JSONL recorder plus queue helpers for notebook-friendly observability.
- Expand `nn` bindings with additional losses (HyperbolicCrossEntropy/CrossEntropy, Focal, Contrastive, Triplet) and broader `ModuleTrainer` coverage.
- Make `nn.save_json/load_json` accept state dicts and return them when called with `None` (plus bincode equivalents).
- Add `nn.save/nn.load` helpers with auto format detection and manifest generation.
- Allow `nn.Sequential.add` to accept NonLiner/Scaler/Dropout/Pool2d/ZPooling/ZConv/ZConv6DA layers (NCHW for 2d ops, NCDHW for ZConv6DA).
- Strengthen unittest smoke coverage for ops/plugin/serialization.

## 0.3.4

- Add `spiraltorch.ops` to register custom operators in Python and run them via the Rust registry.
- Upgrade `spiraltorch.plugin` with queue/listen helpers plus batch subscribe/unsubscribe.
- Add `spiraltorch.nn.save_json/load_json` (+ bincode) for module snapshots.
- Start the model zoo with Python + Rust MLP regression examples.
- Route core tensor ops (`add`, `matmul`, `row_softmax`, …) into plugin events via the new `st-tensor` observer hook.
- Expose `st_nn::ModuleTrainer` as `spiraltorch.nn.ModuleTrainer` with `RoundtableConfig`, `RoundtableSchedule`, and `EpochStats`.
