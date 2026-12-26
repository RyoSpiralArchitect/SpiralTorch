# SpiralTorch Python bindings

**A Rust-first learning stack, with a Python door into Z-space.**

Native tensors, autograd, neural modules, geometry, and runtime contracts live
in Rust. Python connects them to experiments and other ML libraries without
making NumPy, PyTorch, Transformers, or provider SDKs mandatory dependencies.

## Install

```bash
python -m pip install -U spiraltorch
```

Source package version: **Version 0.4.33**. Wheels target CPython 3.8+, Linux x86_64,
Windows x86_64, and macOS 14+ universal2. The default wheel includes WGPU with
CPU fallback; a compatible GPU and the appropriate execution route are still
required for GPU use.
Source metadata does not confirm publication; check the
[PyPI release history](https://pypi.org/project/spiraltorch/#history) for available
versions before using APIs introduced after your installed version.

Source version metadata does not prove publication; check the
[PyPI release history](https://pypi.org/project/spiraltorch/#history) for available
wheels. This source tree can be ahead of PyPI. The documentation links below follow
main and identify source-only paths where applicable. Check the
[package changelog](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/bindings/st-py/CHANGELOG.md)
and your installed version before using a new API.

## First Model

```python
import spiraltorch as st
from spiraltorch.nn import Linear, Sequential

print("CPU:", st.describe_device("cpu")["backend"])
model = Sequential()
model.add(Linear(2, 2, name="head"))
print(model(st.Tensor(1, 2, [0.25, 0.75])).tolist())
```

## Native Gradients

Differentiate a squared norm with Rust-owned autograd, without NumPy or PyTorch:

```python
import spiraltorch as st

x = st.AutogradTensor.variable(st.Tensor(1, 2, [1.0, -2.0]))
x.hadamard(x).sum().backward()
assert x.grad().tolist() == [[2.0, -4.0]]
print(x.grad().tolist())
```

This uses host tensors. Continue with [learning recipes](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/python/recipes.md),
[geometric learning](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/geometric_learning_bridge.md),
or [direct Rust use](https://github.com/RyoSpiralArchitect/SpiralTorch#native-autograd-two-ways).

## Find Your Entry Point

| Surface | Purpose |
| --- | --- |
| `Tensor`, `AutogradTensor` | Native tensors and Rust-owned reverse-mode differentiation |
| `nn`, `optim`, `SpiralSession` | Modules, training, optimization, and runtime planning |
| `nn.ByteDecoderPlan`, `nn.ByteDecoderGeometryPlan` | Explicit resident byte-LM learning, geometry mixtures, and model checkpoints |
| `nn.ByteCorpusStudy` | Shared Rust/WASM paired studies, geometry controls, and request-bound pause/resume |
| `SafeTensorArchive`, `NdTensor` | Native bounded checkpoint-tensor loading without Python safetensors |
| `NativeCausalLm`, `NativeCausalLmTrainer`, `NativeCausalLmGenerator` | Supported GPT-2 CPU inference, attached-geometry learning, and resumable generation |
| `NativeGeometryRuntime`, `NativeGeometryAdamW` | Rust-owned geometry evaluation, gradients, and optimizer state |
| `ecosystem` | Explicit tensor exchange with other ML libraries |
| `ApiLLMZSpaceRuntime` | Connect hosted-model responses to Z-space runtime traces |
| `runtime_import_preflight_report` | Check optional HF/Torch/PEFT dependencies before a larger run |

- [Getting started](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/getting-started.md): tensors, models, and learning loops.
- [Python recipes](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/python/recipes.md): sessions, trainers, geometry, API inference, and ecosystem bridges.
- [Capability reference](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/python/capabilities.md): runtime contracts, numerical APIs, optional surfaces, and source-only additions.
- [Model zoo](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/models/README.md): runnable language-model and other learning examples.
- [Resident NN training](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/resident_nn_training.md): explicit GPU-resident execution and weight handoff.
- [Geometric byte language models](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/python/byte-language-models.md): Rust-owned QKV learning, four metrics, query routing, and exact model resume.
- [Paired byte-corpus studies](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/python/byte-corpus-studies.md): the shared experiment runner and geometry-control preparation, available from 0.4.31.
- [DLPack interoperability](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/dlpack_interop.md): ownership and copy policies for tensor exchange.

## Hosted Model Traces

On this source branch, `api_llm_usage_from_response(reply, derive_total=False)`
keeps reported zeroes and omits missing counters. A runtime trace can infer the
total from **both** components when no separate cache usage is present. Estimates
in telemetry are not costs: if a trace lacks a complete total, the run total is
`None`. Per-counter summaries still show how many observations were available.
Matrix report labels are for display only; files in one directory count separately.
New JSONL events use `spiraltorch.api_llm_trace.v2`. The loader preserves v1
payloads, but summaries exclude ambiguous v1 totals equal to a partial sum,
including a lone zero: older writers also emitted those for missing usage.

## Native Language Models

The 0.4.33 source exposes `NativeCausalLm`, `NativeCausalLmTrainer` and
`NativeCausalLmGenerator` for supported GPT-2 CPU execution, geometry-only
learning, corpus evaluation and generation without Torch or NumPy. Base weights
remain frozen. The importer is not an arbitrary HF architecture loader or PEFT
executor, and this CPU path is separate from resident WGPU byte-LM training.
For a development build with prefix transport on the final MLP, see the
[position-to-token margin probe](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/bindings/st-py/examples/native_prefix_margin_signal.md).
It reads the actual gate input and vocabulary gradient without updating either.
To learn how quickly past features fade, see the development build's
[damped prefix transport example](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/bindings/st-wasm/tests/native_causal_lm.md#learnable-damped-prefix-transport).
Python and WASM use the same Rust operation. Set `"learnable_retention": false`
to hold only the decay rate fixed while the channel gate and bias keep learning.
The source build also supports a [query-conditioned history read](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/python/keyed-prefix-transport.md)
with the same trainable weights and a larger, bounded streaming cache.
The [GPT-2 comparison](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/benchmarks/damped-prefix-retention/RESULTS.md)
shows what changed in the loss and what did not change in the answers.
Use `model.score_token_menu(prompt_ids, sorted_ids, gold_index=i)` to
measure whether the model favors the right candidate or just the set
as a whole, without copying the full vocabulary. See the
[fixed-distance learning example](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/benchmarks/damped-prefix-retention/objective/README.md).
In a development build, compare two gradients at the same weights with
`model.geometry_unit_pair_alignment(left, right)`, or apply just their
uncancelled motion with `model.step_geometry_unit_pair(left, right, member_l2)`.
The [paired-gradient example](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/benchmarks/damped-prefix-retention/objective/cue-directions/README.md)
shows both calls and what their measurements mean.
For a fixed choice such as two verb forms, the development API can update
geometry while protecting their combined probability. See [declared-set training](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/bindings/st-py/examples/declared_set_geometry.md).
For the source-only native decoder, see how to [freeze one LoRA and train
geometry at another layer](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/bindings/st-wasm/tests/native_causal_lm.md#keep-lora-fixed-across-geometry-placements).
See the [native/HF execution boundary](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/python/native-hf-boundary.md)
for supported configurations, native learning/generation recipes and remaining
foreign-model dependencies. These newer APIs are not in the immutable 0.4.32
wheels; check the installed version and publication history above.

Supported affine, WaveGate, elliptic, Topos and fractional geometry recipes can
also execute and learn directly through `NativeGeometryRuntime`, without Torch,
Transformers or NumPy. See
[native geometry training](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/python/native-geometry-runtime.md)
for saved-state reuse, Rust-owned updates and the still-optional HF boundary.

For a source-only example of training against two contrasting prefixes, see
[paired verb margins](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/benchmarks/results/2026-11-23-native-wave-agreement/matched-rival/placement-transfer/prefix-transport/paired-gap/weakest-lane/RESULTS.md#api-and-verification).

## Optional HF Integration

Use the optional HF clients when execution should remain in Transformers/Torch.
They are explicit interoperability paths, not hidden fallbacks for unsupported
native models:

```bash
python -m pip install 'spiraltorch[hf-runtime]'
```

Optional runtime packages do not download a model or start training. See the
[HF optimizer study](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/hf_zspace_optimizer_ablation.md)
for matched experiments, supported routes, and limitations. Geometric
interventions and conventional backend speed are separate evaluation questions.

## Build, Test, and Release

Use the [wheel build and validation guide](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/python/build-and-validation.md)
for source builds, an explicit CPU-only feature set, and smoke commands.
The [release runbook](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/ops/release.md)
keeps immutable tags, signed wheels, and verified PyPI publication together.

[Full documentation](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/README.md) ·
[Z-space introduction](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/docs/zspace_intro.md) ·
[GNU AGPL-3.0-or-later](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/main/LICENSE%20.txt)
