# Getting Started with SpiralTorch

Welcome to SpiralTorch! This guide will help you get up and running with SpiralTorch, whether you're coming from PyTorch, JAX, TensorFlow, or starting fresh with deep learning.

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Core Concepts](#core-concepts)
4. [Your First Model](#your-first-model)
5. [Training Basics](#training-basics)
6. [Z-Space Introduction](#z-space-introduction)
7. [Next Steps](#next-steps)

## Installation

### From PyPI (Recommended for Python Users)

```bash
pip install -U spiraltorch
```

The wheel is pre-built with `abi3` compatibility, supporting Python >= 3.8.

### From Source (For Rust Development)

Prerequisites:
- Rust stable (`rustup`)
- Cargo
- macOS: Xcode Command Line Tools / Linux: build-essentials
- Protobuf compiler (`protoc`) if you run the full workspace test surface, including examples

```bash
# Clone the repository
git clone https://github.com/RyoSpiralArchitect/SpiralTorch
cd SpiralTorch

# Build the workspace
cargo build --workspace --release

# Run tests
cargo test --workspace
```

### Building Python Wheel from Source

```bash
# Default binding build (WGPU-first; CPU fallback remains available)
maturin build -m bindings/st-py/Cargo.toml --release --locked

# Release-equivalent (matches PyPI wheels: default WGPU route + logic/kdsl)
maturin build -m bindings/st-py/Cargo.toml --release --locked --features logic,kdsl

# CPU-only (drop the default WGPU route but keep the standard Python surface)
maturin build -m bindings/st-py/Cargo.toml --release --locked --no-default-features --features python-default,cpu

# Install the wheel
pip install --force-reinstall --no-cache-dir target/wheels/spiraltorch-*.whl
```

## Quick Start

### Python: Your First Tensor

```python
import spiraltorch as st

# Create a tensor
x = st.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(f"Shape: {x.shape()}")
print(f"Data: {x.tolist()}")

# Basic operations
y = x.scale(2.0)  # Multiply by scalar
z = x.hadamard(x)  # Element-wise multiplication

# Label your dimensions for clarity
labeled = st.tensor(
    [[0.2, 0.8], [0.4, 0.6]],
    axes=[st.Axis("batch", 2), st.Axis("feature", 2)],
)
print(f"Axis names: {labeled.axis_names()}")
```

### Python: Hosted/API LLM into Z-space

When a hosted model is doing the language inference, SpiralTorch can still own
the runtime trace.  Pass an OpenAI-compatible response mapping, or wrap any API
client callable, and `ApiLLMZSpaceRuntime` converts text, token usage, latency,
and probability-like fields into a `ZSpacePartialBundle` plus posterior
confidence.

`ApiLLMZSpaceRuntime` uses `len(z_state)` as the default gradient width. If you
attach a prebuilt Topos, WASM, or geometry partial, give its builder the same
`gradient_dim` (or configure that width on the runtime); Rust rejects ragged
active gradients unless `gradient_alignment="pad_zero"` is explicitly selected.

```python
import spiraltorch as st

runtime = st.ApiLLMZSpaceRuntime([0.12, -0.04, 0.33, -0.11], create_session=False)

def api(prompt: str):
    return {
        "model": "api-model-demo",
        "choices": [{"message": {"content": "Z-space heard you."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9},
    }

trace = runtime.call(api, "route this through Z-space")
print(trace.as_dict()["inference"]["confidence"])

runtime.write_jsonl("api_llm_trace.jsonl")
summary = st.summarize_api_llm_trace_events("api_llm_trace.jsonl")
print(summary["usage"]["total_tokens"])

comparison = st.compare_api_llm_trace_runs({"current": "api_llm_trace.jsonl"})
print(comparison["winners"]["best_score"])
```

For a small multi-prompt run, keep one runtime route and persist the whole
suite as JSONL:

```python
suite = st.run_api_llm_prompt_suite(
    ["route as bipolar geometry", "name one trace signal"],
    api,
    z_state=[0.12, -0.04, 0.33, -0.11],
    provider="demo",
    model="api-model-demo",
    create_session=False,
    jsonl_out="api_llm_suite.jsonl",
)
print(suite["summary"]["count"])
```

To compare several provider routes on the same prompts, pass a label-to-callable
mapping and a JSONL output directory:

```python
matrix = st.run_api_llm_prompt_suite_matrix(
    ["route as bipolar geometry", "name one trace signal"],
    {"demo-a": api, "demo-b": api},
    z_state=[0.12, -0.04, 0.33, -0.11],
    providers={"demo-a": "openai", "demo-b": "anthropic"},
    request_kwargs={
        "demo-a": {"max_output_tokens": 64},
        "demo-b": {"max_tokens": 96, "extra_body": {"output_config": {"effort": "low"}}},
    },
    create_session=False,
    jsonl_dir="api_llm_matrix",
)
print(matrix["comparison"]["winners"]["best_score"])
print(matrix["comparison"]["winners"]["highest_efficiency"])
print(matrix["comparison"]["winners"]["highest_text_quality"])
print(matrix["comparison"]["selection_profiles"]["grounded"]["label"])
print(matrix["comparison"]["near_best"])
print(matrix["comparison"]["runs"][0]["quality_score"])
print(matrix["comparison"]["runs"][0]["text_quality_score"])
print(matrix["comparison"]["runs"][0]["refusal_rate"])
```

For a live provider sweep, set `OPENAI_API_KEY` and/or `ANTHROPIC_API_KEY`, then
run:

```bash
PYTHONPATH=bindings/st-py python3 \
  bindings/st-py/examples/api_llm_live_provider_matrix.py \
  --prompt-limit 12 --repeat 3 --near-best-tolerance 0.02 \
  --out-dir /tmp/spiraltorch-live-matrix
```

Claude 5/Opus 4.8 adaptive-thinking routes share `max_tokens` between thinking
and visible output, so raise `--anthropic-max-tokens` if completion rates fall
or empty-text rows appear on high-effort routes. The written `report.json`
includes route settings plus `selection_profiles` for balanced, quality,
grounded, efficiency, and latency-sensitive routing.

To compare several token-budget settings in one run, use the sweep wrapper:

```bash
PYTHONPATH=bindings/st-py python3 \
  bindings/st-py/examples/api_llm_live_provider_matrix_sweep.py \
  --prompt-limit 12 --repeat 3 --budget-pairs 192:768,256:1024 \
  --resume-existing --out-dir /tmp/spiraltorch-live-matrix-sweep
```

After several live sweeps, compare the resulting reports to check whether the
same profile winners stay stable:

```python
reports = st.compare_api_llm_matrix_reports(
    {
        "budget-a": "/tmp/spiraltorch-live-a/report.json",
        "budget-b": "/tmp/spiraltorch-live-b/report.json",
    }
)
print(reports["profile_winners"]["balanced"][0])
print(reports["routes"][0]["route_score_mean"])
```

If the optional `openai` package is installed, the same runtime can call the
Responses API directly.  The SDK reads `OPENAI_API_KEY` from the environment;
SpiralTorch only records the model output, usage, latency, and Z-space trace.

```python
import spiraltorch as st

runtime = st.ApiLLMZSpaceRuntime(
    [0.12, -0.04, 0.33, -0.11],
    backend="auto",
    provider="openai",
    model="gpt-4.1-mini",
)
trace = runtime.call_openai_responses(
    "Describe SpiralTorch entering Z-space runtime.",
    max_output_tokens=48,
)
print(trace.text)
print(trace.as_dict()["metrics"])
```

The Anthropic Messages adapter follows the same contract when the optional
`anthropic` package and `ANTHROPIC_API_KEY` are available:

```python
runtime = st.ApiLLMZSpaceRuntime(
    [0.12, -0.04, 0.33, -0.11],
    provider="anthropic",
    model="claude-haiku-4-5",
)
trace = runtime.call_anthropic_messages(
    "Describe SpiralTorch inference as bipolar geometry.",
    max_tokens=96,
)
print(trace.text)
```

### Rust: Pure Tensor Operations

```rust
use st_tensor::Tensor;

fn main() -> st_tensor::PureResult<()> {
    // Create a 2x3 tensor
    let x = Tensor::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    
    // Scale by 2
    let y = x.scale(2.0)?;
    
    // Element-wise operations
    let z = x.hadamard(&x)?;
    
    println!("Shape: {:?}", x.shape());
    println!("Data: {:?}", x.data());
    
    Ok(())
}
```

## Core Concepts

### 1. Tensors and Shapes

SpiralTorch tensors are row-major 2D arrays (like NumPy and PyTorch). Multi-dimensional shapes are handled through labeled axes.

```python
import spiraltorch as st

# Simple 2D tensor
x = st.Tensor(3, 4)  # 3 rows, 4 columns (zero-initialized)

# From data
x = st.tensor([[1., 2., 3.], [4., 5., 6.]])  # f32

# Shape information
rows, cols = x.shape()
print(f"{rows} × {cols}")
```

### 2. Zero-Copy Interop (DLPack)

SpiralTorch supports zero-copy tensor exchange with PyTorch, JAX, and other DLPack-compatible frameworks:

```python
import spiraltorch as st
import torch
from torch.utils.dlpack import from_dlpack as torch_from_dlpack

# SpiralTorch → PyTorch (zero-copy)
st_tensor = st.Tensor(2, 3, [1, 2, 3, 4, 5, 6])
capsule = st_tensor.to_dlpack()
torch_tensor = torch_from_dlpack(capsule)

# Mutations are visible in both (shared memory)
torch_tensor += 10
print("SpiralTorch sees changes:", st_tensor.tolist())

# PyTorch → SpiralTorch
pt_tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
st_from_torch = st.Tensor.from_dlpack(pt_tensor)
```

### 3. Backends

SpiralTorch supports multiple backends:

- **CPU**: Always available, portable fallback
- **WGPU**: Metal (macOS), Vulkan, DirectX 12 (cross-platform GPU)
- **CUDA**: NVIDIA GPUs
- **HIP/ROCm**: AMD GPUs (Linux)

The framework automatically selects the best available backend or you can specify one explicitly.

## Your First Model

### Python: Simple Neural Network

```python
import spiraltorch as st

# Create a sequential model
from spiraltorch.nn import Sequential, Linear, Relu

model = Sequential()
model.add(Linear("layer1", 10, 20))
model.add(Relu())
model.add(Linear("layer2", 20, 5))

# Forward pass
x = st.Tensor(32, 10)  # Batch of 32 samples, 10 features each
output = model.forward(x)
assert output.shape() == (32, 5)
print(f"Output shape: {output.shape()}")
```

### Rust: Neural Network Module

```rust
use st_nn::{Linear, Module, Relu, Sequential, Tensor};
use st_tensor::PureResult;

fn main() -> PureResult<()> {
    // Build a sequential model
    let mut model = Sequential::new();
    model.push(Linear::new("encoder", 10, 20)?);
    model.push(Relu::new());
    model.push(Linear::new("head", 20, 5)?);
    
    // Forward pass
    let input = Tensor::from_vec(1, 10, vec![0.1; 10])?;
    let output = model.forward(&input)?;
    
    println!("Output shape: {:?}", output.shape());
    
    Ok(())
}
```

## Training Basics

### Pick a Python trainer

The two historical `ModuleTrainer` names refer to **different** classes.
In builds with the new aliases, the shorter guide is:

| What you have | Constructor | Original name |
|---|---|---|
| Input and target rows for a single linear model | `st.LinearTrainer(input_dim=1, output_dim=1)` | `st.ModuleTrainer` |
| A module, a loss and tensor batches | `st.NetworkTrainer(backend="cpu")` | `st.nn.ModuleTrainer` |

The first owns its model. Pass lists of rows to `train_epoch(x, y)`
and `predict(x)`. The second requires the NN build and takes the model
at training time as shown below. The aliases leave old code unchanged.
With the optional NN feature disabled, the `nn` namespace itself can
still import but has no network trainer. A successful import alone
does not check whether a particular class exists.
Use `python -m spiraltorch.example_check linear-fit --show` for a complete
linear fit, or the original names on older wheels.

### Python: Complete Training Loop

```python
import spiraltorch as st

# Create model
model = st.nn.Sequential()
model.add(st.nn.Linear("encoder", 4, 8))
model.add(st.nn.Relu())
model.add(st.nn.Linear("head", 8, 2))

# Prepare training data
train_data = [
    (st.Tensor(1, 4, [0.1, -0.2, 0.3, -0.4]), st.Tensor(1, 2, [0.0, 1.0])),
    (st.Tensor(1, 4, [0.2, 0.1, -0.3, 0.5]), st.Tensor(1, 2, [1.0, 0.0])),
]

# Create a CPU trainer; the two rates control distinct update paths.
trainer = st.nn.ModuleTrainer(
    backend="cpu",
    curvature=-1.0,  # Hyperbolic geometry
    hyper_learning_rate=0.03,
    fallback_learning_rate=0.02,
)
trainer.prepare(model)

# Train for one epoch
from spiraltorch.nn import MeanSquaredError
loss_fn = MeanSquaredError()

schedule = trainer.roundtable(1, 2)  # target rows and output columns per batch
stats = trainer.train_epoch(model, loss_fn, train_data, schedule)
assert stats.batches == 2
print(f"Average loss: {stats.average_loss:.6f}")
```

**Choose how the weights can move.** `trainer.prepare(model)` attaches
Hypergrad tapes; it is not just allocation. At curvature -1 the default
radial map sends each scalar weight to `tanh(w)` after a step. An interior
weight may shrink even when the update is zero. A single such linear layer
cannot fit a slope of 2. For ordinary regression use a **fresh** model
without `prepare` (the `training-basics` example), or use the SGD loop
below for a direct gradient step. Skipping another call to `prepare` on
an already prepared model does not remove its tapes.

The unprepared route still uses the Roundtable bands and spectral rate
adjustments; `fallback_learning_rate` is not an extra multiplier on a
prepared hyperbolic tape. For comparable before/after losses, evaluate
`trainer.evaluate_epoch(model, loss_fn, train_data).average_loss` on the same
data. Training statistics reflect the pre-update pass and band weighting.

### Python: Class IDs rather than regression targets

The two-column targets above are for mean squared error. For classification
pass **raw scores** to the loss, not softmax probabilities. With
`st.nn.ModuleTrainer` and `st.nn.CrossEntropyWithLogits()`, use a tensor
of shape `(N, 1)` with integer-valued class IDs, e.g.
`st.tensor([[1.], [0.]])`. With autograd pass a flat list of IDs:

```python
import spiraltorch as st

scores = st.AutogradTensor(st.tensor([[0., 2.], [1., 1.]]))
loss = scores.cross_entropy_with_logits([1, 0])
print(loss.item())  # one scalar, about 0.410
rows = scores.row_softmax().value().tolist()  # also .tolist() directly since 0.4.34
winners = [row.index(max(row)) if row.count(max(row)) == 1 else None for row in rows]
assert winners == [1, None]  # keep a tie explicit
leaders = [[i for i, v in enumerate(row) if v == max(row)] for row in rows]
assert leaders == [[1], [0, 1]]  # the second target ties; it is not a unique win
loss.backward()
assert scores.grad().shape() == (2, 2)
```

### Python: reuse the updated weights

CPU autograd uses **new** leaves on each SGD step. On builds with
`AutogradSgd.step_and_parameters` (target: 0.4.34), rebind the returned
handles below. Check `hasattr(opt, "step_and_parameters")` if you are
using a development build. On older builds call `opt.step()` then
`weight, bias = opt.parameters()` **instead**, not in addition.

```python
import spiraltorch as st

A = st.AutogradTensor
x = A.constant(st.tensor([[-1.], [0.], [1.]]))
y = A.constant(st.tensor([[-1.], [1.], [3.]]))  # y = 2x + 1
weight, bias = [A.variable(st.tensor([[0.]])) for _ in range(2)]
opt = st.AutogradSgd([weight, bias], learning_rate=.25)
for _ in range(12):
    loss = x.matmul(weight).add_row(bias).mean_squared_error(y)
    loss.backward()
    weight, bias = opt.step_and_parameters()
test = A.constant(st.tensor([[-.5], [1.5]]))
predictions = test.matmul(weight).add_row(bias).tolist()
assert abs(predictions[0][0]) < .03 and abs(predictions[1][0] - 4.) < .03
```

Each successful step returns parameters with unset gradients. Earlier
graphs remain valid, but using their handles predicts with old weights.
Rust: `let next = opt.step_and_parameters()?;` WASM: `opt.stepAndParameters()`
returns an array of owned handles. Free those handles when finished.

### Rust: Complete Training Loop

```rust
use st_core::backend::device_caps::DeviceCaps;
use st_nn::{
    Linear, MeanSquaredError, ModuleTrainer, Relu, RoundtableConfig, 
    Sequential, Tensor
};

fn main() -> st_nn::PureResult<()> {
    // Build model
    let mut model = Sequential::new();
    model.push(Linear::new("encoder", 4, 8)?);
    model.push(Relu::new());
    model.push(Linear::new("head", 8, 2)?);
    
    // Create trainer
    let mut trainer = ModuleTrainer::new(
        DeviceCaps::cpu(), 
        -1.0,   // curvature
        0.05,   // learning_rate
        0.01    // regularization
    );
    trainer.prepare(&mut model)?;
    
    // Prepare data
    let dataset = vec![
        (
            Tensor::from_vec(1, 4, vec![0.1, -0.2, 0.3, -0.4])?,
            Tensor::from_vec(1, 2, vec![0.0, 1.0])?,
        ),
        (
            Tensor::from_vec(1, 4, vec![0.2, 0.1, -0.3, 0.5])?,
            Tensor::from_vec(1, 2, vec![1.0, 0.0])?,
        ),
    ];
    
    // Train one epoch
    let schedule = trainer.roundtable(1, 2, RoundtableConfig::default());
    let mut loss = MeanSquaredError::new();
    let stats = trainer.train_epoch(&mut model, &mut loss, dataset, &schedule)?;
    
    println!("Average loss: {:.6}", stats.average_loss);
    
    Ok(())
}
```

## Z-Space Introduction

Z-Space is SpiralTorch's unique geometric framework for training in hyperbolic space. This enables better representation of hierarchical structures and provides natural regularization.

### Why Z-Space?

- **Hierarchical Data**: Trees, graphs, taxonomies naturally live in hyperbolic space
- **Better Generalization**: Curvature provides implicit regularization
- **Richer Gradients**: Hyperbolic geometry allows more expressive optimization paths

### Using Hypergradient Tapes

```python
import spiraltorch as st

# Initialize weights with Z-space
weights = st.Tensor(1, 3, [0.1, 0.2, 0.3])

# Create hypergrad tape
tape = st.hg[weights](
    curvature=-0.9,      # Hyperbolic curvature
    learning_rate=0.02,
)

# Accumulate gradients
prediction = st.Tensor(1, 3, [0.25, 0.25, 0.25])
target = st.Tensor(1, 3, [0.0, 1.0, 0.0])
tape.accumulate_pair(prediction, target)

# Apply updates to weights
tape.apply(weights)

print("Tape shape:", tape.shape())
print("Learning rate:", tape.learning_rate())
```

### Z-Space Encoding

Different text lengths produce different coordinate counts. For a common
comparison width and explicit normalization, see
[fixed-width text and collision checks](python/zspace-text.md).

```python
import spiraltorch as st

# Encode text into Z-space
z_vec = st.z["Initialize the Z-space roundtable", 0.4]

# Create metrics bundle
metrics = st.z.metrics(
    speed=0.55,
    memory=0.12,
    stability=0.78,
    drs=0.05,
    gradient=[0.1, -0.2, 0.05],
)

# Train Z-space model
trainer = st.ZSpaceTrainer(z_dim=z_vec.shape()[1])
loss = trainer.step(metrics)

print(f"Z-space shape: {z_vec.shape()}, loss: {loss}")
```

## Next Steps

### Explore More Features

- **[SpiralTorchVision](../docs/spiraltorchvision.md)**: Computer vision with Z-space geometry
- **[SpiralTorchRL](reference/learning.md#spiraltorchrl-agents)**: Reinforcement learning with hypergradient policies
- **[SpiralTorchRec](reference/learning.md#spiraltorchrec-open-topos-recommendation-lattice)**: Recommendation systems with topos guards
- **[Plugin System](../docs/plugin_system.md)**: Extend SpiralTorch with custom components

### Tutorials

- **[Module Discovery](../docs/ecosystem_integration.md)**: Build dynamic pipelines
- **[Custom Operators](../ECOSYSTEM_ENHANCEMENTS.md)**: Register custom tensor operations
- **[Backend Selection](../docs/backend_matrix.md)**: Optimize for your hardware

### Advanced Topics

- **[Z-Space Theory](../docs/zspace_intro.md)**: Deep dive into hyperbolic geometry
- **[SpiralK DSL](reference/kernels.md#heuristics-spiralk--optional--powerful)**: Customize kernel heuristics
- **[Self-Rewrite](reference/project.md)**: Automated performance tuning

### Community

- [GitHub Issues](https://github.com/RyoSpiralArchitect/SpiralTorch/issues): Report bugs or request features
- [Discussions](https://github.com/RyoSpiralArchitect/SpiralTorch/discussions): Ask questions and share ideas
- Email: kishkavsesvit@icloud.com

## Troubleshooting

### Common Issues

**Q: `AttributeError: module 'spiraltorch' has no attribute 'XYZ'`**  
A: Check that you're using the correct import. The Python wheel forwards many symbols dynamically. See `spiraltorch/__init__.pyi` for the supported API.

**Q: CUDA/ROCm link errors**  
A: Verify `CUDA_HOME`, driver/toolkit versions, or ROCm installation. On CI, add toolkit paths to `LD_LIBRARY_PATH`/`DYLD_LIBRARY_PATH`.

**Q: Wheel contains stale symbols after code changes**  
A: `pip uninstall -y spiraltorch && pip cache purge` → reinstall the freshly built wheel with `--no-cache-dir`.

**Q: Build fails with fontconfig errors**  
A: This is from optional plotting dependencies. Install fontconfig or build without visualization features.

### Getting Help

If you're stuck:

1. Check the [README](../README.md) for comprehensive examples
2. Browse [examples/](../examples/) for working code
3. Search [issues](https://github.com/RyoSpiralArchitect/SpiralTorch/issues) for similar problems
4. Open a new issue with a minimal reproducible example

---

**Welcome to the SpiralTorch community!** 🌀

We're excited to see what you'll build with Z-space geometry and portable GPU acceleration.
