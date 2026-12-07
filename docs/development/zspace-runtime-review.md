# Native Z-space language runtime: review index

This branch is a staging snapshot, not a release or a request to merge the entire tree.
Use the comparisons below to inspect one capability at a time. Each starts at
the preceding capability boundary and retains individual implementation commits.

The first PRs isolate [vocabulary/tensor operations](https://github.com/RyoSpiralArchitect/SpiralTorch/pull/2333),
[paired role guards](https://github.com/RyoSpiralArchitect/SpiralTorch/pull/2334), and [bounded weight input](https://github.com/RyoSpiralArchitect/SpiralTorch/pull/2335).
The following slices start from the bounded-input implementation before its formatting-only follow-up.

| Source slice | Commits | What to check |
| --- | ---: | --- |
| [Native bound role banks](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/90b6e2fbf2529bc9b001746d185a232d8db0a27a...3c2ed49b4f2197da814570556c5d2351763deeae) | 1 | Check admission, scoring of the stored candidate, runtime identity and checkpoint restoration. |
| [Python and WASM bound role banks](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/3c2ed49b4f2197da814570556c5d2351763deeae...5ab30b1d429717ef1682077b371c2854da74e619) | 2 | Follow the same admitted object from a Python call or a WASM export into Rust. |
| [Observed continuations and landmarks](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/5ab30b1d429717ef1682077b371c2854da74e619...8f7c2b030c30b514fe8630b685a3e11a93504960) | 6 | Check whether a proposed continuation is bound to observed content, not a token label alone. |
| [Indexed, atomic and crossed pullbacks](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/8f7c2b030c30b514fe8630b685a3e11a93504960...9fbbf92dce0750a241fb499b77e1f809da7024c4) | 6 | Check indexed pullback parity, atomicity, and the held-margin veto. |
| [Learned source geometry and suffix location](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/9fbbf92dce0750a241fb499b77e1f809da7024c4...4605497bc8547e29478025316a316f9191a3da7a) | 7 | Check learned source positions and radii, repeated tokens, and bounds on retained state. |
| [Span, field and governor selection](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/4605497bc8547e29478025316a316f9191a3da7a...db7564630e7e36e7fc28e7fbf571466eb77fc31c) | 6 | Check abstention, signed controls and coordinate identities across span readers. |
| [Source reliability and response routing](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/db7564630e7e36e7fc28e7fbf571466eb77fc31c...c389bd948794e482fa273f6405027add9d3de9b2) | 7 | Check reference protection, fallback costs and conditional command decoding. |
| [Complete instruction choices and readout](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/c389bd948794e482fa273f6405027add9d3de9b2...33d762afd944f3036fc232013e127403236c50c1) | 5 | Check complete-answer teacher histories, filtered token rows, and transactional decode. |
| [Addressed continuation and standalone usage](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/33d762afd944f3036fc232013e127403236c50c1...5682dae9398ff291a3a463813582ff627380f08d) | 2 | Check the fit-to-serving boundary for source onset, termination and continuation. |

**Reproducing a check.** The [causal language model tests](../../crates/st-nn/src/causal_lm)
include generated weights. For the portable arithmetic profile run:

```sh
cargo test --locked -p st-nn --no-default-features \
  --features portable-host-attention-exp,portable-host-gelu --lib causal_lm::
```

For [Python role banks](../../bindings/st-py/tests/test_native_bound_role.py)
use a matching source-built CPU extension. For [Node/WASM](../../bindings/st-wasm/tests/native_causal_lm_node.mjs),
pass the matching wasm-bindgen web glue path; `ST_REQUIRE_GPT2_BLOB=1` makes
a missing optional Blob export an error. Cross-client checkpoint tests use the
same checked-in miniature decoder; they do not require PyTorch, NumPy or model downloads.

At snapshot [5682dae9398f](https://github.com/RyoSpiralArchitect/SpiralTorch/commit/5682dae9398ff291a3a463813582ff627380f08d), 740 causal-LM tests passed
(3 ignored), both clients built, and seeded checkpoint handoff ran Python to
WASM and back. These are implementation checks on synthetic inputs, not
evidence of improved pretrained-model quality. See individual PRs for fixes
made after the snapshot and for their own review/CI status.
