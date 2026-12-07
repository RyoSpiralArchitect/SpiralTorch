# Native Z-space language runtime: integration guide

This is a source-only integration snapshot, not a release or a request to merge
the entire branch. Start with [indexed vocabulary readouts](../../crates/st-tensor/src/pure/readout_panels/indexed.rs),
then [paired role steps](../python/paired-role-updates.md). The Rust crate owns
the numerical rules. Python and WebAssembly expose them and marshal inputs;
neither is an alternative implementation of the geometry.

The foundation is split across [#2333](https://github.com/RyoSpiralArchitect/SpiralTorch/pull/2333),
[#2334](https://github.com/RyoSpiralArchitect/SpiralTorch/pull/2334), and [#2335](https://github.com/RyoSpiralArchitect/SpiralTorch/pull/2335). The optional
[raw-margin ray, #2336](https://github.com/RyoSpiralArchitect/SpiralTorch/pull/2336) depends on #2334, not on weight
import. [#2337](https://github.com/RyoSpiralArchitect/SpiralTorch/pull/2337) is the first row below. Compare each pair of
immutable source revisions; check the actual PR, rather than this index, for
its current review and merge status.

| Capability | What to verify |
| --- | --- |
| [Native bound role banks](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/717e1ff949b09ff1d69eb96d56c0f3eb3d3f911d...baa32c6b5a00972c69343c8b7dd840336fffa588) | Artifact, effective readout layout, legacy pin, and cursor restoration. |
| [Python and WASM bound role banks](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/baa32c6b5a00972c69343c8b7dd840336fffa588...3e7fed502b127952d4c74a76383092651a1769ae) | One Rust owner behind both language APIs; bounded input, then Python/WASM resume. |
| [Observed continuations and landmarks](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/3e7fed502b127952d4c74a76383092651a1769ae...e7ccce5e55bc3e316590a64fbe5b2c01fc3fdfa4) | Score the intended continuation at the observation position, separate content and release. |
| [Indexed, atomic and crossed pullbacks](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/e7ccce5e55bc3e316590a64fbe5b2c01fc3fdfa4...f5fe500e22997774adddc5ab2ee829f3cdbf59f9) | Gather sparse vocabulary rows, score stored updates, and preserve protected margins. |
| [Learned source geometry and suffix location](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/f5fe500e22997774adddc5ab2ee829f3cdbf59f9...8f58e33627540a284b60a4731cf7ba4e3f141ec5) | Learn source coordinates and radii; distinguish repeated tokens and suffix locations. |
| [Span, field and governor selection](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/8f58e33627540a284b60a4731cf7ba4e3f141ec5...a61831f44cd8f3291934875d2907796a3c29f0da) | Preserve signed controls, abstention, and the layout pin across span queries. |
| [Source reliability and response routing](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/a61831f44cd8f3291934875d2907796a3c29f0da...86b095bbc80d0e12577decf9a6c6a4e2696f0dca) | Compare the selected source versus a matched fallback; check command risk and cost. |
| [Complete instruction choices and readout](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/86b095bbc80d0e12577decf9a6c6a4e2696f0dca...20b8e9b03d4b62555b226e96a8dcaa0ade8769d1) | Score complete teacher-forced answers and keep transactional cached decode. |
| [Addressed continuation and standalone usage](https://github.com/RyoSpiralArchitect/SpiralTorch/compare/20b8e9b03d4b62555b226e96a8dcaa0ade8769d1...5cb32173f494890407c357d77839302fe4a27171) | Separate fitting from serving and distinguish source onset, successor, and termination. |

The [earlier per-commit index](https://github.com/RyoSpiralArchitect/SpiralTorch/blob/28606b4df4b8a7ef5bf59c9ccf5dc926b2cd3c45/docs/development/zspace-runtime-review.md)
breaks the larger groups into individual historical implementation changes.
It predates the legacy-pin and numerical repairs and is not a source of final
expected values.

## Reproduce a check

Run the CPU causal-LM contract on the portable arithmetic profile:

```sh
cargo test --locked -p st-nn --no-default-features \
  --features portable-host-attention-exp,portable-host-gelu --lib causal_lm::
```

The [paired-role fixture](../../bindings/st-py/tests/test_native_paired_role_step.py)
can emit a report from a matching Python extension; [the Node runner](../../bindings/st-wasm/tests/run_paired_role_step.mjs)
compares it against a real wasm32 module. For checkpoint handoff, use the
[same generated decoder and both bridge directions](../../bindings/st-wasm/tests/native_bound_role_bridge.py);
set `ST_REQUIRE_GPT2_BLOB=1` on the [full Node suite](../../bindings/st-wasm/tests/native_causal_lm_node.mjs)
to require the optional Blob loader. No model download, PyTorch, or NumPy is needed.

At the [jointly exercised source](https://github.com/RyoSpiralArchitect/SpiralTorch/commit/c9f38e40068ee18ca0477451449bbd10070da029), 747
causal-LM tests passed (3 ignored). Python ran 38 bound-role, 5 paired-bank and
2 untied-head tests. Seeded Python/WASM/Python resume selected the same next
IDs; the separate content checkpoint round trip also passed. All nine
site/direction reports matched. In the residual-site synthetic control,
`raw_maximin` raised both margins by about 0.000060 at a radius of 1/1024;
`weakest` lowered one margin and was vetoed. This tests a delivered operation
and its refusal behavior, not pretrained quality, rendered-browser performance,
or GPU correctness.
