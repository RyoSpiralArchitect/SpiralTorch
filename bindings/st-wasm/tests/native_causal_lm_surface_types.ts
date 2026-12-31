// Run against the wasm-pack web build with nn and wasm-gpt2-blob-import enabled.
type Wasm = typeof import("../pkg/spiraltorch_wasm");
type Public = typeof import("spiraltorch-wasm");
type Name = Extract<keyof Wasm, `NativeCausalLm${string}`>;
type Members<T> = T extends {prototype: infer P} ? Extract<keyof P, string> : never;
type Statics<T> = Exclude<Extract<keyof T, string>, "prototype">;
type Missing = {
    [K in Name]: K extends keyof Public
        ? `${K}#${Exclude<Members<Wasm[K]>, Members<Public[K]>>}`
          | `${K}.${Exclude<Statics<Wasm[K]>, Statics<Public[K]>>}`
        : K;
}[Name];
type AssertNever<T extends never> = T;
type AssertTrue<T extends true> = T;
export type RequiredBuild = AssertTrue<"NativeCausalLmBoundRoleArtifact" extends Name ? true : false>;
export type ExportCoverage = AssertNever<Missing>;
type Ref = import("spiraltorch-wasm").NativeCausalLmSpanBypassReference;
type Update = import("spiraltorch-wasm").NativeCausalLmBoundRoleReleaseUpdate;
export type RejectWrongHandle = AssertTrue<Update extends Ref ? false : true>;
type Query = import("spiraltorch-wasm").NativeCausalLmPreparedPolarityQuery;
type Tap = import("spiraltorch-wasm").NativeCausalLmSpanTapDeployment;
export type AcceptReadonlyTap = AssertTrue<Readonly<Tap> extends Tap ? true : false>;
export type AcceptReadonlyQuery = AssertTrue<Readonly<Query> extends Parameters<Tap["queryPrepared"]>[0] ? true : false>;

// wasm-bindgen emits structurally identical banks. Brand them only in this
// compile test so a renamed parameter type in generated glue cannot go unnoticed.
declare const caseKind: unique symbol;
declare module "../pkg/spiraltorch_wasm" {
    interface NativeCausalLmBoundRoleNllCases { readonly [caseKind]: "nll"; }
    interface NativeCausalLmSourceRadiusCases { readonly [caseKind]: "radius"; }
}
type Built<K extends Name> = Wasm[K] extends {prototype: infer P} ? P : never;

type GeneratedGuardArgs = Parameters<Built<"NativeCausalLmWaveAttention">["stepGuardedIndexedJson"]>;
type PublicGuardArgs = Parameters<import("spiraltorch-wasm").NativeCausalLmWaveAttention["stepGuardedIndexedJson"]>;
export type AcceptAllPublicGuards = AssertTrue<PublicGuardArgs extends GeneratedGuardArgs ? true : false>;
export type NoPartialRowBounds = AssertTrue<GeneratedGuardArgs extends PublicGuardArgs ? true : false>;
type RowArgs = Parameters<Built<"NativeCausalLmWaveAttention">["indexedRowGradients"]>;
type PartitionArgs = Parameters<Built<"NativeCausalLmWaveAttention">["indexedPartitionGradients"]>;
type Wave = Built<"NativeCausalLmWaveAttention">;
type NumericInputs =
    | RowArgs[1 | 2 | 3 | 4] | PartitionArgs[1 | 2]
    | Parameters<Built<"NativeCausalLmWaveContext">["probeSuffixAtlas"]>[1 | 2]
    | Parameters<Wasm["CausalLmWaveAtlas"]["prototype"]["frameJson"]>[0]
    | Parameters<Wave["probeAtlas" | "indexedGradients"]>[1 | 2]
    | Parameters<Wave["stepIndexedJson"]>[1 | 2 | 3 | 4 | 5]
    | Parameters<Wave["logits"]>[1 | 2]
    | Parameters<Wave["gradients"]>[1 | 2 | 4]
    | Parameters<Wave["stepWindowsJson"]>[1 | 2 | 4 | 5 | 6 | 7]
    | Parameters<Built<"NativeCausalLm">["waveAttention"]>[0];
export type NoNumericLastOnly = AssertTrue<number extends Parameters<Wave["logits"]>[3] ? false : true>;
export type NoStringIndices = AssertTrue<string extends NumericInputs ? false : true>;
export type NumericIndices = AssertTrue<number extends NumericInputs ? true : false>;

export function generatedBanks(head: Built<"NativeCausalLmBoundRoleArtifact">,
    nll: Built<"NativeCausalLmBoundRoleNllCases">, radius: Built<"NativeCausalLmSourceRadiusCases">) {
    const ab = new Uint32Array([0, 1]);
    head.proposeCrossedSourcePlaneStep(nll, ab, "full", 1 / 64).free();
    head.fitSourcePlaneRadius(radius, 1, 0).free();
    // @ts-expect-error a radius bank is not a crossed NLL bank
    head.proposeCrossedSourcePlaneStep(radius, ab, "full", 1 / 64);
    // @ts-expect-error an NLL bank is not a radius bank
    head.fitSourcePlaneRadius(nll, 1, 0);
}

export function sourceGeometry(head: import("spiraltorch-wasm").NativeCausalLmBoundRoleArtifact) {
    const turned = head.withSourcePlaneTurn(0.25);
    try { return turned.sourcePlaneGains; } finally { turned.free(); }
}
