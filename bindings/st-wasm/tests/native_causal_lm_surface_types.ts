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

export function sourceGeometry(head: import("spiraltorch-wasm").NativeCausalLmBoundRoleArtifact) {
    const turned = head.withSourcePlaneTurn(0.25);
    try { return turned.sourcePlaneGains; } finally { turned.free(); }
}
