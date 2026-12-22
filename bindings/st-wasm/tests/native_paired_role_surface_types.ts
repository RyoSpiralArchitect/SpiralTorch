// Exercise the generated web bindings (nn), not the hand-written declarations.
type Wasm = typeof import("../pkg/spiraltorch_wasm");
type GeneratedReadout = Wasm["NativeCausalLmKeyedReadout"]["prototype"];
export function generatedRoleBank(
    wasm: Wasm, left: GeneratedReadout, right: GeneratedReadout,
    shared: Float32Array, role: Float32Array,
): [number, string, string, string] {
    const Bank = wasm.NativeCausalLmPairedRoleBank;
    const strict = new Bank();
    strict.free();
    const bank = Bank.withRoutePolicy("pair_local");
    try {
        bank.add(left, right, 7, 4);
        return [
            bank.pairCount, bank.routePolicy,
            bank.proposeStepJson(0, shared, role, 16, "normalized", 1 / 1024, "raw_maximin"),
            bank.proposeCommonStepJson(shared, role, 16, "normalized", 1 / 1024),
        ];
    } finally {
        bank.free();
    }
}
