use core::arch::wasm32::{f32x4_add, f32x4_mul, f32x4_splat, v128_load, v128_store};

/// Requires a module instantiated on a SIMD128-capable engine. Each lane is
/// one output token, never a partial K sum. Separate multiply and add preserve
/// the scalar f32 rounding order (no relaxed SIMD or fused multiply-add).
#[target_feature(enable = "simd128")]
pub(super) unsafe fn project(output: &mut [[f32; 8]], row: &[f32], panels: &[f32]) {
    for (cells, panel) in output.iter_mut().zip(panels.chunks_exact(8 * row.len())) {
        let mut lo = f32x4_splat(0.);
        let mut hi = lo;
        for (w, &a) in panel.as_chunks::<8>().0.iter().zip(row) {
            let a = f32x4_splat(a);
            // Each array has exactly eight contiguous f32s; v128 loads allow unaligned addresses.
            let (left, right) = unsafe {
                (
                    v128_load(w.as_ptr().cast()),
                    v128_load(w.as_ptr().add(4).cast()),
                )
            };
            lo = f32x4_add(lo, f32x4_mul(a, left));
            hi = f32x4_add(hi, f32x4_mul(a, right));
        }
        // Two disjoint four-float stores exactly cover the output panel.
        unsafe {
            v128_store(cells.as_mut_ptr().cast(), lo);
            v128_store(cells.as_mut_ptr().add(4).cast(), hi);
        }
    }
}
