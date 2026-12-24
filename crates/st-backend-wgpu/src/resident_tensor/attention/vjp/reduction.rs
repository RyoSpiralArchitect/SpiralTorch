use super::*;

// Restore just the two former reduction choices in the production shader.
// Require unique matches so that the comparison cannot silently become A/A.
fn padded_source() -> String {
    let mut source = shader_source();
    for (pruned, padded) in [
        (
            "let first_stride = select(32u, 4u, dot_lanes == 8u && params.head_dim <= 8u);",
            "let first_stride = 32u;",
        ),
        (
            "if (with_dp && lane + stride < params.head_dim) {",
            "if (with_dp) {",
        ),
    ] {
        assert_eq!(source.matches(pruned).count(), 1);
        source = source.replace(pruned, padded);
    }
    source
}

#[test]
fn padded_reference_shader_validates_without_an_adapter() {
    let source = padded_source();
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
}

#[derive(Default)]
struct Schedule {
    dot_strides: Vec<usize>,
    dp_merges: Vec<(u64, u64)>,
    dp_count: usize,
}

fn schedule(width: usize, dot_lanes: usize, prune: bool) -> Schedule {
    // Each bit represents a lane's entire strided input, not a numeric sum.
    let mut lanes = [0u64; 64];
    for (i, slot) in lanes.iter_mut().enumerate().take(width) {
        *slot = 1u64 << i;
    }
    let mut result = Schedule::default();
    let mut stride = if prune && dot_lanes == 8 && width <= 8 {
        4
    } else {
        32
    };
    while stride > 0 {
        if stride < dot_lanes {
            result.dot_strides.push(stride);
        }
        for lane in 0..stride {
            let right = lanes[lane + stride];
            if prune && lane + stride >= width {
                assert_eq!(right, 0);
                continue;
            }
            result.dp_count += 1;
            if right != 0 {
                assert_ne!(lanes[lane], 0);
                result.dp_merges.push((lanes[lane], right));
                lanes[lane] |= right;
            }
        }
        stride >>= 1;
    }
    assert_eq!(lanes[0].count_ones() as usize, width.min(64));
    result
}

#[test]
fn padded_and_pruned_trees_merge_identical_live_subtrees() {
    for width in 1..=256 {
        for dot_lanes in [8, 64] {
            let before = schedule(width, dot_lanes, false);
            let after = schedule(width, dot_lanes, true);
            assert_eq!(before.dot_strides, after.dot_strides);
            assert_eq!(before.dp_merges, after.dp_merges);
            assert_eq!(before.dp_count, 63);
            assert_eq!(after.dp_count, width.min(64) - 1);
        }
    }
}

fn pullback(device: &TensorDevice, keys: usize, width: usize) -> Vec<Vec<f32>> {
    let queries = 2;
    let input = |shape: &[usize], shift: usize| {
        let data = (0..shape.iter().product::<usize>())
            .map(|i| (((i * 13 + shift) % 37) as f32 - 18.0) / 17.0)
            .collect::<Vec<_>>();
        device.upload(shape, &data).unwrap()
    };
    let q = input(&[1, 1, queries, width], 1);
    let k = input(&[1, 1, keys, width], 6);
    let v = input(&[1, 1, keys, width], 11);
    let u = input(&[1, 1, queries, width], 16);
    let z = input(&[1, 1, keys], 21);
    let pair = input(&[1, 1, queries, keys], 26);
    let g = q
        .scaled_dot_attention_vjp(&k, &v, &u, 0.25, AttentionMask::None, Some(&z), Some(&pair))
        .unwrap();
    device
        .snapshot_many(&[
            &g.query,
            &g.key,
            &g.value,
            g.z_bias.as_ref().unwrap(),
            g.pair_bias.as_ref().unwrap(),
        ])
        .unwrap()
        .read()
        .unwrap()
}

#[test]
fn narrow_pullbacks_match_the_padded_shader_bit_for_bit() {
    let Some(runtime) = runtime::resident_test_runtime("attention.vjp.reduction") else {
        return;
    };
    let padded = TensorDevice::new(runtime.clone()).unwrap();
    let pruned = TensorDevice::new(runtime).unwrap();
    for (keys, width) in [
        (5, 1),
        (5, 4),
        (5, 7),
        (128, 4),
        (128, 8),
        (128, 9),
        (128, 32),
        (5, 63),
        (5, 64),
        (5, 65),
    ] {
        let actual = pullback(&pruned, keys, width);
        // Let the production path check VJP limits on the shared runtime
        // before creating a second pipeline with the same requirements.
        padded.0.attention_vjp.get_or_init(|| {
            AttentionVjpKernels::from_source(padded.runtime().context().device(), padded_source())
        });
        let reference = pullback(&padded, keys, width);
        assert_eq!(reference.len(), 5);
        assert_eq!(actual.len(), 5);
        for (tensor, (a, b)) in actual.iter().zip(&reference).enumerate() {
            assert_eq!(a.len(), b.len());
            assert!(
                b.iter().any(|&x| x != 0.0),
                "empty gradient {tensor} at {keys}x{width}"
            );
            for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "gradient {tensor}[{i}] at {keys}x{width}"
                );
            }
        }
    }
}
