use super::*;

fn packed(v: usize, d: usize, w: Vec<f32>) -> PackedB {
    PackedB::from_tensor_transpose(&Tensor::from_vec(v, d, w).unwrap(), Tile::col_major()).unwrap()
}
fn bits(t: &Tensor) -> Vec<u32> {
    t.data().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn every_tail_and_hidden_tile_matches_both_dense_cache_layouts() {
    let weights = [1e21, -3.25, f32::from_bits(1), -1e21, 0.99, 1., -0., 13.125];
    for v in (2..=17).chain([99]) {
        for d in [1, 7, 64, 65, 131] {
            let h = packed(
                v,
                d,
                (0..v * d).map(|i| weights[(i + i / d * 2) % 8]).collect(),
            );
            let tr = h.transposed().unwrap();
            let panels = CpuReadoutPanels::from_packed(&h).unwrap();
            for ids in [
                Vec::new(),
                (0..v).filter(|i| i % 5 == 1 || i + 1 == v).collect(),
                (0..v).collect(),
            ] {
                let mut dense = vec![0.; v];
                let sparse = ids
                    .iter()
                    .map(|&id| {
                        let c = [-0., 0.125, -0.5, 0.75, f32::from_bits(1)][id % 5];
                        dense[id] = c;
                        (id, c)
                    })
                    .collect::<Vec<_>>();
                let dense = Tensor::from_vec(1, v, dense).unwrap();
                let narrow = h.pullback_indexed_row_cpu(&sparse).unwrap();
                let wide = h.pullback_indexed_row_wide(&sparse).unwrap();
                assert_eq!(bits(&narrow), bits(&panels.pullback(&dense).unwrap()));
                assert_eq!(
                    bits(&narrow),
                    bits(
                        &dense
                            .matmul_prepacked_with_backend(&tr, MatmulBackend::CpuSimd)
                            .unwrap()
                    )
                );
                assert_eq!(bits(&wide), bits(&panels.pullback_wide(&dense).unwrap()));
                assert_eq!(
                    bits(&wide),
                    bits(&dense.matmul_prepacked_wide(&tr).unwrap())
                );
            }
        }
    }
}

#[test]
fn wide_lanes_use_original_ids_and_finish_before_the_actual_tail() {
    let big = (1u64 << 60) as f32;
    let h = packed(11, 1, vec![big, 1., 0., 0., -big, 0., 0., 0., 1., 0., 0.]);
    let seed = [(0, 1.), (1, 1.), (4, 1.), (8, 1.)];
    assert_eq!(h.pullback_indexed_row_cpu(&seed).unwrap().data(), [1.]);
    assert_eq!(h.pullback_indexed_row_wide(&seed).unwrap().data(), [2.]);
    let h = packed(9, 1, vec![big, 1., -big, 1., 0., 0., 0., 0., 1.]);
    assert_eq!(
        h.pullback_indexed_row_wide(&[(0, 1.), (1, 1.), (2, 1.), (3, 1.), (8, 1.)])
            .unwrap()
            .data(),
        [1.]
    );
}

#[test]
fn sparse_rows_validate_support_and_report_actual_cpu_work() {
    let h = packed(5, 1, vec![1., -0., 2., f32::NAN, f32::MAX]);
    for bad in [
        vec![(1, 1.), (1, 1.)],
        vec![(4, 1.), (0, 1.)],
        vec![(5, 1.)],
        vec![(1, f32::NAN)],
        vec![(3, 0.)],
        vec![(4, 2.)],
    ] {
        assert!(h.pullback_indexed_row_cpu(&bad).is_err());
        assert!(h.pullback_indexed_row_wide(&bad).is_err());
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let old = crate::set_thread_meta_observer(Some(Arc::new(move |e| {
        if e.op_name == "matmul_prepacked" {
            tx.send(e.data.clone()).unwrap();
        }
    })));
    let out = h.pullback_indexed_row_wide(&[(0, -1.), (2, 1.)]);
    crate::set_thread_meta_observer(old);
    assert_eq!(out.unwrap().data(), [1.]); // Column 3 is not an operand.
    let r = rx.try_iter().collect::<Vec<_>>();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0]["kernel"], "cpu_readout_indexed_row");
    assert_eq!(r[0]["active_columns"], 2);
    assert_eq!(r[0]["inner"], 5);
    assert_eq!(r[0]["execution_receipt"]["executed_backend"], "cpu_simd");
    assert_eq!(r[0]["accumulator_dtype"], "f64");
    assert_eq!(
        packed(0, 5, vec![])
            .pullback_indexed_row_cpu(&[])
            .unwrap()
            .data(),
        [0.; 5]
    );
    assert_eq!(
        packed(1, 0, vec![])
            .pullback_indexed_row_wide(&[(0, 1.)])
            .unwrap()
            .shape(),
        (1, 0)
    );
}
