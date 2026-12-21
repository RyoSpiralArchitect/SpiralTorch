use super::*;

fn brute_weights(m: &[[f64; 2]], order: &[usize]) -> Vec<u8> {
    let mut w = vec![0; 2 * m.len()];
    for (i, &j) in order.iter().enumerate() {
        let x = m[i][0];
        let y = m[j][1];
        w[2 * i] = u8::from(x <= y) + u8::from(x < y);
        w[2 * j + 1] = u8::from(y <= x) + u8::from(y < x);
    }
    w
}

#[test]
fn exact_maximum_and_minimum_reassignments_match_exhaustive_including_ties() {
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for code in 0..729 {
        let mut digits = code;
        let m: [[f64; 2]; 3] = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                let v = (digits % 3) as f64 - 1.;
                digits /= 3;
                v
            })
        });
        let base = brute_weights(&m, &orders[0]);
        let objective = |order: &[usize]| {
            let change = brute_weights(&m, order)
                .iter()
                .zip(&base)
                .filter(|(a, b)| a != b)
                .count();
            (
                change,
                order.iter().enumerate().filter(|(i, j)| *i == **j).count(),
            )
        };
        let aligned = physical_weights(&m, &orders[0]);
        let best = maximum_control(&m, &[vec![0, 1, 2]], &aligned);
        let peak = orders.iter().map(|o| objective(o)).max().unwrap();
        assert_eq!(objective(&best.right_order), peak);
        assert_eq!(best.changed_rows, peak.0);
        assert_eq!(
            best.physical_half_weights
                .into_iter()
                .flatten()
                .collect::<Vec<_>>(),
            brute_weights(&m, &best.right_order)
        );
    }
}

#[test]
fn balanced_headers_do_not_imply_identifiable_legal_pairings() {
    let m = [[-4., 1.], [5., -3.], [-2., 0.], [4., -1.]];
    let id = [0, 1, 2, 3];
    let a = physical_weights(&m, &id);
    assert_eq!(a, [[2, 0], [0, 2], [2, 0], [0, 2]]);
    let no = maximum_control(&m, &[vec![0, 2], vec![1, 3]], &a);
    assert_eq!(no.right_order, id);
    assert_eq!(no.changed_rows, 0);
    assert!(maximum_control(&m, &[id.to_vec()], &a).changed_rows > 0);
    let n = NativeCausalLmSuffixKeySwapPair::MAX_PAIRS;
    let m = vec![[0., -0.]; n];
    let ids: Vec<_> = (0..n).collect();
    let a = physical_weights(&m, &ids);
    let saturated = maximum_control(&m, std::slice::from_ref(&ids), &a);
    assert_eq!(saturated.right_order, ids);
    assert_eq!(saturated.changed_rows, 0);
}
