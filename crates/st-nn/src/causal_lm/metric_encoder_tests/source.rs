// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn chart_source_only_changes_metric_features() {
    use CausalEmbeddingSource::*;
    let m = load();
    let base = bind(&m, &PARAMS);
    let ids = [2, 4, 2, 1, 2, 3];
    assert_eq!(base.chart_source(), Combined);
    for source in SOURCES {
        let key = source.key();
        assert_eq!(key.parse::<CausalEmbeddingSource>().unwrap(), source);
        assert!(key.len() <= CausalEmbeddingSource::MAX_KEY_BYTES);
        let e = base.with_chart_source(source);
        let actual = e.coordinates(&ids, [2, 3]).unwrap();
        for (row, &id) in ids.iter().enumerate() {
            let affine = [0, 1].map(|axis| {
                let w = &PARAMS[axis * 5..axis * 5 + 5];
                let mut u = f64::from(w[0]);
                for i in 0..4 {
                    let token = m.token.data()[id * 4 + i];
                    let pos = m.position.data()[row % 3 * 4 + i];
                    let feature = match source {
                        Token => token,
                        Position => pos,
                        Combined => token + pos,
                    };
                    u += f64::from(w[i + 1]) * f64::from(feature);
                }
                u
            });
            let norm2 = affine[0].powi(2) + affine[1].powi(2);
            for (axis, u) in affine.into_iter().enumerate() {
                let x = 0.875 * u / (1.0 + 1.25 * norm2).sqrt();
                assert!((x - f64::from(actual[2 * row + axis])).abs() < 1e-6);
            }
        }
        let no_bias = bind(&m, &[0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 1., -1.])
            .with_chart_source(source);
        assert_eq!(
            no_bias.logits(&ids, [2, 3], false).unwrap().data(),
            m.logits(&ids, [2, 3], false).unwrap().data()
        );
        assert!(e.coordinates(&[11], [1, 1]).is_err());
        assert!(e.coordinates(&ids, [1, 5]).is_err());
        assert!(source.gather_at(&m, &[1], [1, 1], usize::MAX).is_err());
        let next = e
            .loss_gradients(&IDS, [2, 5], Some(&LABELS))
            .unwrap()
            .sgd(128., 0., 0.)
            .unwrap();
        assert_eq!(next.chart_source(), source);
        let ctx = next.prefill(ids[..1].to_vec(), 512).unwrap();
        let branch = ctx.with_suffix(&ids[1..3]).unwrap();
        close(
            branch.logit_values(),
            next.logits(&ids[..3], [1, 3], true).unwrap().data(),
        );
    }
    for key in ["", "Position", "token ", "word", "combined\0"] {
        assert!(key.parse::<CausalEmbeddingSource>().is_err());
    }
    assert_eq!(base.chart_source(), Combined);
}
