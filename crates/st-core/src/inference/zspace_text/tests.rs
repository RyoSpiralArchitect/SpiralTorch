// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn stable_text_spec_rejects_positional_values() {
    assert!(serde_json::from_str::<ZSpaceTextSpec>(r#"[["A"],2,"none","bucket",-1,0.5]"#).is_err());
}

fn spec(texts: &[&str], width: usize, normalization: TextNormalization) -> ZSpaceTextSpec {
    ZSpaceTextSpec {
        texts: texts.iter().map(|s| s.to_string()).collect(),
        width,
        normalization,
        encoding: TextEncoding::Bucket,
        curvature: -1.,
        temperature: 0.4,
    }
}

#[test]
fn constructor_uses_wire_defaults() {
    let a = ZSpaceTextSpec::new(vec!["A".into()], 2);
    let b: ZSpaceTextSpec = serde_json::from_str(r#"{"width":2,"texts":["A"]}"#).unwrap();
    assert_eq!(
        a.encode().unwrap().tensor.data(),
        b.encode().unwrap().tensor.data()
    );
    assert_eq!(a.inspect().unwrap().encoding, TextEncoding::Bucket);
}

#[test]
fn quotient_distinguishes_bucket_aliases_but_not_canonical_equivalents() {
    let mut x = spec(
        &["\u{661f}", "\u{821f}", "a\u{301}", "\u{e1}", "ASCII"],
        10,
        TextNormalization::Nfc,
    );
    let first = x.inspect().unwrap();
    assert_eq!(first.symbol_collisions, [vec![0, 1], vec![2, 3]]);
    assert_eq!(first.normalized_collisions, [vec![2, 3]]);
    assert!(first.coordinate_collisions.is_none());
    let old = x.encode().unwrap();
    x.encoding = TextEncoding::Lifted;
    let lifted = x.encode().unwrap();
    assert_eq!(lifted.report.symbol_collisions, [vec![2, 3]]);
    assert_eq!(lifted.report.coordinate_collisions.unwrap(), [vec![2, 3]]);
    assert_eq!(&old.tensor.data()[40..], &lifted.tensor.data()[40..]);
    assert!(serde_json::from_str::<ZSpaceTextSpec>(
        r#"{"width":2,"texts":["A"],"encoding":{"lifted":null}}"#
    )
    .is_err());
}

#[test]
fn batch_matches_single_text_then_zero_padding() {
    let request = spec(&["moth", "cicada", "\u{3042}"], 18, TextNormalization::None);
    let b = request.encode().unwrap();
    let enc = LanguageWaveEncoder::new(-1., 0.4).unwrap();
    assert_eq!(b.tensor.shape(), (3, 18));
    assert_eq!(b.report.widths, [8, 12, 2]);
    for (text, row) in request
        .texts
        .iter()
        .zip(b.tensor.data().chunks_exact(request.width))
    {
        let single = enc.encode_z_space(text).unwrap();
        assert_eq!(&row[..single.len()], single.data());
        assert!(row[single.len()..].iter().all(|v| v.to_bits() == 0));
    }
}

#[test]
fn prefix_overflow_and_normalization_are_deliberate() {
    let raw = ["abc\u{304b}\u{3099}", "abc\u{304b}", "abc\u{304c}"];
    let mut request = spec(&raw, 8, TextNormalization::None);
    let probe = request.inspect().unwrap();
    assert_eq!(probe.prefix_collisions, [vec![0, 1]]);
    assert!(probe.normalized_collisions.is_empty());
    assert_eq!(probe.overflow[0].suffix, "\u{3099}");
    assert!(probe.coordinate_collisions.is_none());
    assert!(matches!(
        request.encode(),
        Err(ZSpaceTextError::Overflow {
            index: 0,
            needed: 10,
            width: 8
        })
    ));
    request.normalization = TextNormalization::Nfc;
    let report = request.encode().unwrap().report;
    assert_eq!(report.original_widths, [10, 8, 8]);
    assert_eq!(report.widths, [8, 8, 8]);
    assert_eq!(report.normalized_collisions, [vec![0, 2]]);
    assert_eq!(report.coordinate_collisions.unwrap(), [vec![0, 2]]);
    let aliases = spec(&["shop\u{2460}", "shop1"], 12, TextNormalization::Nfkc);
    assert_eq!(
        aliases.inspect().unwrap().normalized_collisions,
        [vec![0, 1]]
    );
}

#[test]
fn same_coordinates_are_not_proof_of_identical_text() {
    let b = spec(&["A", "\u{3041}", "B"], 2, TextNormalization::Nfc)
        .encode()
        .unwrap();
    assert!(b.report.normalized_collisions.is_empty());
    assert_eq!(b.report.coordinate_collisions.unwrap(), [vec![0, 1]]);
}

#[test]
fn reject_invalid_width_parameters_and_unbounded_transforms() {
    let mut x = spec(&["a"], 2, TextNormalization::None);
    for width in [0, 1, 3, 2049, usize::MAX] {
        x.width = width;
        assert!(matches!(x.inspect(), Err(ZSpaceTextError::Shape)));
    }
    x.width = 2;
    for (k, t) in [
        (0., 1.),
        (-1., 0.),
        (f32::NEG_INFINITY, 1.),
        (-1., f32::NAN),
    ] {
        x.curvature = k;
        x.temperature = t;
        assert!(matches!(x.inspect(), Err(ZSpaceTextError::Parameters)));
    }
    let y = spec(&[""], 2, TextNormalization::None);
    assert!(matches!(y.encode(), Err(ZSpaceTextError::Empty(0))));
    let mut z = spec(&["a"], 2048, TextNormalization::None);
    z.texts = vec!["x".repeat(1024); 9];
    assert!(matches!(z.encode(), Err(ZSpaceTextError::Budget)));
    z.texts = vec!["x".repeat(TEXT_MAX_BYTES as usize + 1)];
    assert!(matches!(z.inspect(), Err(ZSpaceTextError::Budget)));
}
