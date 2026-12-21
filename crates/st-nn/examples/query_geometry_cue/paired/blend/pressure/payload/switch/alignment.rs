// SPDX-License-Identifier: AGPL-3.0-or-later
//! Keep the fitted Q projection fixed and vary the auxiliary Q/K/V evidence.
use super::*;
use st_nn::causal_lm::QueryValueAlignment;

pub(super) const ARMS: [&str; 4] = ["direction", "magnitude", "additive", "signed"];
pub(super) const COMPETITION: [&str; 4] = ["additive", "signed", "amplitude", "competition"];
pub(super) const PROXY_FITS: [&str; 3] = ["additive", "square", "amplitude"];
pub(super) const PARITY_FITS: [&str; 3] = ["amplitude", "radial_even", "radial_odd"];
pub(super) const ABLATIONS: [(&str, &str); 2] = [
    ("radial_even", "even_removed"),
    ("radial_odd", "odd_removed"),
];
// On training reads |dot(Q,d)| = 1/2, hence radius = 1 - 8 x^2.
pub(super) const PROXY_MAP: [f32; 2] = [1., -8.];

pub(crate) fn parity(run: bool) -> CausalLmResult<Value> {
    compare(run, Study::Parity)
}

pub(super) fn ablation(study: Study, arm: &str) -> Option<&'static str> {
    ABLATIONS
        .iter()
        .find_map(|&(parent, name)| (study == Study::Parity && arm == parent).then_some(name))
}

pub(crate) fn proxy(run: bool) -> CausalLmResult<Value> {
    compare(run, Study::Proxy)
}

pub(crate) fn competition(run: bool) -> CausalLmResult<Value> {
    compare(run, Study::Competition)
}

pub(crate) fn report(run: bool) -> CausalLmResult<Value> {
    compare(run, Study::Alignment)
}

pub(super) fn balance(base: &[Row], train: &mut Vec<Row>, orders: &mut [Order]) {
    let n = train.len();
    train.extend(expand(base, false));
    for order in orders {
        order.indices = order
            .indices
            .chunks_exact(BATCH_ROWS)
            .flat_map(|batch| batch.iter().copied().chain(batch.iter().map(|i| n + i)))
            .collect();
    }
}

pub(super) fn describe(plan: &mut Value, study: Study) {
    plan["direction_fit_predictions"] = json!(3 * plan["fit_indices"].as_array().unwrap().len());
    if study == Study::Parity {
        plan["schema"] = json!("st.query_compass_parity.v1");
        plan["ablations"] = json!(ABLATIONS);
        let names: Vec<_> = PARITY_FITS
            .into_iter()
            .flat_map(|arm| std::iter::once(arm).chain(ablation(study, arm)))
            .collect();
        plan["arms"] = json!(names);
        plan["primary"] = json!("In each order vs amplitude and radial_even, radial_odd must lower high-q conflict past NLL, not increase high-q current or overall conflict NLL and not lose complete quartets on either split. High q is 1.2. Removal is secondary.");
        return;
    }
    if study == Study::Proxy {
        plan["schema"] = json!("st.query_compass_proxy.v1");
        plan["arms"].as_array_mut().unwrap().push(json!("proxy"));
        plan["proxy"] = json!({"parent":"amplitude", "map":PROXY_MAP, "updates":0});
        plan["primary"] = json!("Against the frozen proxy in every order: amplitude must lower conflict NLL and lose no complete quartets on either split. Check matched q=1 predictions. Independently trained square is secondary.");
        return;
    }
    if study == Study::Competition {
        plan["schema"] = json!("st.query_compass_competition.v1");
        plan["primary"] = json!("Versus each control: more complete conflict quartets in total, no fewer complete quartets on either split in any order. Report full NLL separately.");
        return;
    }
    plan["schema"] = json!("st.query_compass_alignment.v1");
    plan["primary"]=json!("Within every order, signed must lower agreement NLL vs direction and magnitude, with no lost complete quartets on either split and no increase in conflict NLL. Additive isolates the interaction separately.");
}

pub(super) fn fit(
    start: &QueryGeometryBlend,
    train: &[Row],
    arms: &[&str],
) -> CausalLmResult<Vec<QueryGeometryBlend>> {
    let rows = discovery::fit_rows(train, false);
    let scalar = start.fit_query_directions(&rows, [rows.len() / 5, 5], PAIR)?;
    arms.iter()
        .map(|&name| {
            if name == "direction" {
                Ok(scalar.clone())
            } else {
                scalar.with_value_alignment(QueryValueAlignment::parse(name)?)
            }
        })
        .collect()
}

#[test]
fn matching_and_opposing_banks_share_every_batch() {
    let base = samples(1, 0..2);
    let mut orders = schedule(base.len());
    let mut train = expand(&base, true);
    let inputs = discovery::fit_rows(&train, false);
    balance(&base, &mut train, &mut orders);
    assert_eq!(inputs, discovery::fit_rows(&train, false));
    for order in orders {
        assert_eq!(order.indices.len(), 8192);
        for batch in order.indices.chunks_exact(2 * BATCH_ROWS) {
            for i in 0..BATCH_ROWS {
                let a = train[batch[i]];
                let b = train[batch[BATCH_ROWS + i]];
                assert_eq!(a[..3], b[..3]);
                assert_eq!(a[3].abs_diff(b[3]), PRESSURE_Q.len());
                assert_eq!(a[4] ^ b[4], if i & 2 == 0 { 0 } else { SYMBOLS });
            }
        }
    }
}
