// SPDX-License-Identifier: AGPL-3.0-or-later
//! Hold the signed interaction basis fixed and change only the direction
//! used before normalizing the global selector step.
use super::*;
use std::io::Read;
use teaching::Direction;

const ARMS: [(&str, Option<f64>); 6] = [
    ("language_interaction", None),
    ("language_rms", None),
    ("language_gram", None),
    ("crossed_interaction", Some(0.5)),
    ("crossed_rms", Some(0.5)),
    ("crossed_gram", Some(0.5)),
];

fn direction(arm: &str) -> CausalLmResult<Direction> {
    match arm {
        "language_interaction" | "crossed_interaction" => Ok(Direction::Plain),
        "language_rms" | "crossed_rms" => Ok(Direction::Diagonal),
        "language_gram" | "crossed_gram" => Ok(Direction::Gram),
        _ => Err("unknown Gram comparison arm".into()),
    }
}

pub fn plan() -> CausalLmResult<Value> {
    let source = quadratic::plan()?;
    let p = &source["plan"];
    let orders = p["orders"]
        .as_array()
        .ok_or("missing matched orders")?
        .len();
    let train = rows(1, 0..2).len() * orders;
    let test = rows(adapter::study().distance, 2..PRESSURE_Q.len()).len() * orders;
    let teachers = ARMS.iter().filter(|(_, mix)| mix.is_some()).count();
    Ok(json!({"plan":{
        "schema":"st.query_selector_gram.v1","source_plan":p["source_plan"],
        "initial":"radial with zero signed key and radius times key columns",
        "orders":p["orders"], "arms":ARMS,"batch":N,"pair_mix":PAIR,"step":STEP,
        "features":p["features"]["interaction"],"damping":RMS_DAMPING,
        "directions":{"interaction":"plain","rms":"diagonal","gram":"full"},
        "updates":train*ARMS.len()/N, "predictions":test*ARMS.len()*2,
        "language_training_rows":train*(ARMS.len()-teachers),
        "individual_teacher_rows":train*teachers*SINGLES.len(),
        "primary":"selected crossed_gram strictly beats both crossed_interaction and crossed_rms on both_pair in every order",
        "mechanism":p["mechanism"]
    }}))
}

pub fn run(reader: impl Read) -> CausalLmResult<Value> {
    teaching::compare_steps(
        reader,
        plan()?,
        &ARMS,
        |_, signed| signed.with_quadratic_residual(&[0.; 3], false),
        direction,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_batches_and_budgets_for_all_three_directions() -> CausalLmResult<()> {
        let baseline = quadratic::plan()?;
        let p = plan()?;
        assert!(p.get("trials").is_none());
        for key in [
            "source_plan",
            "orders",
            "batch",
            "pair_mix",
            "step",
            "updates",
            "predictions",
            "language_training_rows",
            "individual_teacher_rows",
            "mechanism",
        ] {
            assert_eq!(p["plan"][key], baseline["plan"][key]);
        }
        assert_eq!(
            p["plan"]["features"],
            json!(["radius", "tilt", "radius*tilt"])
        );
        for contrast in [None, Some(0.5)] {
            let rule = ARMS
                .iter()
                .filter(|(_, c)| *c == contrast)
                .map(|(name, _)| direction(name))
                .collect::<CausalLmResult<Vec<_>>>()?;
            assert!(rule == [Direction::Plain, Direction::Diagonal, Direction::Gram]);
        }
        assert!(direction("other").is_err());
        Ok(())
    }
}
