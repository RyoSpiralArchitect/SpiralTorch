// SPDX-License-Identifier: AGPL-3.0-or-later
//! Synthetic positive control for a learned query-geometry switch.
//! See docs/query_geometry_cue.md. Run with --plan or --run.
mod angle;
mod axis;
mod balance;
mod directions;
mod fixture;
mod frame;
mod metric;
mod oblique;
mod paired;
mod pivot;
mod score;
mod strata;
mod tilt;

use fixture::{Fixture, Order, Row, WIDTH};
use score::{evaluate, Evaluation};
use serde::Serialize;
use serde_json::json;
use st_nn::causal_lm::{CausalLmResult, NativeCausalLm, QueryGeometryConfig, QueryGeometryRouter};

const DECAY: f32 = 0.875;
const RATE: f64 = 0.25;
const BATCH: usize = 4;

fn config(decay: f32) -> QueryGeometryConfig {
    QueryGeometryConfig {
        layer: 0,
        curvature: -1.,
        radius: 0.96,
        raw_gain: 2.,
        decay,
    }
}

fn fresh(model: &NativeCausalLm, decay: f32) -> CausalLmResult<QueryGeometryRouter> {
    model.query_geometry(config(decay), vec![0.; WIDTH + 1])
}

fn batch<const N: usize>(train: &[[usize; N]], indices: &[usize]) -> (Vec<usize>, Vec<i64>) {
    let mut ids = Vec::with_capacity(N * indices.len());
    let mut labels = vec![-100; N * indices.len()];
    for (i, &index) in indices.iter().enumerate() {
        ids.extend_from_slice(&train[index]);
        labels[N * (i + 1) - 1] = train[index][N - 1] as i64;
    }
    (ids, labels)
}

#[derive(Serialize)]
struct Arm {
    parameters: Vec<f32>,
    train_losses: Vec<f32>,
    evaluation: Evaluation,
}

fn measure(
    model: &NativeCausalLm,
    gate: &QueryGeometryRouter,
    test: &[Row],
    train_losses: Vec<f32>,
) -> CausalLmResult<Arm> {
    Ok(Arm {
        parameters: gate.parameters().to_vec(),
        train_losses,
        evaluation: evaluate(model, Some(gate), test)?,
    })
}

fn train(
    model: &NativeCausalLm,
    fixture: &Fixture,
    order: &Order,
    decay: f32,
    intercept_only: bool,
) -> CausalLmResult<Arm> {
    let (gate, losses) = fit(fresh(model, decay)?, &fixture.train, order, intercept_only)?;
    measure(model, &gate, &fixture.test, losses)
}

fn fit<const N: usize>(
    gate: QueryGeometryRouter,
    rows: &[[usize; N]],
    order: &Order,
    intercept_only: bool,
) -> CausalLmResult<(QueryGeometryRouter, Vec<f32>)> {
    fit_at_rate(gate, rows, order, intercept_only, RATE)
}

fn fit_at_rate<const N: usize>(
    mut gate: QueryGeometryRouter,
    rows: &[[usize; N]],
    order: &Order,
    intercept_only: bool,
    rate: f64,
) -> CausalLmResult<(QueryGeometryRouter, Vec<f32>)> {
    let mut losses = Vec::new();
    assert_eq!(order.indices.len(), rows.len());
    assert_eq!(rows.len() % BATCH, 0);
    for indices in order.indices.chunks_exact(BATCH) {
        let (ids, labels) = batch(rows, indices);
        let loss = gate.loss_gradients(&ids, [BATCH, N], Some(&labels))?;
        if loss.target_tokens != BATCH || !loss.loss.is_finite() {
            return Err("expected one finite answer loss per row".into());
        }
        losses.push(loss.loss);
        gate = if intercept_only {
            loss.sgd_intercepts(rate)?
        } else {
            loss.sgd(rate)?
        };
    }
    Ok((gate, losses))
}

#[derive(Serialize)]
struct Comparison {
    seed: u64,
    intercept: Arm,
    previous_only: Arm,
    dynamic: Arm,
    history_removed: Arm,
    advantage_nats: f64,
    passed: bool,
}

fn run(model: &NativeCausalLm, fixture: &Fixture) -> CausalLmResult<serde_json::Value> {
    let ordinary = evaluate(model, None, &fixture.test)?;
    let equal = evaluate(model, Some(&fresh(model, DECAY)?), &fixture.test)?;
    let mut comparisons = Vec::new();
    for order in &fixture.orders {
        let intercept = train(model, fixture, order, DECAY, true)?;
        let previous_only = train(model, fixture, order, 0., false)?;
        let dynamic = train(model, fixture, order, DECAY, false)?;
        // Do not refit: change only the retained history at inference.
        let short = model.query_geometry(config(0.), dynamic.parameters.clone())?;
        let history_removed = measure(model, &short, &fixture.test, vec![])?;
        let controls = [
            &ordinary,
            &equal,
            &intercept.evaluation,
            &previous_only.evaluation,
            &history_removed.evaluation,
        ];
        let d = &dynamic.evaluation;
        let advantage_nats = controls
            .iter()
            .map(|e| e.mean_nll)
            .fold(f64::INFINITY, f64::min)
            - d.mean_nll;
        let passed = d.unique >= 22
            && d.complete_pairs >= 10
            && advantage_nats >= 0.10
            && controls.iter().all(|e| e.complete_pairs == 0);
        comparisons.push(Comparison {
            seed: order.seed,
            intercept,
            previous_only,
            dynamic,
            history_removed,
            advantage_nats,
            passed,
        });
    }
    Ok(json!({
        "ordinary":ordinary, "equal":equal, "comparisons":comparisons,
        "passed":comparisons.iter().all(|c|c.passed)
    }))
}

fn main() -> CausalLmResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [flag] = args.as_slice() {
        use paired::blend::pressure::compass::{self, Study};
        match flag.as_str() {
            "--compass-parity-plan" | "--compass-parity-run" => {
                return emit(
                    &paired::blend::pressure::payload::switch::alignment::parity(
                        flag == "--compass-parity-run",
                    )?,
                );
            }
            "--compass-proxy-plan" | "--compass-proxy-run" => {
                return emit(&paired::blend::pressure::payload::switch::alignment::proxy(
                    flag == "--compass-proxy-run",
                )?);
            }
            "--compass-competition-plan" | "--compass-competition-run" => {
                return emit(
                    &paired::blend::pressure::payload::switch::alignment::competition(
                        flag == "--compass-competition-run",
                    )?,
                );
            }
            "--compass-alignment-plan" | "--compass-alignment-run" => {
                return emit(
                    &paired::blend::pressure::payload::switch::alignment::report(
                        flag == "--compass-alignment-run",
                    )?,
                );
            }
            "--compass-discovery-plan" | "--compass-discovery-run" => {
                return emit(
                    &paired::blend::pressure::payload::switch::discovery::report(
                        flag == "--compass-discovery-run",
                    )?,
                );
            }
            "--compass-switch-plan" | "--compass-switch-run" => {
                return emit(&paired::blend::pressure::payload::switch::report(
                    flag == "--compass-switch-run",
                )?);
            }
            "--compass-self-plan" | "--compass-self-run" => {
                return emit(&paired::blend::pressure::payload::self_channel(
                    flag == "--compass-self-run",
                )?);
            }
            "--compass-payload-plan" | "--compass-payload-run" => {
                return emit(&paired::blend::pressure::payload::report(
                    flag == "--compass-payload-run",
                )?)
            }
            "--compass-plan" | "--compass-run" => {
                return emit(&compass::report(flag == "--compass-run", Study::Standard)?)
            }
            "--compass-split-plan" | "--compass-split-run" => {
                return emit(&compass::report(
                    flag == "--compass-split-run",
                    Study::Split,
                )?)
            }
            "--compass-odd-plan" | "--compass-odd-run" => {
                return emit(&compass::report(flag == "--compass-odd-run", Study::Odd)?)
            }
            "--compass-diagonal-plan" | "--compass-diagonal-run" => {
                return emit(&compass::report(
                    flag == "--compass-diagonal-run",
                    Study::Diagonal,
                )?)
            }
            _ => {}
        }
    }
    if args == ["--expert-gain-plan"] {
        return emit(&paired::blend::pressure::expert_gain::plan()?);
    }
    if let [flag, fit] = args.as_slice() {
        if flag == "--switch-run" {
            return emit(&paired::blend::switch::report(Some(fit))?);
        }
        use paired::blend::pressure::payload::switch::frozen::{compare, Experiment};
        let experiment = match flag.as_str() {
            "--compass-mass-plan" | "--compass-mass-run" => Some(Experiment::Mass),
            "--compass-cross-plan" | "--compass-cross-run" => Some(Experiment::Cross),
            _ => None,
        };
        if let Some(kind) = experiment {
            return emit(&compare(
                std::io::stdin().lock(),
                fit,
                flag.ends_with("-run"),
                kind,
            )?);
        }
        if flag == "--compass-frozen-score" {
            return emit(
                &paired::blend::pressure::payload::switch::frozen::metrics::score(
                    std::io::stdin().lock(),
                    fit,
                )?,
            );
        }
        if matches!(
            flag.as_str(),
            "--compass-frozen-plan" | "--compass-frozen-run"
        ) {
            return emit(&paired::blend::pressure::payload::switch::frozen::report(
                std::io::stdin().lock(),
                fit,
                flag == "--compass-frozen-run",
            )?);
        }
        if flag == "--expert-gain-run" {
            return emit(&paired::blend::pressure::expert_gain::run(
                std::io::stdin().lock(),
                std::fs::File::open(fit)?,
            )?);
        }
    }
    if args == ["--key-margin-plan"] {
        return emit(&paired::blend::pressure::key_margin::plan()?);
    }
    if let [flag, fit] = args.as_slice() {
        if flag == "--key-margin-run" {
            return emit(&paired::blend::pressure::key_margin::run(
                std::io::stdin().lock(),
                std::fs::File::open(fit)?,
            )?);
        }
    }
    if args == ["--log-risk-plan"] {
        return emit(&paired::blend::pressure::log_risk::plan()?);
    }
    if args == ["--log-risk-run"] {
        return emit(&paired::blend::pressure::log_risk::run(
            std::io::stdin().lock(),
        )?);
    }
    if args == ["--gram-plan"] {
        return emit(&paired::blend::pressure::gram::plan()?);
    }
    if args == ["--gram-run"] {
        return emit(&paired::blend::pressure::gram::run(
            std::io::stdin().lock(),
        )?);
    }
    if args == ["--quadratic-plan"] {
        return emit(&paired::blend::pressure::quadratic::plan()?);
    }
    if args == ["--quadratic-run"] {
        return emit(&paired::blend::pressure::quadratic::run(
            std::io::stdin().lock(),
        )?);
    }
    if args == ["--teaching-plan"] {
        return emit(&paired::blend::pressure::teaching::plan()?);
    }
    if args == ["--teaching-run"] {
        return emit(&paired::blend::pressure::teaching::run(
            std::io::stdin().lock(),
        )?);
    }
    if args == ["--selection-plan"] {
        return emit(&paired::blend::pressure::selection::plan()?);
    }
    if args == ["--selection-run"] {
        return emit(&paired::blend::pressure::selection::replay(
            std::io::stdin().lock(),
        )?);
    }
    if args == ["--adapter-plan"] || args == ["--adapter-run"] {
        return emit(&paired::blend::pressure::adapter::report(
            args == ["--adapter-run"],
        )?);
    }
    if args == ["--slope-plan"] || args == ["--slope-run"] {
        return emit(&paired::blend::pressure::slope_report(
            args == ["--slope-run"],
        )?);
    }
    if args == ["--rms-plan"] || args == ["--rms-run"] {
        return emit(&paired::blend::pressure::rms_report(args == ["--rms-run"])?);
    }
    if args == ["--residual-plan"] || args == ["--residual-run"] {
        return emit(&paired::blend::pressure::residual_report(
            args == ["--residual-run"],
        )?);
    }
    if args == ["--pressure-plan"] || args == ["--pressure-run"] {
        return emit(&paired::blend::pressure::report(
            args == ["--pressure-run"],
        )?);
    }
    if args == ["--assignment-plan"] || args == ["--assignment-run"] {
        return emit(&paired::blend::assignment::report(
            args == ["--assignment-run"],
        )?);
    }
    if args == ["--switch-plan"] {
        return emit(&paired::blend::switch::report(None)?);
    }
    if args == ["--switch-run"] {
        return Err("--switch-run requires the trusted blend report SHA-256".into());
    }
    if args == ["--blend-plan"] || args == ["--blend-run"] {
        return emit(&paired::blend::report(args == ["--blend-run"])?);
    }
    if args == ["--paired-plan"] || args == ["--paired-run"] {
        return emit(&paired::report(args == ["--paired-run"])?);
    }
    if args == ["--oblique-plan"] || args == ["--oblique-run"] {
        let out = oblique::report(args == ["--oblique-run"])?;
        emit(&out)?;
        if out.get("failure").is_some() {
            return Err("incomplete oblique comparison; see failure in JSON output".into());
        }
        return Ok(());
    }
    if args == ["--directions-plan"] || args == ["--directions-run"] {
        let out = directions::report(args == ["--directions-run"])?;
        emit(&out)?;
        if out.get("failure").is_some() {
            return Err("incomplete directions comparison; see failure in JSON output".into());
        }
        return Ok(());
    }
    if args == ["--pivot-plan"] || args == ["--pivot-run"] {
        let out = pivot::report(args == ["--pivot-run"])?;
        emit(&out)?;
        if out.get("failure").is_some() {
            return Err("incomplete pivot comparison; see failure in JSON output".into());
        }
        return Ok(());
    }
    if args == ["--metric-plan"] || args == ["--metric-run"] {
        let out = metric::report(args == ["--metric-run"])?;
        emit(&out)?;
        if out.get("failure").is_some() {
            return Err("incomplete metric comparison; see failure in JSON output".into());
        }
        return Ok(());
    }
    if args == ["--tilt-plan"] || args == ["--tilt-run"] {
        return emit(&tilt::report(args == ["--tilt-run"])?);
    }
    if args == ["--strata-plan"] || args == ["--strata-run"] {
        return emit(&strata::report(args == ["--strata-run"])?);
    }
    if args == ["--balance-plan"] || args == ["--balance-run"] {
        return emit(&balance::report(args == ["--balance-run"])?);
    }
    if args == ["--angle-plan"] || args == ["--angle-run"] {
        return emit(&angle::report(args == ["--angle-run"])?);
    }
    if args == ["--frame-plan"] || args == ["--frame-run"] {
        return emit(&frame::report(args == ["--frame-run"])?);
    }
    if args == ["--axis-plan"] || args == ["--axis-run"] {
        return emit(&axis::report(args == ["--axis-run"])?);
    }
    if args != ["--plan"] && args != ["--run"] {
        return Err(
            "use --plan/--run or the axis-, frame-, angle-, balance-, strata-, tilt-, metric-, pivot-, directions-, paired-, blend-, switch-, assignment-, pressure-, residual-, rms-, slope-, adapter-, selection- or oblique-prefixed variants"
                .into(),
        );
    }
    let (model, fixture) = fixture::build()?;
    let cfg = config(DECAY);
    let mut out = json!({"plan":{
        "fixture":fixture, "batch":BATCH, "rate":RATE, "epochs":1,
        "layer":cfg.layer,"curvature":cfg.curvature,"radius":cfg.radius,
        "raw_gain":cfg.raw_gain,"decay":cfg.decay,"short_decay":0,
        "initial_parameters":fresh(&model,DECAY)?.parameters(),
        "controls":["ordinary","equal","intercept","previous_only","history_removed"],
        "updates":216,"predictions":336,
    }});
    if args == ["--run"] {
        out["result"] = run(&model, &fixture)?;
    }
    emit(&out)
}

fn emit(out: &serde_json::Value) -> CausalLmResult<()> {
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer(&mut stdout, out)?;
    std::io::Write::write_all(&mut stdout, b"\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_answers_are_supervised_in_shuffled_order() {
        let rows = [[18, 6, 13, 20, 0], [19, 6, 13, 20, 1]];
        let (ids, labels) = batch(&rows, &[1, 0]);
        assert_eq!(ids, [19, 6, 13, 20, 1, 18, 6, 13, 20, 0]);
        assert_eq!(
            labels,
            [-100, -100, -100, -100, 1, -100, -100, -100, -100, 0]
        );
    }
}
