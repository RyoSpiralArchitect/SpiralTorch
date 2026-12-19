use super::*;
use crate::query_mixture::{MetricPairPlan, ProjectedRouter};

fn pair() -> ProjectedRouter {
    MetricPairPlan::new([1, 1, 2, 1], -1.)
        .unwrap()
        .project(&[-0., 0.75], &[-0.], vec![0.; 4], None)
        .unwrap()
}

#[test]
fn raw_channels_cannot_impersonate_metric_parameters() {
    let metric = pair();
    let raw = ProjectedRouter::new(metric.mixture().spec(), &[0.; 8], vec![0.; 4], None).unwrap();
    let g = raw.backward(&[0., 0., 1., 0.]).unwrap();
    assert!(matches!(
        g.metric_gradients(),
        Err(MetricPairLearningError::MissingMetric)
    ));
    assert_eq!(g.sgd_shared_logits(0.1).unwrap(), [0., 0.]);
}

#[test]
fn checks_the_candidate_ball_and_never_mutates_the_source() {
    let grad = pair()
        .backward(&[0., 0., 1., 0.])
        .unwrap()
        .metric_gradients()
        .unwrap();
    assert!(grad.curvature() > 0.);
    for rate in [-1., 1e-100, f64::INFINITY, f64::NAN] {
        assert!(grad.sgd(rate, 0., 0.).is_err());
        assert!(grad.sgd(0., rate, 0.).is_err());
        assert!(grad.sgd(0., 0., rate).is_err());
    }
    for result in [grad.sgd(1., 0., 0.), grad.sgd(0., 0., 10.)] {
        assert!(matches!(
            result,
            Err(MetricPairLearningError::Geometry(PoincareError::Domain))
        ));
    }
    let opposite = pair()
        .backward(&[0., 0., -1., 0.])
        .unwrap()
        .metric_gradients()
        .unwrap();
    assert!(matches!(
        opposite.sgd(0., 0., 10.),
        Err(MetricPairLearningError::Geometry(PoincareError::Curvature))
    ));
    let next = grad.sgd(0., 0., 0.).unwrap();
    assert_eq!(next.coordinates[0].to_bits(), (-0f32).to_bits());
    assert_eq!(next.raw_gain[0].to_bits(), (-0f32).to_bits());
    assert_eq!(next.coordinates[1], 0.75);
    assert_eq!(next.curvature, -1.);
    let only_gain = grad.sgd(0., 0.1, 0.).unwrap();
    assert_eq!(only_gain.coordinates, next.coordinates);
    assert_eq!(only_gain.curvature, next.curvature);
    assert!(only_gain.raw_gain[0] > 0.);
}

#[test]
fn read_and_frozen_pullbacks_retain_the_same_metric_provenance() {
    let read = pair()
        .causal_plan(1, 0, 1)
        .unwrap()
        .forward(vec![1.; 2], vec![0.; 2], vec![1., 0.])
        .unwrap();
    let g = read
        .backward(&[0., 1.])
        .unwrap()
        .router
        .metric_gradients()
        .unwrap();
    let frozen = read
        .backward_router(&[0., 1.])
        .unwrap()
        .metric_gradients()
        .unwrap();
    assert_eq!(g.coordinates(), frozen.coordinates());
    assert_eq!(g.raw_gain(), frozen.raw_gain());
    assert_eq!(g.curvature(), frozen.curvature());
    let update = g.sgd(0.01, 0.01, 0.01).unwrap();
    let next = MetricPairPlan::new([1, 1, 2, 1], update.curvature)
        .unwrap()
        .project(&update.coordinates, &update.raw_gain, vec![0.; 4], None)
        .unwrap()
        .causal_plan(1, 0, 1)
        .unwrap()
        .forward(vec![1.; 2], vec![0.; 2], vec![1., 0.])
        .unwrap();
    assert!(next.output()[1] < read.output()[1]);
}
