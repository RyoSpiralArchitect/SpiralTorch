//! Turn a training ray only when a declared calibration margin needs it.
use super::super::common_direction::{
    active, normalize, search_normalized, CertifiedRay, DirectionRefusal, Search, COSINE_FLOOR,
    MAX_SEARCH_STEPS,
};
use super::*;
use crate::causal_lm::common_geometry::hull::{dot, norm};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmBoundRoleReleaseCalibrationStatus {
    NoTrainingDirection,
    NoActiveCalibration,
    Direct,
    Turned,
    AnchorUnresolved,
    AnchorBelowFloor,
    TurnUnresolved,
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleReleaseCalibrationReport {
    pub status: CausalLmBoundRoleReleaseCalibrationStatus,
    pub active_lanes: usize,
    pub min_cosine: f64,
    pub original_min_calibration_cosine: Option<f64>,
    pub anchor_min_calibration_cosine: Option<f64>,
    /// Continuous ray only. The rounded margin checks still own acceptance.
    pub certified_min_calibration_cosine: Option<f64>,
    pub anchor_search_steps: Option<usize>,
    pub anchor_mix: Option<f64>,
}

fn min_cosine(unit_lanes: &[Vec<f64>], direction: &[f64], length: f64) -> f64 {
    unit_lanes
        .iter()
        .filter(|g| active(g))
        .map(|g| (dot(g, direction) / length).clamp(-1., 1.))
        .fold(f64::INFINITY, f64::min)
}

pub(super) fn calibrated_direction(
    mut training: Vec<Vec<f64>>,
    mut calibration: Vec<Vec<f64>>,
    floor: f64,
) -> CausalLmResult<(Search, CausalLmBoundRoleReleaseCalibrationReport)> {
    use CausalLmBoundRoleReleaseCalibrationStatus::*;
    if !(0. < floor && floor < 1.) {
        return Err(
            "release calibration cosine floor must be strictly between zero and one".into(),
        );
    }
    normalize(&mut training)?;
    normalize(&mut calibration)?;
    calibration.retain(|g| active(g));
    let mut search = search_normalized(&training, MAX_SEARCH_STEPS);
    let mut report = CausalLmBoundRoleReleaseCalibrationReport {
        status: NoTrainingDirection,
        active_lanes: calibration.len(),
        min_cosine: floor,
        original_min_calibration_cosine: None,
        anchor_min_calibration_cosine: None,
        certified_min_calibration_cosine: None,
        anchor_search_steps: None,
        anchor_mix: None,
    };
    let Ok(direct) = &search.ray else {
        return Ok((search, report));
    };
    if calibration.is_empty() {
        report.status = NoActiveCalibration;
        return Ok((search, report));
    }
    if calibration[0].len() != direct.vector.len() {
        return Err("release calibration and training gradient widths differ".into());
    }
    let original = min_cosine(&calibration, &direct.vector, direct.length);
    report.original_min_calibration_cosine = Some(original);
    if original > floor {
        report.status = Direct;
        report.certified_min_calibration_cosine = Some(original);
        report.anchor_mix = Some(0.);
        return Ok((search, report));
    }

    let n = training.len();
    training.extend(calibration);
    let anchor = search_normalized(&training, MAX_SEARCH_STEPS);
    report.anchor_search_steps = Some(anchor.steps);
    let Ok(anchor) = anchor.ray else {
        report.status = AnchorUnresolved;
        search.ray = Err(DirectionRefusal::DirectionUnresolved);
        return Ok((search, report));
    };
    let (train, cal) = training.split_at(n);
    let anchor_min = min_cosine(cal, &anchor.vector, anchor.length);
    report.anchor_min_calibration_cosine = Some(anchor_min);
    if anchor_min <= floor {
        report.status = AnchorBelowFloor;
        search.ray = Err(DirectionRefusal::DirectionUnresolved);
        return Ok((search, report));
    }
    let mut boundary = 0f64;
    for g in cal {
        let a = dot(g, &direct.vector) / direct.length;
        let b = dot(g, &anchor.vector) / anchor.length;
        if a < floor {
            boundary = boundary.max((floor - a) / (b - a));
        }
    }
    // The segment joins two unit vectors. Its norm is at most one, so
    // normalizing keeps every positive affine lower bound. Use an interior point.
    let mix = boundary + 0.5 * (1. - boundary);
    let vector: Vec<f64> = direct
        .vector
        .iter()
        .zip(&anchor.vector)
        .map(|(&a, &b)| (1. - mix) * a / direct.length + mix * b / anchor.length)
        .collect();
    let length = norm(&vector);
    let a = min_cosine(train, &vector, length);
    let b = min_cosine(cal, &vector, length);
    if !(length > 0. && length.is_finite() && a > COSINE_FLOOR && b > floor) {
        report.status = TurnUnresolved;
        search.ray = Err(DirectionRefusal::DirectionUnresolved);
        return Ok((search, report));
    }
    search.ray = Ok(CertifiedRay {
        vector,
        length,
        min_cosine: a,
    });
    report.status = Turned;
    report.anchor_mix = Some(mix);
    report.certified_min_calibration_cosine = Some(b);
    Ok((search, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_turns_with_a_margin_and_does_not_replace_a_safe_ray() {
        let train = vec![vec![5., 0.]];
        let (turned, witness) =
            calibrated_direction(train.clone(), vec![vec![-0.2, 1.]], 0.1).unwrap();
        assert_eq!(
            witness.status,
            CausalLmBoundRoleReleaseCalibrationStatus::Turned
        );
        let r = turned.ray.unwrap();
        assert!(r.vector[0] > 0. && r.vector[1] > 0.);
        assert!(witness.original_min_calibration_cosine.unwrap() < 0.);
        assert!(witness.certified_min_calibration_cosine.unwrap() > 0.1);
        assert!(witness.anchor_mix.unwrap() > 0.);
        assert_eq!(turned.active_lanes, 1);
        let (direct, witness) = calibrated_direction(train, vec![vec![1., 0.]], 0.1).unwrap();
        assert_eq!(
            witness.status,
            CausalLmBoundRoleReleaseCalibrationStatus::Direct
        );
        assert_eq!(witness.anchor_search_steps, None);
        assert_eq!(direct.ray.unwrap().vector, [1., 0.]);
    }

    #[test]
    fn calibration_refuses_an_opposite_anchor_or_an_unmet_floor() {
        let train = vec![vec![1., 0.]];
        let (opposite, report) =
            calibrated_direction(train.clone(), vec![vec![-1., 0.]], 0.1).unwrap();
        assert!(opposite.ray.is_err());
        assert_eq!(
            report.status,
            CausalLmBoundRoleReleaseCalibrationStatus::AnchorUnresolved
        );
        let (high, report) = calibrated_direction(train.clone(), vec![vec![0., 1.]], 0.99).unwrap();
        assert!(high.ray.is_err());
        assert_eq!(
            report.status,
            CausalLmBoundRoleReleaseCalibrationStatus::AnchorBelowFloor
        );
        let (muted, report) = calibrated_direction(train, vec![vec![0., 0.]], 0.1).unwrap();
        assert!(muted.ray.is_ok());
        assert_eq!(
            report.status,
            CausalLmBoundRoleReleaseCalibrationStatus::NoActiveCalibration
        );
    }
}
