// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fork a learned radial selector and train only the added key column.
use super::*;

const CONTINUE: [&str; 2] = ["radial_continue", "signed_continue"];
const KEY_ONLY: [&str; 2] = ["magnitude_key_only", "signed_key_only"];

pub fn report(run: bool) -> CausalLmResult<Value> {
    compare(run, study())
}

pub(super) fn study() -> Study {
    Study {
        schema: "st.query_key_adapter.v1",
        distance: 2,
        controls: &["radial", CONTINUE[0], CONTINUE[1], KEY_ONLY[0]],
        candidate: KEY_ONLY[1],
    }
}

pub(super) fn describe(plan: &mut Value) {
    plan["initial"] = json!({
        "experts":"zeros", "radial":"zeros", "parent":"radial",
        "new_key_slopes":"zeros", "second_epoch":"repeat the same order",
        "all_parameters":CONTINUE, "key_only":KEY_ONLY
    });
}

// Never seed a continuation from the preceding branch's final parameters.
pub(super) fn restore_anchor(
    model: &NativeCausalLm,
    saved: &[Snapshot],
) -> CausalLmResult<QueryGeometryBlend> {
    let (bytes, id) = saved.first().ok_or("missing trained radial checkpoint")?;
    let radial = model.restore_query_blend(bytes, id)?;
    if radial.feature_kind() != "radial" {
        return Err("expected radial checkpoint before branching".into());
    }
    Ok(radial)
}

pub(super) fn check_frozen(
    child: &QueryGeometryBlend,
    parent: &QueryGeometryBlend,
) -> CausalLmResult<()> {
    let stripped = child.without_key_residual()?;
    if stripped.parameters().len() != parent.parameters().len()
        || stripped
            .parameters()
            .iter()
            .zip(parent.parameters())
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err("key-only step changed a radial coefficient".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branches_share_the_radial_curriculum_and_count_the_warmup_once() -> CausalLmResult<()> {
        let earlier = super::super::slope_report(false)?;
        let new = report(false)?;
        assert!(new.get("ordinary").is_none() && new.get("trials").is_none());
        let plan = &new["plan"];
        for key in [
            "archive_sha256",
            "train",
            "test",
            "orders",
            "batch",
            "step",
            "pair_mix",
            "donors",
        ] {
            assert_eq!(earlier["plan"][key], plan[key]);
        }
        assert_eq!(
            plan["selectors"],
            json!([
                "radial",
                "radial_continue",
                "signed_continue",
                "magnitude_key_only",
                "signed_key_only"
            ])
        );
        assert_eq!(plan["initial"]["parent"], "radial");
        assert!(plan.get("rms_damping").is_none());
        assert_eq!(plan["updates"], 1152);
        assert_eq!(plan["predictions"], 35712);
        Ok(())
    }

    #[test]
    fn branching_uses_the_first_checkpoint_and_rejects_joint_drift() -> CausalLmResult<()> {
        let (model, _, _) = fixture::pressure_decoder()?;
        let [a, b, c] = bind(&model, None)?;
        let radial = a.blend(&b, &c, vec![0.; 6])?;
        let changed = a.blend(&b, &c, vec![0.25; 6])?;
        assert!(restore_anchor(&model, &[]).is_err());
        let saved = [radial.checkpoint()?, changed.checkpoint()?];
        let anchor = restore_anchor(&model, &saved)?;
        let child = radial.with_key_residual(&[1., 2., 3.], false)?;
        check_frozen(&child, &anchor)?;
        assert!(check_frozen(&child, &changed).is_err());
        assert!(restore_anchor(&model, &[child.checkpoint()?]).is_err());
        Ok(())
    }
}
