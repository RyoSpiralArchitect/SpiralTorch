use super::*;

/// Where the prefix-derived displacement `s * role` enters the frozen readout.
/// Only the shared cue always goes through the keyed history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmRoleSite {
    History,
    Residual,
    Normalized,
}

impl CausalLmRoleSite {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "history" => Ok(Self::History),
            "residual" => Ok(Self::Residual),
            "normalized" => Ok(Self::Normalized),
            _ => Err("role site must be history, residual or normalized".into()),
        }
    }
}

/// Derivatives of the raw preferred-minus-alternative logit, not of a probability.
#[derive(Debug, Serialize)]
pub struct CausalLmRoleMarginGradient {
    pub site: CausalLmRoleSite,
    pub tokens: [usize; 2],
    /// Losslessly widened so JSON clients receive the same two f32 values as inference.
    pub logits: [f64; 2],
    pub margin: f64,
    pub shared_gradient: Vec<f64>,
    pub role_gradient: Vec<f64>,
}

fn shift(row: &mut Tensor, d: &[f32], s: f32) -> CausalLmResult<()> {
    if s != 0. && d.iter().any(|&x| x != 0.) {
        for (y, &x) in row.data_mut().iter_mut().zip(d) {
            if x != 0. {
                *y = x.mul_add(s, *y);
                if !y.is_finite() {
                    return Err("nonfinite shifted role readout".into());
                }
            }
        }
    }
    Ok(())
}

struct RoleProjection<'a> {
    query: Cow<'a, [f32]>,
    residual: Tensor,
    logits: Tensor,
}

impl NativeCausalLmKeyedReadout {
    fn role_project_at<'a>(
        &self,
        b: &'a [f32],
        d: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<RoleProjection<'a>> {
        let s = self.role_route()?.scale;
        if site == CausalLmRoleSite::History {
            let q = self.role_query(b, d)?;
            let (residual, logits) = self.project(&q, gain)?;
            return Ok(RoleProjection {
                query: Cow::Owned(q),
                residual,
                logits,
            });
        }
        if d.len() != self.width() || !d.iter().all(|x| x.is_finite()) {
            return Err("role must be a finite hidden-width vector".into());
        }
        let mut h = self.cued_row(b, gain)?;
        if site == CausalLmRoleSite::Residual {
            shift(&mut h, d, s)?;
        }
        let mut norm = self
            .model
            .final_norm
            .forward(&h, self.model.config.norm_epsilon)?;
        if site == CausalLmRoleSite::Normalized {
            shift(&mut norm, d, s)?;
        }
        Ok(RoleProjection {
            query: Cow::Borrowed(b),
            residual: h,
            logits: self.head_logits(&norm)?,
        })
    }

    /// Label-free inference. The role can query memory, shift the final residual,
    /// or shift the normalized row. Gain scales the history read, never a direct shift.
    pub fn role_cue_logits_at(
        &self,
        shared: &[f32],
        role: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<Vec<f32>> {
        Ok(self
            .role_project_at(shared, role, gain, site)?
            .logits
            .data()
            .to_vec())
    }

    /// Differentiate a supervised contrast at the chosen forward operating point.
    /// Neither parameters nor the prepared prefix change; reuse the learned vectors in inference.
    pub fn role_cue_margin_gradient_at(
        &self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<CausalLmRoleMarginGradient> {
        paired_token_gap::validate(
            self.model.config.vocabulary,
            tokens,
            CausalLmPairedGapObjective::Rank,
        )?;
        let p = self.role_project_at(shared, role, gain, site)?;
        let logits = tokens.map(|i| f64::from(p.logits.data()[i]));
        let s = f64::from(self.role_route()?.scale);
        let (shared_gradient, role_gradient) = self.role_site_vjp(&p, tokens, gain, s, site)?;
        if !shared_gradient
            .iter()
            .chain(&role_gradient)
            .all(|x| x.is_finite())
        {
            return Err("nonfinite role site margin derivative".into());
        }
        Ok(CausalLmRoleMarginGradient {
            site,
            tokens,
            logits,
            margin: logits[0] - logits[1],
            shared_gradient,
            role_gradient,
        })
    }

    fn role_site_vjp(
        &self,
        p: &RoleProjection<'_>,
        tokens: [usize; 2],
        gain: f32,
        s: f64,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<(Vec<f64>, Vec<f64>)> {
        let zeros = || vec![0.; self.width()];
        if gain == 0. && (s == 0. || site == CausalLmRoleSite::History) {
            return Ok((zeros(), zeros()));
        }
        let head = self.head_pullback(&self.gap_seed(tokens, 1.)?)?;
        let routed = |t: &Tensor| t.data().iter().map(|&u| s * f64::from(u)).collect();
        if gain == 0. && site == CausalLmRoleSite::Normalized {
            return Ok((zeros(), routed(&head)));
        }
        let residual = self.norm_pullback(&p.residual, &head)?;
        let db = if gain == 0. {
            zeros()
        } else {
            self.history_pullback(&p.query, &residual, gain)?
        };
        let dd = if s == 0. {
            zeros()
        } else {
            match site {
                CausalLmRoleSite::History => db.iter().map(|&g| s * g).collect(),
                CausalLmRoleSite::Residual => routed(&residual),
                CausalLmRoleSite::Normalized => routed(&head),
            }
        };
        Ok((db, dd))
    }
}
