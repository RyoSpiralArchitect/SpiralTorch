// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fixed-width little-endian v1. The checksum detects damage, not authorship.
use super::*;
use sha2::{Digest, Sha256};
use std::io::Read;

const MAGIC: &[u8; 8] = b"STBC\x01\0\0\0";
const MATRIX: usize = FEATURES * FEATURES;
const SIZE: usize =
    MAGIC.len() + 1 + 8 + 32 + 4 * GATES + 8 * (MATRIX + GAINS.len() * FEATURES) + 32;
// The constant feature adds exactly 1 to A[0,0] on every labelled update.
pub(super) const MAX_OBSERVATIONS: u64 = (1_u64 << 53) - 1;

impl ByteCouncilConfig {
    fn flags(self) -> u8 {
        u8::from(self.roundtable)
            | (u8::from(self.golden) << 1)
            | (u8::from(self.desire) << 2)
            | (u8::from(self.topos) << 3)
            | (u8::from(self.blackcat) << 4)
    }

    fn from_flags(bits: u8) -> Result<Self> {
        if bits & !31 != 0 {
            return Err("unrecognized byte council flags".into());
        }
        Ok(Self {
            roundtable: bits & 1 != 0,
            golden: bits & 2 != 0,
            desire: bits & 4 != 0,
            topos: bits & 8 != 0,
            blackcat: bits & 16 != 0,
        })
    }
}

fn read<const N: usize>(data: &mut &[u8]) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    data.read_exact(&mut bytes)?;
    Ok(bytes)
}

// Let A=I+X'X and b=X'r. Since each |r_i| <= 1, every projection
// obeys (v'b)^2 <= n v'(A-I)v, not just the five coordinate axes.
// Check the small Schur complement, allowing for sequential f64 sums.
// Do not treat A[j,j]==1 as an exact zero: tiny squares may round away.
fn supported_rewards(a: &[f64; MATRIX], b: &[f64; FEATURES], n: u64) -> bool {
    if n == 0 {
        return b.iter().all(|v| *v == 0.);
    }
    let count = n as f64;
    let slack = 128. * f64::EPSILON * (count + 1.);
    let mut lower = [[0.0f64; FEATURES]; FEATURES];
    for i in 0..FEATURES {
        for j in 0..=i {
            let diagonal = if i == j { 1. } else { 0. };
            let mut residual =
                (a[i * FEATURES + j] - diagonal) / count - (b[i] / count) * (b[j] / count);
            for (&x, &y) in lower[i][..j].iter().zip(&lower[j][..j]) {
                residual -= x * y;
            }
            if !residual.is_finite() {
                return false;
            }
            lower[i][j] = if i == j {
                if residual + slack <= 0. {
                    return false;
                }
                libm::sqrt(residual + slack)
            } else {
                residual / lower[j][j]
            }
        }
    }
    true
}

fn supported_contexts(a: &[f64; MATRIX], n: u64) -> bool {
    // At one observation the off-diagonal intercept row gives the features.
    // Its diagonal also includes the unit prior, so supply x[0] explicitly.
    let x = [1., a[1], a[2], a[3], a[4]];
    if n == 1
        && a.iter().enumerate().any(|(i, &v)| {
            let (r, c) = (i / FEATURES, i % FEATURES);
            v != x[r] * x[c] + if r == c { 1. } else { 0. }
        })
    {
        return false;
    }
    let depth = a[1];
    let depth2 = a[FEATURES + 1] - 1.;
    if n < (1 << 47)
        && ((depth * DEPTH as f64).fract() != 0.
            || (depth2 * (DEPTH * DEPTH) as f64).fract() != 0.
            || depth2 < depth / (DEPTH as f64)
            || depth2 > depth
            || depth > n as f64)
    {
        return false;
    }
    // Frequency is accumulated in f32; allow its small summation error.
    for j in [1, 2, 4] {
        if a[j] > 1.001 * n as f64 || a[j] < 0. {
            return false;
        }
        for i in 0..FEATURES {
            let v = a[i * FEATURES + j];
            if (i != 3 && v < 0.) || (a[j] == 0. && v != if i == j { 1. } else { 0. }) {
                return false;
            }
        }
    }
    // A nonzero local vote always has a nonzero suffix depth.
    a[FEATURES + 2] >= a[2] / DEPTH as f64 && a[FEATURES + 2] <= a[2]
}

impl ByteCouncil {
    /// Exact size of a serialized v1 adapter, including its checksum.
    pub const CHECKPOINT_BYTES: usize = SIZE;

    fn plan_digest(&self) -> Result<[u8; 32]> {
        let plans = [
            self.schedule.above().snapshot(),
            self.schedule.here().snapshot(),
            self.schedule.beneath().snapshot(),
        ];
        Ok(Sha256::digest(serde_json::to_vec(&plans)?).into())
    }

    /// Save this adapter only. No decoder, prompts, logits, targets or RNG stream.
    /// All arms observe the same features so they share a single precision matrix.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(SIZE);
        bytes.extend_from_slice(MAGIC);
        bytes.push(self.config.flags());
        bytes.extend_from_slice(&self.observations.to_le_bytes());
        bytes.extend_from_slice(&self.plan_digest()?);
        for gate in self.gates {
            bytes.extend_from_slice(&gate.to_le_bytes());
        }
        let (precision, _) = self.arms[0].sufficient_statistics();
        for element in precision {
            bytes.extend_from_slice(&element.to_le_bytes());
        }
        for arm in &self.arms {
            let (a, b) = arm.sufficient_statistics();
            if a != precision || arm.observations() != self.arm_observations() {
                return Err("inconsistent byte council posteriors".into());
            }
            for element in b {
                bytes.extend_from_slice(&element.to_le_bytes());
            }
        }
        let checksum = Sha256::digest(&bytes);
        bytes.extend_from_slice(&checksum);
        debug_assert_eq!(bytes.len(), SIZE);
        Ok(bytes)
    }

    fn arm_observations(&self) -> u64 {
        if self.config.blackcat {
            self.observations
        } else {
            0
        }
    }

    /// Restore a complete adapter with the current CPU planner, never partial state.
    /// The caller still chooses which decoder (if any) to pair with the adapter.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != SIZE || !bytes.starts_with(MAGIC) {
            return Err("unrecognized byte council checkpoint".into());
        }
        let (payload, checksum) = bytes.split_at(SIZE - 32);
        if Sha256::digest(payload)[..] != *checksum {
            return Err("damaged byte council checkpoint".into());
        }
        let mut data = &payload[MAGIC.len()..];
        let mut model = Self::new(ByteCouncilConfig::from_flags(read::<1>(&mut data)?[0])?)?;
        model.observations = u64::from_le_bytes(read(&mut data)?);
        if model.observations > MAX_OBSERVATIONS || read::<32>(&mut data)? != model.plan_digest()? {
            return Err("incompatible byte council count or rank plan".into());
        }
        for gate in &mut model.gates {
            let value = f32::from_le_bytes(read(&mut data)?);
            if !(-1.0..=1.0).contains(&value) || (model.observations == 0 && value != *gate) {
                return Err("invalid byte council gate".into());
            }
            *gate = value;
        }
        let n = model.arm_observations();
        let mut precision = [0.0; MATRIX];
        for value in &mut precision {
            *value = f64::from_le_bytes(read(&mut data)?);
        }
        // Every feature has magnitude <= 1 apart from f32 vote summation
        // error. The generous bound avoids rejecting ordinary rounding.
        if precision[0] != 1.0 + n as f64
            || precision.iter().enumerate().any(|(i, &v)| {
                let (r, c) = (i / FEATURES, i % FEATURES);
                v != precision[c * FEATURES + r]
                    || (r == c && v < 1.0)
                    || v.abs() > 1.0 + 2.0 * n as f64
            })
            || (n == 0 && model.arms[0].sufficient_statistics().0 != precision)
        {
            return Err("invalid byte council precision".into());
        }
        // A signed longest-suffix vote requires both depth >= 1 and a
        // local hit on the same byte. Bound its absolute mass even when
        // positive and negative votes annihilate in the first moment.
        // Each nonzero local hit contributes at least 1/512; the vote
        // magnitude is < 2. Powers of two preserve the running bounds.
        let support = (2.0 * n as f64)
            .min(2.0 * DEPTH as f64 * precision[1])
            .min(2.0 * Self::MAX_WINDOW_BYTES as f64 * precision[2]);
        if !supported_contexts(&precision, n)
            || (model.config.blackcat
                && precision[1] == 0.
                && model.gates.iter().any(|&v| v != 0.25))
            || precision[3].abs() > support
            || (precision[1] == 0. && precision[2] != 0.)
            || (support == 0.
                && (0..FEATURES)
                    .any(|i| precision[3 * FEATURES + i] != if i == 3 { 1. } else { 0. }))
        {
            return Err("unsupported byte council vote moments".into());
        }
        for (arm, level) in model.arms.iter_mut().zip(GAINS) {
            let mut rewards = [0.0; FEATURES];
            for (index, v) in rewards.iter_mut().enumerate() {
                *v = f64::from_le_bytes(read(&mut data)?);
                // A[0,j] accumulates feature j. Depth, frequency and local
                // votes are nonnegative, and |tanh(reward)| never exceeds one.
                // The longest-suffix gate (3) alone can contribute either sign.
                let limit = match index {
                    0 => n as f64,
                    3 => support,
                    _ => precision[index],
                };
                if v.abs() > limit
                    || ((level == 0.0 || (precision[1] == 0. && !model.config.desire)) && *v != 0.0)
                {
                    return Err("invalid byte council reward".into());
                }
            }
            if n == 1 && (1..FEATURES).any(|i| rewards[i] != rewards[0] * precision[i]) {
                return Err("inconsistent single-observation byte council reward".into());
            }
            if !supported_rewards(&precision, &rewards, n) {
                return Err("byte council reward outside observed feature moments".into());
            }
            *arm = LinTSArm::try_from_sufficient_statistics(&precision, &rewards, n)?;
        }
        debug_assert!(data.is_empty());
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reseal(bytes: &mut [u8]) {
        let checksum = Sha256::digest(&bytes[..SIZE - 32]);
        bytes[SIZE - 32..].copy_from_slice(&checksum);
    }

    #[test]
    fn observation_limit_is_atomic_even_for_a_restored_adapter() -> Result<()> {
        // Without BlackCat the posterior counter stays at zero; a long
        // history of single-byte windows leaves all gates at their prior.
        let mut bytes = ByteCouncil::new(ByteCouncilConfig::from_flags(0)?)?.to_bytes()?;
        let count = MAGIC.len() + 1;
        bytes[count..count + 8].copy_from_slice(&MAX_OBSERVATIONS.to_le_bytes());
        reseal(&mut bytes);
        let mut model = ByteCouncil::from_bytes(&bytes)?;
        assert!(model.observe(&[1, 2, 1], &[0.; VOCAB], 1).is_err());
        assert_eq!(model.to_bytes()?, bytes);
        Ok(())
    }

    #[test]
    fn reward_must_follow_joint_moments_even_for_nonzero_features() {
        let mut a = [0.; MATRIX];
        for i in 0..FEATURES {
            a[i * FEATURES + i] = 1.;
        }
        for x in [[1., 0.5, 0.5, 0.25, 0.25], [1., 0.25, 0.25, -0.5, 0.5]] {
            for (i, v) in a.iter_mut().enumerate() {
                *v += x[i / FEATURES] * x[i % FEATURES];
            }
        }
        assert!(supported_rewards(&a, &[0., 0.25, 0.25, 0.75, -0.25], 2));
        assert!(!supported_rewards(&a, &[0., 0.25, -0.25, 0.75, -0.25], 2));
    }

    #[test]
    fn varied_realizable_statistics_round_trip() -> Result<()> {
        let mut row = [0.; VOCAB];
        for mask in [16, 17, 20, 22, 24, 31] {
            let mut model = ByteCouncil::new(ByteCouncilConfig::from_flags(mask)?)?;
            for j in 1..=64usize {
                let context: Vec<_> = (0..1 + (j * 37) % 512)
                    .map(|i| ((i * i + j * i) % 11) as u8)
                    .collect();
                row.fill(-4.);
                row[j % 11] = 0.;
                model.observe(&context, &row, (j * 7 % 11) as u8)?;
                if j.is_power_of_two() {
                    let bytes = model.to_bytes()?;
                    model = ByteCouncil::from_bytes(&bytes)?;
                    assert_eq!(model.to_bytes()?, bytes);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn positive_local_mass_does_not_imply_vote_variance() -> Result<()> {
        let mut model = ByteCouncil::new(ByteCouncilConfig::from_flags(16)?)?;
        let mut row = [-1000.; VOCAB];
        row[0] = 0.;
        for _ in 0..2 {
            model.observe(&[1, 2, 3, 2, 0, 1, 2], &row, 0)?;
        }
        let mut bytes = model.to_bytes()?;
        assert!(ByteCouncil::from_bytes(&bytes).is_ok());
        let twice = SIZE - 32 - 8 * FEATURES;
        bytes[twice + 3 * 8..twice + 4 * 8].copy_from_slice(&1.0f64.to_le_bytes());
        reseal(&mut bytes);
        assert!(ByteCouncil::from_bytes(&bytes).is_err());
        Ok(())
    }

    #[test]
    fn gate_cannot_have_learned_when_all_windows_were_unmatched() -> Result<()> {
        let mut model = ByteCouncil::new(ByteCouncilConfig::from_flags(16)?)?;
        model.observe(&[1], &[0.; VOCAB], 0)?;
        let mut bytes = model.to_bytes()?;
        let eighth = MAGIC.len() + 1 + 8 + 32 + 4 * 8;
        bytes[eighth..eighth + 4].copy_from_slice(&1.0f32.to_le_bytes());
        reseal(&mut bytes);
        assert!(ByteCouncil::from_bytes(&bytes).is_err());
        Ok(())
    }

    #[test]
    fn no_signed_vote_reward_without_a_matching_suffix() -> Result<()> {
        let mut model = ByteCouncil::new(ByteCouncilConfig::from_flags(16)?)?;
        for _ in 0..2 {
            model.observe(&[1], &[0.; VOCAB], 0)?;
        }
        let mut bytes = model.to_bytes()?;
        assert!(ByteCouncil::from_bytes(&bytes).is_ok());
        let vote = SIZE - 32 - 8 * GAINS.len() * FEATURES + 8 * 3;
        bytes[vote..vote + 8].copy_from_slice(&1.0f64.to_le_bytes());
        let checksum = Sha256::digest(&bytes[..SIZE - 32]);
        bytes[SIZE - 32..].copy_from_slice(&checksum);
        assert!(ByteCouncil::from_bytes(&bytes).is_err());
        Ok(())
    }

    #[test]
    fn exact_resume_before_and_after_the_next_label_for_every_config() -> Result<()> {
        let row: Vec<_> = (0..256).map(|id| (id % 17) as f32 * 0.02).collect();
        let context = b"xabc\xffyabc\x00!abc";
        for mask in 0..32 {
            let config = ByteCouncilConfig::from_flags(mask)?;
            assert_eq!(config.flags(), mask);
            let mut original = ByteCouncil::new(config)?;
            let empty = original.to_bytes()?;
            assert_eq!(empty.len(), 1429);
            assert_eq!(ByteCouncil::from_bytes(&empty)?.to_bytes()?, empty);
            for target in [0, 255, 0, 4] {
                original.observe(context, &row, target)?;
            }
            let saved = original.to_bytes()?;
            let mut restored = ByteCouncil::from_bytes(&saved)?;
            assert_eq!(restored.config(), config);
            assert_eq!(restored.observations(), 4);
            assert_eq!(restored.to_bytes()?, saved);
            assert_eq!(
                original.predict(context, &row)?.logits,
                restored.predict(context, &row)?.logits
            );
            let before = original.observe(context, &row, 255)?;
            let after = restored.observe(context, &row, 255)?;
            assert_eq!(before.selected_nll, after.selected_nll);
            assert_eq!(original.to_bytes()?, restored.to_bytes()?);
        }
        Ok(())
    }

    #[test]
    fn reward_intercept_cannot_exceed_the_observation_count() -> Result<()> {
        let mut model = ByteCouncil::new(ByteCouncilConfig::default())?;
        model.observe(&[0, 0], &[0.0; VOCAB], 0)?;
        let mut bytes = model.to_bytes()?;
        let start = SIZE - 32 - 8 * GAINS.len() * FEATURES;
        bytes[start..start + 8].copy_from_slice(&2.0_f64.to_le_bytes());
        let digest = Sha256::digest(&bytes[..SIZE - 32]);
        bytes[SIZE - 32..].copy_from_slice(&digest);
        assert!(ByteCouncil::from_bytes(&bytes).is_err());
        Ok(())
    }

    #[test]
    fn reward_on_an_unobserved_depth_feature_is_invalid() -> Result<()> {
        let mut model = ByteCouncil::new(ByteCouncilConfig {
            blackcat: true,
            roundtable: false,
            golden: false,
            desire: false,
            topos: false,
        })?;
        model.observe(&[1], &[0.0; VOCAB], 0)?;
        assert_eq!(model.arms[0].sufficient_statistics().0[FEATURES + 1], 1.);
        let mut bytes = model.to_bytes()?;
        let start = SIZE - 32 - 8 * GAINS.len() * FEATURES + 8;
        bytes[start..start + 8].copy_from_slice(&(-1.0_f64).to_le_bytes());
        let digest = Sha256::digest(&bytes[..SIZE - 32]);
        bytes[SIZE - 32..].copy_from_slice(&digest);
        assert!(ByteCouncil::from_bytes(&bytes).is_err());
        Ok(())
    }

    #[test]
    fn invalid_state_is_rejected_even_with_a_recomputed_checksum() -> Result<()> {
        let original = ByteCouncil::new(ByteCouncilConfig::default())?.to_bytes()?;
        for size in 0..SIZE {
            assert!(ByteCouncil::from_bytes(&original[..size]).is_err());
        }
        let mut damaged = original.clone();
        damaged.push(0);
        assert!(ByteCouncil::from_bytes(&damaged).is_err());
        damaged.pop();
        damaged[123] ^= 1;
        assert!(ByteCouncil::from_bytes(&damaged).is_err());
        let gates = MAGIC.len() + 1 + 8 + 32;
        let matrix = gates + GATES * 4;
        for (index, replacement) in [
            (0, vec![0]),
            (MAGIC.len(), vec![32]),
            (MAGIC.len() + 1, u64::MAX.to_le_bytes().to_vec()),
            (MAGIC.len() + 1, 1_u64.to_le_bytes().to_vec()),
            (MAGIC.len() + 9, vec![original[MAGIC.len() + 9] ^ 1]),
            (gates, f32::NAN.to_le_bytes().to_vec()),
            (gates, 0.9_f32.to_le_bytes().to_vec()),
            (matrix, f64::INFINITY.to_le_bytes().to_vec()),
            (matrix + 8, 0.1_f64.to_le_bytes().to_vec()),
            (matrix + MATRIX * 8, (-1.0_f64).to_le_bytes().to_vec()),
        ] {
            let mut bytes = original.clone();
            bytes[index..index + replacement.len()].copy_from_slice(&replacement);
            let digest = Sha256::digest(&bytes[..SIZE - 32]);
            bytes[SIZE - 32..].copy_from_slice(&digest);
            assert!(
                ByteCouncil::from_bytes(&bytes).is_err(),
                "accepted at {index}"
            );
        }
        Ok(())
    }
}
