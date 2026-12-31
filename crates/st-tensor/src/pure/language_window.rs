// SPDX-License-Identifier: AGPL-3.0-or-later
//! Causal counterpart of the whole-string LanguageWave encoding.
use super::{
    discrete_fourier_transform, Complex32, ComplexTensor, LanguageWaveEncoder, PureResult, Tensor,
    TensorError, TensorUtilBackend,
};
use std::collections::VecDeque;

impl LanguageWaveEncoder {
    pub const MAX_CAUSAL_WINDOW: usize = 64;
    pub const MAX_CAUSAL_BYTES: usize = 1 << 20;
    pub const MAX_CAUSAL_DFT_WORK: usize = 1 << 23;

    pub(super) fn lifted_symbol(&self, c: char, position: usize, width: usize) -> Complex32 {
        let code = u32::from(c);
        let low = (code % 1024) as f32 / 1024.;
        // 0x110000 scalar slots divided into 1088 groups of 1024.
        let high = (code / 1024) as f32 / 1088.;
        let envelope = ((position as f32 + 1.) / width as f32).sin().abs();
        Complex32::new((low + envelope) * self.temperature, high * self.temperature)
    }

    /// One point per input piece, not per UTF-8 byte. A piece can be one
    /// Unicode scalar or a model's textual symbol. Only the last `window`
    /// scalars through that piece contribute. Missing history is zero signal,
    /// not NUL text. Frequency bins and envelope do not depend on future length.
    ///
    /// The output has shape `[pieces.len(), 2 * window]`. Host projection and
    /// boundary repair make every row admissible to strict chart distances.
    pub fn encode_causal_pieces<S: AsRef<str>>(
        &self,
        pieces: &[S],
        window: usize,
    ) -> PureResult<Tensor> {
        self.encode_causal_suffix(pieces, 0, window)
    }

    /// Encode only rows `start..pieces.len()` of a causal language window.
    /// The complete text is admitted against the same byte limit as prefill;
    /// only new positions consume Fourier work. The returned tensor does not
    /// include or recompute any prefix coordinates.
    pub fn encode_causal_suffix<S: AsRef<str>>(
        &self,
        pieces: &[S],
        start: usize,
        window: usize,
    ) -> PureResult<Tensor> {
        let rows = pieces.len().saturating_sub(start);
        if rows == 0 || !(1..=Self::MAX_CAUSAL_WINDOW).contains(&window) {
            return Err(TensorError::InvalidDimensions { rows, cols: window });
        }
        let work = rows.saturating_mul(window * window);
        if work > Self::MAX_CAUSAL_DFT_WORK {
            return Err(TensorError::TensorVolumeExceeded {
                label: "language_window_work",
                volume: work,
                max_volume: Self::MAX_CAUSAL_DFT_WORK,
            });
        }
        if pieces.len() > Self::MAX_CAUSAL_BYTES {
            return Err(TensorError::TensorVolumeExceeded {
                label: "language_window_pieces",
                volume: pieces.len(),
                max_volume: Self::MAX_CAUSAL_BYTES,
            });
        }
        let mut size = 0usize;
        // An arbitrary AsRef implementation need not return the same str
        // twice. Encode exactly the slices whose UTF-8 bytes we admitted.
        let mut admitted = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let text = piece.as_ref();
            if text.is_empty() {
                return Err(TensorError::EmptyInput("language_window_piece"));
            }
            size = size.saturating_add(text.len());
            admitted.push(text);
            if size > Self::MAX_CAUSAL_BYTES {
                return Err(TensorError::TensorVolumeExceeded {
                    label: "language_window_bytes",
                    volume: size,
                    max_volume: Self::MAX_CAUSAL_BYTES,
                });
            }
        }
        let mut history = VecDeque::with_capacity(window);
        // The first new piece contributes at least one scalar of its own.
        // Seed the window from existing text without transforming old rows.
        for ch in admitted[..start]
            .iter()
            .rev()
            .flat_map(|text| text.chars().rev())
            .take(window - 1)
        {
            history.push_front(ch);
        }
        let mut signal = vec![Complex32::zero(); window];
        let mut values = Vec::with_capacity(rows * 2 * window);
        for piece in &admitted[start..] {
            for c in piece.chars() {
                if history.len() == window {
                    history.pop_front();
                }
                history.push_back(c);
            }
            // The unfilled prefix stays zero because history only grows.
            let start = window - history.len();
            for (p, &ch) in history.iter().enumerate() {
                signal[start + p] = self.lifted_symbol(ch, start + p, window);
            }
            let wave = ComplexTensor::from_vec(1, window, discrete_fourier_transform(&signal)?)?;
            values.extend_from_slice(self.wave_coordinates(&wave)?.data());
        }
        Tensor::from_vec(rows, window * 2, values)?
            .project_to_poincare_with_backend(self.curvature, TensorUtilBackend::Cpu)?
            .clip_to_poincare(self.curvature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AmegaHypergrad, Layout, OpenCartesianTopos};

    #[test]
    fn suffix_matches_every_split_on_scalar_and_piece_boundaries() -> PureResult<()> {
        let encoder = LanguageWaveEncoder::new(-1., 0.55)?;
        let pieces = [
            "ab",
            "\u{308}",
            "\u{200d}\u{1f41a}",
            "\0",
            "\u{98a8}",
            "xyz",
        ];
        for w in [1, 2, 4, 17, 64] {
            let full = encoder.encode_causal_pieces(&pieces, w)?;
            for start in 0..pieces.len() {
                let part = encoder.encode_causal_suffix(&pieces, start, w)?;
                assert_eq!(part.shape(), (pieces.len() - start, w * 2));
                assert_eq!(part.data(), &full.data()[start * w * 2..]);
            }
        }
        let past = "a".repeat(LanguageWaveEncoder::MAX_CAUSAL_BYTES);
        for start in [pieces.len(), usize::MAX] {
            assert!(encoder.encode_causal_suffix(&pieces, start, 1).is_err());
        }
        assert!(encoder
            .encode_causal_suffix(&[past.as_str(), "x"], 1, 1)
            .is_err());
        assert!(encoder.encode_causal_suffix(&["", "x"], 1, 1).is_err());
        let many = vec!["x"; 2049];
        assert!(encoder.encode_causal_pieces(&many, 64).is_err());
        assert_eq!(
            encoder.encode_causal_suffix(&many, 2048, 64)?.shape(),
            (1, 128)
        );
        Ok(())
    }

    #[test]
    fn admit_and_consume_the_same_piece() -> PureResult<()> {
        struct Changing(std::cell::Cell<bool>);
        impl AsRef<str> for Changing {
            fn as_ref(&self) -> &str {
                if self.0.replace(true) {
                    "alternate"
                } else {
                    "x"
                }
            }
        }
        let encoder = LanguageWaveEncoder::new(-1., 0.4)?;
        assert_eq!(
            encoder
                .encode_causal_pieces(&[Changing(std::cell::Cell::new(false))], 3)?
                .data(),
            encoder.encode_causal_pieces(&["x"], 3)?.data(),
        );
        Ok(())
    }

    #[test]
    fn causal_window_is_prefix_stable_and_not_legacy_modulo_unicode() -> PureResult<()> {
        let e = LanguageWaveEncoder::new(-1., 0.4)?;
        let text = ["A", "\u{3042}", "\u{1f303}", "st", "o", "ry"];
        let full = e.encode_causal_pieces(&text, 3)?;
        assert_eq!(full.shape(), (6, 6));
        for n in 1..=text.len() {
            let prefix = e.encode_causal_pieces(&text[..n], 3)?;
            assert_eq!(prefix.data(), &full.data()[..n * 6]);
        }
        let suffix = e.encode_causal_pieces(&["story"], 3)?;
        assert_eq!(&full.data()[30..], suffix.data());
        let ordinary = e.encode_lifted_z_space("ory")?.clip_to_poincare(-1.)?;
        for (lhs, rhs) in ordinary.data().iter().zip(suffix.data()) {
            assert!((lhs - rhs).abs() < 2e-6);
        }
        assert_ne!(
            e.encode_causal_pieces(&["A"], 3)?.data(),
            e.encode_causal_pieces(&["\u{441}"], 3)?.data()
        );
        assert_ne!(
            e.encode_causal_pieces(&["A"], 3)?.data(),
            e.encode_causal_pieces(&["\0A"], 3)?.data()
        );
        let strict = LanguageWaveEncoder::new(-4., 2.)?.encode_causal_pieces(&text, 3)?;
        assert_eq!(strict.poincare_distances(&strict, -4.)?, vec![0.; 6]);
        Ok(())
    }

    #[test]
    fn window_refuses_bad_requests_before_transform() -> PureResult<()> {
        let e = LanguageWaveEncoder::new(-1., 1.)?;
        for width in [0, 65, usize::MAX] {
            assert!(e.encode_causal_pieces(&["x"], width).is_err());
        }
        assert!(e.encode_causal_pieces::<&str>(&[], 1).is_err());
        assert!(e.encode_causal_pieces(&["x", ""], 1).is_err());
        assert!(e
            .encode_causal_pieces(&["x".repeat(LanguageWaveEncoder::MAX_CAUSAL_BYTES + 1)], 1)
            .is_err());
        assert!(e.encode_causal_pieces(&vec!["x"; 2049], 64).is_err());
        assert!(LanguageWaveEncoder::new(-1., f32::MAX)?
            .encode_causal_pieces(&["xy"], 2)
            .is_err());
        Ok(())
    }

    #[test]
    fn a_real_vjp_is_not_a_wave_and_failed_lanes_are_atomic() -> PureResult<()> {
        let mut tape = AmegaHypergrad::new(-1., 0.1, 2, 2)?;
        let signal = Tensor::from_vec(2, 2, vec![0., 1., -2., 3.])?;
        tape.accumulate_vjp(&signal.to_layout(Layout::ColMajor)?)?;
        assert_eq!(tape.gradient(), signal.data());
        assert_eq!(tape.summary().l2(), 14f32.sqrt());
        let before = tape.checkpoint();
        assert!(tape.accumulate_vjp(&Tensor::zeros(1, 4)?).is_err());
        let mut nan = signal.clone();
        nan.data_mut()[3] = f32::NAN;
        assert!(tape.accumulate_vjp(&nan).is_err());
        assert_eq!(before, tape.checkpoint());
        let mut weights = Tensor::zeros(2, 2)?;
        tape.apply_projected(&mut weights)?;
        assert_eq!(weights.data(), &[0., -0.1, 0.2, -0.3]);
        assert_eq!(tape.gradient(), &[0.; 4]);
        Ok(())
    }

    #[test]
    fn hypergrad_rejects_non_addressable_tapes() -> PureResult<()> {
        for (rows, cols) in [(0, 2), (usize::MAX, 2), (isize::MAX as usize, 1)] {
            assert!(AmegaHypergrad::new(-1., 1., rows, cols).is_err());
            let topos = OpenCartesianTopos::new(-1., 1e-6, 1e6, 10, usize::MAX)?;
            assert!(AmegaHypergrad::with_topos(-1., 1., rows, cols, topos).is_err());
        }
        Ok(())
    }
}
