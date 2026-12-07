use super::*;

#[derive(Debug)]
pub(super) enum TrainingHeadPack {
    Transpose(PackedB),
    Panels(Arc<st_tensor::CpuReadoutPanels>),
}

pub(super) enum ForwardReadoutPack<'a> {
    Transpose(&'a PackedB),
    Panels(&'a st_tensor::CpuReadoutPanels),
}

/// Process-local traversal hint for the f32 vocabulary head. Never creates a cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CausalLmForwardStorage {
    #[default]
    Auto,
    OriginalPacked,
    PreferCachedTranspose,
}

impl CausalLmForwardStorage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::OriginalPacked => "original_packed",
            Self::PreferCachedTranspose => "prefer_cached_transpose",
        }
    }

    fn borrows_existing_transpose(self, rows: usize, width: usize, vocabulary: usize) -> bool {
        match self {
            Self::OriginalPacked => false,
            Self::PreferCachedTranspose => true,
            // The larger heads qualified as pairs at seven rows, not as ranges.
            Self::Auto => {
                cfg!(all(target_arch = "aarch64", target_os = "macos"))
                    && matches!(
                        (rows, width, vocabulary),
                        (6..=7, 96..=128, 8192..=16_385) | (7, 384, 32_768) | (7, 768, 50_257)
                    )
            }
        }
    }
}

impl std::str::FromStr for CausalLmForwardStorage {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "original_packed" => Ok(Self::OriginalPacked),
            "prefer_cached_transpose" => Ok(Self::PreferCachedTranspose),
            _ => Err(
                "forward readout storage must be auto, original_packed or prefer_cached_transpose",
            ),
        }
    }
}

impl NativeCausalLm {
    /// Build capability for full f32 panels, not an indication they are allocated or selected.
    pub fn readout_panel_lane_kernel(&self) -> &'static str {
        st_tensor::CpuReadoutPanels::FULL_PANEL_KERNEL
    }

    /// Bytes in one interleaved f32 vocabulary weight payload (not total process memory).
    pub fn readout_panel_bytes(&self) -> usize {
        std::mem::size_of_val(self.head.as_slice())
    }

    /// Explicit inference storage attached to this view, excluding a training-only cache.
    pub fn prepared_readout_panel_bytes(&self) -> usize {
        self.forward_panels
            .as_ref()
            .map_or(0, |_| self.readout_panel_bytes())
    }

    /// Prepare a process-local view for one to three f32 readout rows. Neither
    /// the original view, the first-backward policy nor checkpoint identity changes.
    /// The budget bounds the payload even when reusing it. OriginalPacked bypasses it.
    pub fn with_prepared_readout_panels(&self, max_panel_bytes: usize) -> CausalLmResult<Self> {
        if self.readout_accumulator.forward_precision() != CausalLmHeadPrecision::F32 {
            return Err("readout panels require f32 forward precision".into());
        }
        if self.readout_panel_bytes() > max_panel_bytes {
            return Err("readout panels exceed byte budget".into());
        }
        let panels = match (&self.forward_panels, self.backward_head.get()) {
            (Some(p), _) | (_, Some(Ok(TrainingHeadPack::Panels(p)))) => Arc::clone(p),
            _ => Arc::new(st_tensor::CpuReadoutPanels::from_packed(&self.head)?),
        };
        let mut model = self.clone();
        model.forward_panels = Some(panels);
        Ok(model)
    }

    pub fn forward_readout_storage(&self) -> CausalLmForwardStorage {
        self.forward_storage
    }

    /// Share existing weights and backward storage. Unlike the accumulator policy,
    /// this hint changes neither arithmetic precision nor checkpoint identity.
    pub fn with_forward_readout_storage(&self, storage: CausalLmForwardStorage) -> Self {
        let mut model = self.clone();
        model.forward_storage = storage;
        model
    }

    pub(super) fn project_readout(&self, lhs: &Tensor) -> CausalLmResult<Tensor> {
        self.project_readout_rows(
            lhs,
            lhs.shape().0,
            self.backward_head.get().and_then(|r| r.as_ref().ok()),
        )
    }

    fn selected_forward_pack<'a>(
        &'a self,
        rows: usize,
        width: usize,
        pack: Option<&'a TrainingHeadPack>,
    ) -> Option<ForwardReadoutPack<'a>> {
        if self.readout_accumulator.forward_precision() != CausalLmHeadPrecision::F32
            || self.forward_storage == CausalLmForwardStorage::OriginalPacked
        {
            return None;
        }
        if (1..=3).contains(&rows) {
            if let Some(panels) = self.forward_panels.as_deref() {
                return Some(ForwardReadoutPack::Panels(panels));
            }
            if let Some(TrainingHeadPack::Panels(panels)) = pack {
                return Some(ForwardReadoutPack::Panels(panels));
            }
        }
        match pack {
            Some(TrainingHeadPack::Transpose(tr))
                if self.forward_storage.borrows_existing_transpose(
                    rows,
                    width,
                    self.head.cols(),
                ) =>
            {
                Some(ForwardReadoutPack::Transpose(tr))
            }
            _ => None,
        }
    }

    pub(super) fn keyed_cached_pack(&self, captured: bool) -> Option<ForwardReadoutPack<'_>> {
        let pack = captured
            .then(|| self.backward_head.get()?.as_ref().ok())
            .flatten();
        self.selected_forward_pack(1, self.config.width, pack)
    }

    // Freeze the traversal policy across tiled forward and replay, even when
    // the first pullback initializes the shared training pack between them.
    pub(super) fn project_readout_rows(
        &self,
        lhs: &Tensor,
        rows: usize,
        pack: Option<&TrainingHeadPack>,
    ) -> CausalLmResult<Tensor> {
        #[cfg(all(test, not(target_arch = "wasm32")))]
        decoder::work_counts::head();
        let width = lhs.shape().1;
        let precision = self.readout_accumulator.forward_precision();
        match self.selected_forward_pack(rows, width, pack) {
            Some(ForwardReadoutPack::Panels(p)) => return Ok(p.forward(lhs)?),
            Some(ForwardReadoutPack::Transpose(tr)) => {
                return Ok(lhs.matmul_prepacked_transpose_cpu(tr)?)
            }
            None => {}
        }
        precision.multiply(lhs, &self.head)
    }

    pub(super) fn vocabulary_head_pullback_as(
        &self,
        seed: &Tensor,
        precision: CausalLmHeadPrecision,
    ) -> CausalLmResult<Tensor> {
        self.vocabulary_head_pullback_rows(seed, precision, seed.shape().0)
    }

    pub(super) fn vocabulary_head_pullback_rows(
        &self,
        seed: &Tensor,
        precision: CausalLmHeadPrecision,
        logical_rows: usize,
    ) -> CausalLmResult<Tensor> {
        if seed.shape().1 != self.head.cols() {
            return Err(st_tensor::TensorError::ShapeMismatch {
                left: seed.shape(),
                right: (self.head.cols(), self.head.inner()),
            }
            .into());
        }
        if seed.layout() != st_tensor::Layout::RowMajor {
            return Err(st_tensor::TensorError::UnsupportedLayout {
                label: "vocabulary pullback requires a row-major seed",
            }
            .into());
        }
        match self.training_head_pack(precision, logical_rows)? {
            TrainingHeadPack::Transpose(weight) => precision.multiply(seed, weight),
            TrainingHeadPack::Panels(panels) => Ok(match precision {
                CausalLmHeadPrecision::F32 => panels.pullback(seed)?,
                CausalLmHeadPrecision::F64 => panels.pullback_wide(seed)?,
            }),
        }
    }

    pub(super) fn vocabulary_head_pullback_indexed(
        &self,
        seed: &[(usize, f32)],
    ) -> CausalLmResult<Tensor> {
        let precision = self.readout_accumulator.backward_precision();
        // A first conditional step must warm exactly the pack the dense path would:
        // newly prepared readouts (including those from clones) can observe it.
        self.training_head_pack(precision, 1)?;
        Ok(match precision {
            CausalLmHeadPrecision::F32 => self.head.pullback_indexed_row_cpu(seed)?,
            CausalLmHeadPrecision::F64 => self.head.pullback_indexed_row_wide(seed)?,
        })
    }

    fn training_head_pack(
        &self,
        precision: CausalLmHeadPrecision,
        logical_rows: usize,
    ) -> CausalLmResult<&TrainingHeadPack> {
        self.backward_head
            .get_or_init(|| {
                let few_rows = (1..=3).contains(&logical_rows);
                let large_head = self.head.inner() >= 8
                    && self.head.cols() >= 8
                    && self.head.as_slice().len() >= 16 * 1024;
                if precision == CausalLmHeadPrecision::F32 && few_rows && large_head {
                    if let Some(p) = &self.forward_panels {
                        return Ok(TrainingHeadPack::Panels(Arc::clone(p)));
                    }
                    st_tensor::CpuReadoutPanels::from_packed(&self.head)
                        .map(Arc::new)
                        .map(TrainingHeadPack::Panels)
                        .map_err(|e| e.to_string())
                } else {
                    self.head
                        .transposed()
                        .map(TrainingHeadPack::Transpose)
                        .map_err(|e| e.to_string())
                }
            })
            .as_ref()
            .map_err(|e| e.clone().into())
    }
}

/// Accumulation for one CPU matrix product. Input, weight and output storage stay f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CausalLmHeadPrecision {
    F32,
    F64,
}

impl CausalLmHeadPrecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    pub(super) fn multiply(self, lhs: &Tensor, rhs: &PackedB) -> CausalLmResult<Tensor> {
        Ok(match self {
            Self::F32 => lhs.matmul_prepacked_with_backend(rhs, MatmulBackend::CpuSimd)?,
            Self::F64 => lhs.matmul_prepacked_wide(rhs)?,
        })
    }
}

/// The complete vocabulary-head policy, used as a single identity in gradients and checkpoints.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CausalLmReadoutAccumulator {
    #[default]
    F32,
    F64,
    #[serde(rename = "f32_wide_backward")]
    F32WideBackward,
}

impl CausalLmReadoutAccumulator {
    pub(super) fn is_f32(&self) -> bool {
        *self == Self::F32
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F32WideBackward => "f32_wide_backward",
        }
    }

    pub fn forward_precision(self) -> CausalLmHeadPrecision {
        match self {
            Self::F32 | Self::F32WideBackward => CausalLmHeadPrecision::F32,
            Self::F64 => CausalLmHeadPrecision::F64,
        }
    }

    pub fn backward_precision(self) -> CausalLmHeadPrecision {
        match self {
            Self::F32 => CausalLmHeadPrecision::F32,
            Self::F64 | Self::F32WideBackward => CausalLmHeadPrecision::F64,
        }
    }
}

impl std::str::FromStr for CausalLmReadoutAccumulator {
    type Err = &'static str;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "f32" => Ok(Self::F32),
            "f64" => Ok(Self::F64),
            "f32_wide_backward" => Ok(Self::F32WideBackward),
            _ => Err("readout accumulator must be f32, f64 or f32_wide_backward"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: usize, cols: usize, salt: usize) -> Tensor {
        Tensor::from_vec(
            rows,
            cols,
            (0..rows * cols)
                .map(|i| (((i * 31 + salt) % 59) as f32 - 29.) / 17.)
                .collect(),
        )
        .unwrap()
    }

    fn head_fixture() -> NativeCausalLm {
        let mut model = super::super::tests::load();
        model.head =
            PackedB::from_tensor(&matrix(16, 1031, 7), st_tensor::Tile::col_major()).unwrap();
        model
    }

    fn same(actual: Tensor, expected: &Tensor) {
        assert_eq!(actual.shape(), expected.shape());
        assert!(actual
            .data()
            .iter()
            .zip(expected.data())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn automatic_transpose_keeps_exact_head_pairs_and_row_boundaries() {
        use CausalLmForwardStorage::{Auto, OriginalPacked, PreferCachedTranspose};
        let native = cfg!(all(target_arch = "aarch64", target_os = "macos"));
        for (width, vocabulary) in [(384usize, 32_768usize), (768, 50_257)] {
            for rows in [1, 3, 6, 7, 8, 9] {
                for w in [width - 1, width, width + 1] {
                    for v in [vocabulary - 1, vocabulary, vocabulary + 1] {
                        assert_eq!(
                            Auto.borrows_existing_transpose(rows, w, v),
                            native && rows == 7 && (w, v) == (width, vocabulary)
                        );
                        assert!(!OriginalPacked.borrows_existing_transpose(rows, w, v));
                        assert!(PreferCachedTranspose.borrows_existing_transpose(rows, w, v));
                    }
                }
            }
        }
        for (rows, width, vocab, qualified) in [
            (7, 384, 50_257, false),
            (7, 768, 32_768, false),
            (7, 512, 40_000, false),
            (6, 96, 8192, true),
            (7, 128, 16_385, true),
            (7, 129, 16_385, false),
            (6, 96, 8191, false),
            (8, 128, 16_385, false),
        ] {
            assert_eq!(
                Auto.borrows_existing_transpose(rows, width, vocab),
                native && qualified
            );
        }
    }

    fn observed(m: &NativeCausalLm, x: &Tensor) -> (Tensor, serde_json::Value) {
        let (tx, rx) = std::sync::mpsc::channel();
        let old = st_tensor::set_thread_meta_observer(Some(Arc::new(move |e| {
            if e.op_name == "matmul_prepacked" {
                tx.send(e.data.clone()).unwrap();
            }
        })));
        let result = m.project_readout(x);
        st_tensor::set_thread_meta_observer(old);
        let mut receipts = rx.try_iter();
        let receipt = receipts.next().unwrap();
        assert!(receipts.next().is_none());
        (result.unwrap(), receipt["kernel"].clone())
    }

    #[test]
    fn keyed_pack_records_the_route_used_with_or_without_a_captured_training_pack() {
        let model = head_fixture()
            .with_forward_readout_storage(CausalLmForwardStorage::PreferCachedTranspose);
        let panels = model
            .with_prepared_readout_panels(model.readout_panel_bytes())
            .unwrap();
        model
            .training_head_pack(CausalLmHeadPrecision::F64, 1)
            .unwrap();
        assert!(model.keyed_cached_pack(false).is_none());
        assert!(matches!(
            model.keyed_cached_pack(true),
            Some(ForwardReadoutPack::Transpose(_))
        ));
        for captured in [false, true] {
            assert!(matches!(
                panels.keyed_cached_pack(captured),
                Some(ForwardReadoutPack::Panels(_))
            ));
            assert!(panels
                .with_readout_accumulator(CausalLmReadoutAccumulator::F64)
                .keyed_cached_pack(captured)
                .is_none());
            assert!(panels
                .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked)
                .keyed_cached_pack(captured)
                .is_none());
        }
    }

    #[test]
    fn explicitly_prepared_panels_are_budgeted_local_and_do_not_pick_the_first_pullback() {
        use CausalLmForwardStorage::OriginalPacked;
        use CausalLmHeadPrecision::{F32, F64};
        let m = head_fixture();
        let bytes = 16 * 1031 * 4;
        assert_eq!(m.readout_panel_bytes(), bytes);
        assert!(m.with_prepared_readout_panels(bytes - 1).is_err());
        let p = m.with_prepared_readout_panels(bytes).unwrap();
        assert!(p.with_prepared_readout_panels(0).is_err());
        assert_eq!(p.base_model_identity(), m.base_model_identity());
        assert_eq!(m.prepared_readout_panel_bytes(), 0);
        assert_eq!(p.prepared_readout_panel_bytes(), bytes);
        let arc = p.forward_panels.as_ref().unwrap();
        assert!(Arc::ptr_eq(
            arc,
            p.with_prepared_readout_panels(bytes)
                .unwrap()
                .forward_panels
                .as_ref()
                .unwrap()
        ));
        for rows in 1..=4 {
            let x = matrix(rows, 16, 29);
            let (expected, base) = observed(&m, &x);
            assert!(base.is_null());
            let (got, kernel) = observed(&p, &x);
            same(got, &expected);
            assert_eq!(kernel.as_str(), (rows <= 3).then_some("cpu_readout_panel8"));
            let (got, bypass) = observed(&p.with_forward_readout_storage(OriginalPacked), &x);
            same(got, &expected);
            assert!(bypass.is_null());
        }
        let mixed = p.with_readout_accumulator(CausalLmReadoutAccumulator::F32WideBackward);
        assert_eq!(observed(&mixed, &matrix(1, 16, 5)).1, "cpu_readout_panel8");
        let wide = p.with_readout_accumulator(CausalLmReadoutAccumulator::F64);
        assert!(wide.with_prepared_readout_panels(bytes).is_err());
        assert_eq!(
            observed(&wide, &matrix(1, 16, 5)).1,
            "packed_column_dot_wide_v1"
        );
        assert!(m.backward_head.get().is_none());
        assert!(matches!(
            mixed.training_head_pack(F64, 1).unwrap(),
            TrainingHeadPack::Transpose(_)
        ));
        assert_eq!(observed(&p, &matrix(1, 16, 7)).1, "cpu_readout_panel8");

        for prepare_first in [true, false] {
            let fresh = head_fixture();
            let prepared = if prepare_first {
                fresh.with_prepared_readout_panels(bytes).unwrap()
            } else {
                fresh.training_head_pack(F32, 1).unwrap();
                fresh.with_prepared_readout_panels(bytes).unwrap()
            };
            let TrainingHeadPack::Panels(warm) = prepared.training_head_pack(F32, 1).unwrap()
            else {
                panic!("wrong training pack")
            };
            assert!(Arc::ptr_eq(warm, prepared.forward_panels.as_ref().unwrap()));
        }
    }

    #[test]
    fn warm_forward_borrows_only_an_existing_compatible_transpose() {
        let mut m = super::super::tests::load();
        m.head = PackedB::from_tensor(&matrix(96, 8192, 9), st_tensor::Tile::col_major()).unwrap();
        let x = matrix(6, 96, 13);
        let (cold, kernel) = observed(&m, &x);
        assert!(kernel.is_null() && m.backward_head.get().is_none());
        use CausalLmForwardStorage::{Auto, OriginalPacked, PreferCachedTranspose};
        assert_eq!(m.forward_readout_storage(), Auto);
        let borrow = m.with_forward_readout_storage(PreferCachedTranspose);
        let packed = m.with_forward_readout_storage(OriginalPacked);
        same(observed(&borrow, &x).0, &cold);
        assert!(observed(&borrow, &x).1.is_null() && m.backward_head.get().is_none());
        let mixed = m.with_readout_accumulator(CausalLmReadoutAccumulator::F32WideBackward);
        mixed
            .vocabulary_head_pullback_as(&matrix(6, 8192, 5), CausalLmHeadPrecision::F64)
            .unwrap();
        assert!(matches!(
            m.backward_head.get(),
            Some(Ok(TrainingHeadPack::Transpose(_)))
        ));
        for model in [&m, &mixed] {
            let (warm, kernel) = observed(model, &x);
            same(warm, &cold);
            if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
                assert_eq!(kernel, "cpu_readout_transpose_rows");
            } else {
                assert!(kernel.is_null());
            }
            assert!(observed(model, &matrix(3, 96, 7)).1.is_null());
            assert!(observed(model, &matrix(8, 96, 7)).1.is_null());
        }
        let wide = m.with_readout_accumulator(CausalLmReadoutAccumulator::F64);
        for rows in [1, 7, 8] {
            let x = matrix(rows, 96, 17);
            let (reference, k) = observed(&packed, &x);
            assert!(k.is_null());
            let (actual, k) = observed(&borrow, &x);
            same(actual, &reference);
            assert_eq!(k, "cpu_readout_transpose_rows");
        }
        let (output, kernel) = observed(
            &wide.with_forward_readout_storage(PreferCachedTranspose),
            &x,
        );
        same(
            output,
            &CausalLmHeadPrecision::F64.multiply(&x, &m.head).unwrap(),
        );
        assert_eq!(kernel, "packed_column_dot_wide_v1");
    }

    #[test]
    fn inference_does_not_pack_and_clones_share_the_first_small_training_pack() {
        use CausalLmHeadPrecision::{F32, F64};
        let model = head_fixture();
        let x = matrix(2, 16, 13);
        let f = model.project_readout(&x).unwrap();
        let tr = model.head.transposed().unwrap();
        assert!(model.vocabulary_head_pullback_as(&x, F32).is_err());
        assert!(model.backward_head.get().is_none());
        let seed = matrix(2, 1031, 3);
        let expected = F32.multiply(&seed, &tr).unwrap();
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let m = model.clone();
            let (b, s) = (&barrier, &seed);
            let t = scope.spawn(move || {
                b.wait();
                m.vocabulary_head_pullback_as(s, F32).unwrap()
            });
            barrier.wait();
            same(
                model.vocabulary_head_pullback_as(&seed, F32).unwrap(),
                &expected,
            );
            same(t.join().unwrap(), &expected);
        });
        assert!(matches!(
            model.backward_head.get(),
            Some(Ok(TrainingHeadPack::Panels(_)))
        ));
        for (hint, expected_kernel) in [
            (CausalLmForwardStorage::Auto, Some("cpu_readout_panel8")),
            (CausalLmForwardStorage::OriginalPacked, None),
            (
                CausalLmForwardStorage::PreferCachedTranspose,
                Some("cpu_readout_panel8"),
            ),
        ] {
            let changed = model.with_forward_readout_storage(hint);
            let (actual, kernel) = observed(&changed, &x);
            same(actual, &f);
            assert_eq!(kernel.as_str(), expected_kernel);
            assert!(observed(&changed, &matrix(4, 16, 5)).1.is_null());
            assert!(matches!(
                changed.backward_head.get(),
                Some(Ok(TrainingHeadPack::Panels(_)))
            ));
        }
        let wide = model.with_readout_accumulator(CausalLmReadoutAccumulator::F64);
        assert!(Arc::ptr_eq(&model.backward_head, &wide.backward_head));
        same(
            wide.project_readout(&x).unwrap(),
            &F64.multiply(&x, &model.head).unwrap(),
        );
        for rows in [1, 3, 9] {
            let seed = matrix(rows, 1031, 5);
            for prec in [F64, F32] {
                same(
                    wide.vocabulary_head_pullback_as(&seed, prec).unwrap(),
                    &prec.multiply(&seed, &tr).unwrap(),
                );
            }
        }
    }

    #[test]
    fn tile_size_does_not_select_a_new_training_pack_or_change_its_arithmetic() {
        use CausalLmHeadPrecision::F32;
        for warm_panels in [false, true] {
            let model = head_fixture()
                .with_forward_readout_storage(CausalLmForwardStorage::PreferCachedTranspose);
            if warm_panels {
                model
                    .vocabulary_head_pullback_as(&matrix(1, 1031, 7), F32)
                    .unwrap();
            }
            let x = matrix(5, 16, 11);
            let seed = matrix(5, 1031, 3);
            let pack = model.backward_head.get().and_then(|r| r.as_ref().ok());
            let forward = model.project_readout(&x).unwrap();
            let backward = F32
                .multiply(&seed, &model.head.transposed().unwrap())
                .unwrap();
            for i in 0..5 {
                let one = x.gather_rows(&[i]).unwrap();
                same(
                    model.project_readout_rows(&one, 5, pack).unwrap(),
                    &forward.gather_rows(&[i]).unwrap(),
                );
                same(
                    model
                        .vocabulary_head_pullback_rows(&seed.gather_rows(&[i]).unwrap(), F32, 5)
                        .unwrap(),
                    &backward.gather_rows(&[i]).unwrap(),
                );
            }
            assert_eq!(
                matches!(
                    model.backward_head.get(),
                    Some(Ok(TrainingHeadPack::Panels(_)))
                ),
                warm_panels
            );
            let warm = model.project_readout(&x).unwrap();
            let now = model.backward_head.get().unwrap().as_ref().unwrap();
            same(
                model
                    .project_readout_rows(&x.gather_rows(&[3]).unwrap(), 5, Some(now))
                    .unwrap(),
                &warm.gather_rows(&[3]).unwrap(),
            );
        }
    }

    #[test]
    fn indexed_vjp_matches_dense_and_warms_the_same_pack_for_all_clone_policies() {
        use CausalLmReadoutAccumulator::{F32WideBackward, F32, F64};
        let compact = [(1, -0.25), (4, 0.125), (25, 0.1875), (1030, -0.0625)];
        let mut data = vec![0.; 1031];
        for (id, c) in compact {
            data[id] = c;
        }
        let dense = Tensor::from_vec(1, 1031, data).unwrap();
        for initial in [F32, F32WideBackward, F64] {
            let one = head_fixture().with_readout_accumulator(initial);
            let reference = head_fixture().with_readout_accumulator(initial);
            assert!(one.backward_head.get().is_none());
            for policy in [initial, F32, F64, F32WideBackward] {
                let a = one.with_readout_accumulator(policy);
                let b = reference.with_readout_accumulator(policy);
                let expected = b
                    .vocabulary_head_pullback_as(&dense, policy.backward_precision())
                    .unwrap();
                same(
                    a.vocabulary_head_pullback_indexed(&compact).unwrap(),
                    &expected,
                );
                for model in [&a, &b] {
                    assert_eq!(
                        matches!(
                            model.backward_head.get(),
                            Some(Ok(TrainingHeadPack::Panels(_)))
                        ),
                        initial == F32
                    );
                    assert!(model.backward_head.get().unwrap().is_ok());
                }
                let x = matrix(1, 16, 13);
                same(
                    a.project_readout(&x).unwrap(),
                    &b.project_readout(&x).unwrap(),
                );
            }
        }
    }

    #[test]
    fn wide_or_larger_batch_first_keeps_the_original_transpose() {
        use CausalLmHeadPrecision::{F32, F64};
        for (rows, precision) in [(2, F64), (4, F32)] {
            let m = head_fixture();
            let tr = m.head.transposed().unwrap();
            for (rows, prec) in [(rows, precision), (1, F32)] {
                let seed = matrix(rows, 1031, 11);
                same(
                    m.vocabulary_head_pullback_as(&seed, prec).unwrap(),
                    &prec.multiply(&seed, &tr).unwrap(),
                );
                assert!(matches!(
                    m.backward_head.get(),
                    Some(Ok(TrainingHeadPack::Transpose(_)))
                ));
            }
        }
    }

    #[test]
    fn wire_identity_and_both_directions_are_explicit() {
        use CausalLmHeadPrecision::{F32, F64};
        for (token, forward, backward) in [
            ("f32", F32, F32),
            ("f64", F64, F64),
            ("f32_wide_backward", F32, F64),
        ] {
            let p: CausalLmReadoutAccumulator = token.parse().unwrap();
            assert_eq!(
                (p.as_str(), p.forward_precision(), p.backward_precision()),
                (token, forward, backward)
            );
            assert_eq!(serde_json::to_value(p).unwrap(), serde_json::json!(token));
            assert_eq!(
                serde_json::from_value::<CausalLmReadoutAccumulator>(serde_json::json!(token))
                    .unwrap(),
                p
            );
            assert_eq!(p.is_f32(), token == "f32");
        }
        assert!("wide".parse::<CausalLmReadoutAccumulator>().is_err());
        assert!(serde_json::from_str::<CausalLmReadoutAccumulator>("null").is_err());
    }
}
