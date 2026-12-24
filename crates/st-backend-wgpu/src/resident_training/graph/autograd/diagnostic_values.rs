use super::*;

/// One value/guard pair for an explicit, same-shape forward diagnostic.
/// A bound input reads the actual operand and the forward's saved guard.
pub enum ForwardValueSource<'a> {
    Tensor(&'a ResidentTensor),
    BoundInput(&'a ResidentGraphAutograd, &'a GraphForward),
}

impl<'a> ForwardValueSource<'a> {
    /// The retained source, which also serves as the operand for a direct
    /// binding. For a strided view this is the packed source, not the view.
    pub fn input_source(
        graph: &'a ResidentGraphAutograd,
        forward: &GraphForward,
    ) -> Result<Self, TrainingError> {
        Ok(Self::Tensor(current_input(graph, forward)?))
    }

    /// Does this binding read the producer's exact contiguous value span?
    /// A packed input or a separate activation slot can hold the same words
    /// without aliasing the producer. The saved guard is always separate.
    pub fn reads_directly_from(&self, producer: &Self) -> Result<bool, TrainingError> {
        let (Self::BoundInput(graph, forward), Self::Tensor(tensor)) = (self, producer) else {
            return Err(TrainingError::ParameterLayout);
        };
        let source = current_input(graph, forward)?;
        tensor.require_context(graph.tensor_device().runtime().context())?;
        if tensor.layout().shape() != graph.input_layout().shape() {
            return Err(TrainingError::ParameterLayout);
        }
        Ok(graph.input.direct().is_some()
            && tensor.layout().is_contiguous()
            && tensor.layout().offset() == 0
            && source.shares_storage_with(tensor))
    }

    /// Submit one ordered copy without packing strided inputs, mapping, or
    /// validating away non-finite evidence. Each value span is followed by
    /// its one raw guard word. Graph inputs use their saved input-guard slot.
    pub fn snapshot(
        sources: &[Self],
        shape: &[usize],
        max_bytes: usize,
    ) -> Result<runtime::ReadbackBatch<u32>, TrainingError> {
        if !(1..=8).contains(&sources.len())
            || !(1..=GRAPH_FORWARD_DIAGNOSTIC_MAX_BYTES).contains(&max_bytes)
        {
            return Err(TensorError::Limit("forward value diagnostic budget").into());
        }
        let words = shape
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d))
            .ok_or(TrainingError::Overflow)?;
        let bytes = words
            .checked_add(1)
            .and_then(|n| n.checked_mul(sources.len()))
            .and_then(|n| n.checked_mul(4))
            .ok_or(TrainingError::Overflow)?;
        if bytes > max_bytes {
            return Err(TensorError::Limit("forward value diagnostic budget").into());
        }
        Self::copy_sources(sources, shape, Some(words))
    }

    /// Read just the effective validity words of one to eight retained sources.
    /// This is a new, ordered observation, not the original update receipt.
    /// Multiword guards are rejected rather than silently reading a prefix.
    pub async fn read_single_guards<const N: usize>(
        sources: &[Self; N],
        shape: &[usize],
    ) -> Result<[u32; N], TrainingError> {
        if !(1..=8).contains(&N) {
            return Err(TensorError::Limit("forward guard diagnostic budget").into());
        }
        let batch = Self::copy_sources(sources, shape, None)?;
        #[cfg(not(target_arch = "wasm32"))]
        let raw = batch.read()?;
        #[cfg(target_arch = "wasm32")]
        let raw = batch.read_async().await?;
        decode_guards(&raw)
    }

    fn copy_sources(
        sources: &[Self],
        shape: &[usize],
        value_words: Option<usize>,
    ) -> Result<runtime::ReadbackBatch<u32>, TrainingError> {
        let context = match &sources[0] {
            Self::Tensor(t) => t.device().runtime().context(),
            Self::BoundInput(g, _) => g.tensor_device().runtime().context(),
        };
        let mut spans = Vec::with_capacity(2 * sources.len());
        for source in sources {
            match source {
                Self::Tensor(t) => {
                    t.require_context(context)?;
                    if t.layout().shape() != shape || !t.layout().is_contiguous() {
                        return Err(TrainingError::ParameterLayout);
                    }
                    if let Some(words) = value_words {
                        spans.push((t.values(), t.layout().offset(), words));
                    } else if t.flags().size() != 4 {
                        return Err(TrainingError::ParameterLayout);
                    }
                    spans.push((t.flags(), 0, 1));
                }
                Self::BoundInput(g, f) => {
                    if !g
                        .tensor_device()
                        .runtime()
                        .context()
                        .shares_handles_with(context)
                    {
                        return Err(TensorError::DeviceMismatch.into());
                    }
                    // A host upload populates activation 0 without retaining a source tensor.
                    validate_current(g, f)?;
                    if g.input_layout().shape() != shape {
                        return Err(TrainingError::ParameterLayout);
                    }
                    if let Some(words) = value_words {
                        spans.push((g.bound_input(), 0, words));
                    }
                    spans.push((&g.forward_validation, g.graph.nodes.len() + 1, 1));
                }
            }
        }
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let batch = runtime::ReadbackBatch::encode_spans(
            context,
            &spans,
            "graph.forward_value_diagnostic",
            &mut encoder,
        )?;
        context.queue().submit(Some(encoder.finish()));
        Ok(batch)
    }
}

fn decode_guards<const N: usize>(raw: &[Vec<u32>]) -> Result<[u32; N], TrainingError> {
    if raw.len() != N {
        return Err(TrainingError::InvalidReadback);
    }
    let mut out = [0; N];
    for (slot, segment) in out.iter_mut().zip(raw) {
        let &[word] = segment.as_slice() else {
            return Err(TrainingError::InvalidReadback);
        };
        *slot = u32::from_le(word);
    }
    Ok(out)
}

#[test]
fn forward_guard_read_requires_exact_single_word_spans() {
    let high = 0x8000_0000u32;
    assert_eq!(
        decode_guards::<3>(&[vec![high.to_le()], vec![0], vec![7u32.to_le()]]).unwrap(),
        [high, 0, 7]
    );
    for malformed in [
        vec![vec![0]],
        vec![vec![0], vec![]],
        vec![vec![0], vec![0, high]],
    ] {
        assert!(matches!(
            decode_guards::<2>(&malformed),
            Err(TrainingError::InvalidReadback)
        ));
    }
}

fn validate_current(
    graph: &ResidentGraphAutograd,
    forward: &GraphForward,
) -> Result<(), TrainingError> {
    if !graph
        .current
        .as_ref()
        .is_some_and(|id| Shared::ptr_eq(id, &forward.identity))
    {
        return Err(TrainingError::StaleForward);
    }
    Ok(())
}

fn current_input<'a>(
    graph: &'a ResidentGraphAutograd,
    forward: &GraphForward,
) -> Result<&'a ResidentTensor, TrainingError> {
    validate_current(graph, forward)?;
    graph.input.source().ok_or(TrainingError::ParameterLayout)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn bound_input_captures_host_upload_but_rejects_replaced_forward() {
    let Some(runtime) = runtime::resident_test_runtime("graph.forward_value_diagnostic") else {
        return;
    };
    let shape = [1, 2, 2];
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&shape).unwrap(),
        vec![GraphStage::Linear {
            weight: 0,
            bias: 1,
            gelu: false,
        }],
        vec![
            GraphParameter {
                role: ParameterRole::Weight,
                shape: vec![2, 2],
                values: vec![2., 0., 0., 2.],
            },
            GraphParameter {
                role: ParameterRole::Bias,
                shape: vec![2],
                values: vec![0.; 2],
            },
        ],
    )
    .unwrap();
    let mut graph = ResidentGraphAutograd::new(
        runtime,
        definition,
        Default::default(),
        MatmulKernel::Register2x2,
        Default::default(),
    )
    .unwrap();
    let values = [1., -2., 3., -4.];
    graph.upload(&values).unwrap();
    let forward = graph.forward().unwrap();
    assert!(matches!(
        ForwardValueSource::input_source(&graph, &forward),
        Err(TrainingError::ParameterLayout)
    ));
    let capture = |g: &ResidentGraphAutograd| {
        ForwardValueSource::snapshot(&[ForwardValueSource::BoundInput(g, &forward)], &shape, 20)
    };
    let raw = capture(&graph).unwrap().read().unwrap();
    assert_eq!(raw, vec![values.map(f32::to_bits).to_vec(), vec![0]]);
    graph.upload(&[0.; 4]).unwrap();
    assert!(matches!(capture(&graph), Err(TrainingError::StaleForward)));
}
