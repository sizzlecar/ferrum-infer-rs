use super::*;
use ferrum_execution::TensorExecutionOutput;
use ferrum_runtime::HostMemoryReservation;

impl PoseCacheFill<'_, HostPoseStorage> {
    /// Consume only the pack producer's two completed Host outputs. Their exact
    /// allocations move into the cache's admitted Host class before registration.
    pub fn adopt_packed_outputs(
        &mut self,
        layer: usize,
        outputs: &mut Vec<TensorExecutionOutput>,
    ) -> Result<(), VNextError> {
        self.insert_with(layer, |storage, key| {
            if storage.layout != PackedLayout::Readbacks {
                return Err(invalid("adopting packed outputs requires retained INT8 readback storage"));
            }
            let rows = key.rows() as u64;
            let code_index = packed_index(outputs, CODES, ElementType::I8, vec![rows, key.hidden() as u64])?;
            let scale_index = packed_index(outputs, SCALES, ElementType::F32, vec![rows])?;
            let codes_len = outputs[code_index].bytes().len();
            let scales_len = outputs[scale_index].bytes().len();
            let mut reservations = storage.host.reserve_many(&[
                (HostMemoryClass::InputPreprocess, codes_len), (HostMemoryClass::InputPreprocess, scales_len),
            ]).map_err(invalid)?.into_iter();
            let started = tracing::enabled!(target: "ferrum_models::wan::pose_archive", tracing::Level::DEBUG).then(std::time::Instant::now);
            let codes = outputs.remove(code_index);
            let scales = outputs.remove(scale_index - usize::from(code_index < scale_index));
            let adopt = |output: TensorExecutionOutput, reservation: HostMemoryReservation| {
                let exclusive = output.into_bytes().try_thaw().map_err(|_| invalid("packed output is sliced or still in use"))?;
                reservation.adopt_buffer(exclusive).map(|x| x.freeze()).map_err(invalid)
            };
            let codes = adopt(codes, reservations.next().expect("one code reservation"))?;
            let scales = adopt(scales, reservations.next().expect("one scale reservation"))?;
            let adopted = started.map(|_| std::time::Instant::now());
            let block = HostPoseBlock::separate(storage.finish(codes)?, storage.finish(scales)?);
            if let (Some(started), Some(adopted)) = (started, adopted) {
                tracing::debug!(target: "ferrum_models::wan::pose_archive",
                    layer, rows, bytes = codes_len + scales_len,
                    adopt_us = (adopted - started).as_micros(),
                    finish_registration_us = adopted.elapsed().as_micros(),
                    "retained packed pose readbacks");
            }
            Ok(block)
        })
    }
}

fn packed_index(
    outputs: &[TensorExecutionOutput],
    id: &str,
    dtype: ElementType,
    dimensions: Vec<u64>,
) -> Result<usize, VNextError> {
    let (index, output) = outputs
        .iter()
        .enumerate()
        .find(|(_, out)| out.value_id().as_str() == id)
        .ok_or_else(|| invalid(format!("missing packed output {id}")))?;
    let expected = ResolvedTensorSpec::new(dimensions, dtype, ResolvedTensorLayout::Contiguous)?;
    if output.tensor() != &expected || output.bytes().class() != HostMemoryClass::Output {
        return Err(invalid(format!(
            "unexpected packed output {id} shape, dtype or owner class"
        )));
    }
    Ok(index)
}
