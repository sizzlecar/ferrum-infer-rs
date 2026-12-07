//! Lazy BF16 image encoder for causal generation. A fixed grid reuses its
//! uploaded visual weights across images. Changing resolution retires that
//! installation before allocating the replacement.
use ferrum_execution::{
    causal_vision::{CausalVisionEncoder, EncodedVisionImage, EncodedVisionVideo},
    component::{
        ComponentInitializationConfig, ComponentWeightSource, TensorComponentPolicy,
        TensorComponentSession,
    },
    RuntimeComposition, TensorExecutorConfig,
};
use ferrum_models::{
    qwen3_vl_vision::{PreparedQwen3VLVisionCheckpoint, Qwen3VLVisionConfig, Qwen3VLVisionFamily},
    qwen_image21::image_input::{ImageInputLimits, ManagedRgba8Image},
    vnext::qwen4::Qwen4VisionSource,
};
use ferrum_runtime::*;
use ferrum_types::{FerrumError, Result};
use parking_lot::Mutex;
use std::sync::Arc;

mod backend;
mod video;
pub(crate) use backend::create;

fn device_error(error: impl std::fmt::Display) -> FerrumError {
    FerrumError::device(format!("visual encoder: {error}"))
}
fn input_error(error: impl std::fmt::Display) -> FerrumError {
    FerrumError::request_validation(format!("image input: {error}"))
}

type MakeComposition<R> = Box<dyn Fn() -> Result<RuntimeComposition<R>> + Send + Sync>;
struct Load<R: DeviceRuntime> {
    make: MakeComposition<R>,
    composition: Option<RuntimeComposition<R>>,
    session: Option<(PreparedQwen3VLVisionCheckpoint, TensorComponentSession<R>)>,
    sequence: u64,
}

struct Encoder<R: DeviceRuntime> {
    source: Arc<Qwen4VisionSource>,
    profile: NumericalProfileId,
    host: HostMemoryAccount,
    device_bytes: u64,
    state: Mutex<Load<R>>,
}
impl<R: DeviceRuntime> Encoder<R> {
    fn new(
        source: Arc<Qwen4VisionSource>,
        profile: &str,
        device_bytes: u64,
        host_alignment: usize,
        make: MakeComposition<R>,
    ) -> Result<Self> {
        let capacity = usize::try_from(device_bytes).map_err(device_error)?;
        let host = HostMemoryAccount::with_allocation_alignment(
            HostMemoryLimits::new(
                capacity,
                HostMemoryClassLimits {
                    input_preprocess_bytes: capacity,
                    transfer_staging_bytes: capacity,
                    output_bytes: capacity,
                    weight_backing_bytes: capacity,
                },
            )
            .map_err(device_error)?,
            host_alignment,
        )
        .map_err(device_error)?;
        Ok(Self {
            source,
            profile: NumericalProfileId::new(profile).map_err(device_error)?,
            host,
            device_bytes,
            state: Mutex::new(Load {
                make,
                composition: None,
                session: None,
                sequence: 0,
            }),
        })
    }

    fn install(&self, state: &mut Load<R>, config: &Qwen3VLVisionConfig) -> Result<()> {
        if state
            .session
            .as_ref()
            .is_some_and(|(checkpoint, _)| checkpoint.config() == config)
        {
            return Ok(());
        }
        if let Some((_, session)) = state.session.take() {
            match session
                .close()
                .map_err(|error| device_error(error.failure().message()))?
            {
                PlanRuntimeCloseOutcome::Closed(_) => {}
                PlanRuntimeCloseOutcome::Referenced { .. } => {
                    return Err(device_error(
                        "previous visual grid still has live execution owners",
                    ))
                }
            }
        }
        if state.composition.is_none() {
            state.composition = Some((state.make)()?);
        }
        let composition = state
            .composition
            .as_ref()
            .expect("initialized image runtime");
        let checkpoint = self
            .source
            .prepare_encoder(config, &self.profile, self.device_bytes)
            .map_err(device_error)?;
        let policy = TensorComponentPolicy::new(
            self.device_bytes,
            composition
                .runtime()
                .descriptor()
                .dynamic_storage_profiles
                .iter()
                .copied()
                .collect(),
        )
        .map_err(device_error)?;
        let compiled = composition
            .compile_tensor_component(
                checkpoint.family().clone(),
                &policy,
                checkpoint.compile_options(),
            )
            .map_err(device_error)?;
        let session = compiled
            .initialize(
                composition.runtime_handle(),
                self.host.clone(),
                ComponentWeightSource::Stored(&checkpoint.managed_source(&self.host)),
                ComponentInitializationConfig {
                    run_id: RunId::new("run.vision.install").map_err(device_error)?,
                    request_id: RequestIdentity::new("request.vision.install")
                        .map_err(device_error)?,
                    transaction_id: TransactionId::new("transaction.vision.install")
                        .map_err(device_error)?,
                    static_policy: StaticInitializationPolicy::new(8 << 20, 64)
                        .map_err(device_error)?,
                    executor: TensorExecutorConfig::default(),
                },
            )
            .map_err(device_error)?;
        state.session = Some((checkpoint, session));
        Ok(())
    }
}

impl<R: DeviceRuntime> CausalVisionEncoder for Encoder<R> {
    fn token_ids(&self) -> ferrum_execution::causal_vision::VisionTokenIds {
        self.source.token_ids()
    }
    fn schema(&self) -> &ferrum_execution::CausalInputSchema {
        self.source.causal_input_schema()
    }
    fn host(&self) -> &HostMemoryAccount {
        &self.host
    }

    fn encode_image(&self, encoded: &[u8]) -> Result<EncodedVisionImage> {
        let limits = ImageInputLimits::default();
        if encoded.is_empty() || encoded.len() > limits.maximum_encoded_bytes() {
            return Err(input_error("encoded image exceeds size bounds"));
        }
        let mut state = self.state.lock();
        let mut buffer = self
            .host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, encoded.len())
            .map_err(input_error)?;
        buffer.as_mut().copy_from_slice(encoded);
        let image = ManagedRgba8Image::decode_video_reference(&self.host, &buffer.freeze(), limits)
            .map_err(input_error)?;
        let plan = self
            .source
            .image_plan(image.width(), image.height())
            .map_err(input_error)?;
        let patches = plan
            .managed_patches(&self.host, &image)
            .map_err(input_error)?;
        drop(image);
        self.encode_patches(&mut state, plan.config(), patches)
    }

    fn encode_video(&self, encoded: &[u8]) -> Result<EncodedVisionVideo> {
        let mut state = self.state.lock();
        let (plan, patches, timestamps) = video::decode(&self.source, &self.host, encoded)
            .map_err(|e| FerrumError::request_validation(format!("video input: {e:#}")))?;
        let embedding = self.encode_patches(&mut state, plan.config(), patches)?;
        Ok(EncodedVisionVideo {
            embedding,
            timestamps,
        })
    }
}

impl<R: DeviceRuntime> Encoder<R> {
    fn encode_patches(
        &self,
        state: &mut Load<R>,
        config: &Qwen3VLVisionConfig,
        patches: ManagedHostTensor,
    ) -> Result<EncodedVisionImage> {
        self.install(state, config)?;
        let sequence = state
            .sequence
            .checked_add(1)
            .ok_or_else(|| device_error("image execution identity exhausted"))?;
        state.sequence = sequence;
        let (checkpoint, session) = state.session.as_mut().expect("installed visual checkpoint");
        let mut inputs = checkpoint
            .managed_position_inputs(&self.host)
            .map_err(device_error)?
            .to_vec();
        inputs.push(patches);
        let outputs = session
            .execute(
                RunId::new(format!("run.vision.{sequence}")).map_err(device_error)?,
                RequestIdentity::new(format!("request.vision.{sequence}")).map_err(device_error)?,
                inputs,
            )
            .map_err(device_error)?;
        let [output] = <[_; 1]>::try_from(outputs)
            .map_err(|_| device_error("visual encoder returned multiple merger outputs"))?;
        let [grid] = config.grids() else {
            return Err(device_error("image processor returned multiple grids"));
        };
        let shape = [
            config.merged_rows().map_err(device_error)?,
            config.architecture().output_size(),
        ];
        if output.value_id().as_str() != Qwen3VLVisionFamily::OUTPUT_ID
            || output.tensor().element_type() != ElementType::Bf16
            || output.tensor().dimensions() != shape
        {
            return Err(device_error(
                "visual merger output differs from decoder input",
            ));
        }
        let rows = ManagedHostTensor::from_retained_output(
            output.value_id().clone(),
            output.tensor().clone(),
            output.into_bytes(),
        )
        .map_err(device_error)?;
        Ok(EncodedVisionImage {
            grid_thw: [
                grid.temporal() as usize,
                grid.height() as usize,
                grid.width() as usize,
            ],
            spatial_merge_size: config.architecture().merge_size() as usize,
            rows,
        })
    }
}
