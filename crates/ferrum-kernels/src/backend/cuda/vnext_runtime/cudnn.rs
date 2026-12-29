//! Explicitly budgeted, eager-only cuDNN 9 convolution owner.
//!
//! A fixed handle and four descriptors are shared under one mutex. No find/
//! autotune API is called, and native workspace always comes from an admitted
//! operation scratch view. Opaque allowances are declarations, not measurements.
//! Optional SDPA graphs use a separately reserved, bounded plan/binding cache;
//! their commands retain this same library/context owner through completion.

use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaStream};
use ferrum_runtime::DeviceCapacityRetention;
use sha2::{Digest, Sha256};

use super::{CudaDeviceRuntime, CudaDeviceRuntimeError};

mod convolution_dimensions;
mod convolution_scalar;
mod dependencies;
mod ffi;
mod sdpa;
pub(crate) use convolution_dimensions::ConvolutionDimensions;
pub(crate) use convolution_dimensions::CudnnConv3dDescriptor;
pub(crate) use convolution_scalar::CudnnConvScalar;
use ffi::{check, Api, Descriptor, ForwardPerformance, Handle};
pub use sdpa::CudnnSdpaPlanPolicy;
pub(crate) use sdpa::{
    CudaCudnnSdpaCache, CudnnSdpaBindings, CudnnSdpaExecution, CudnnSdpaPlan, CudnnSdpaSignature,
};

/// Deployment configuration for a separately charged cuDNN provider owner.
/// The library and its sibling cuDNN 9 libraries must be trusted, immutable
/// deployment files. This profile does not certify their opaque memory peak.
#[derive(Clone, Debug)]
pub struct CudaCudnnConfig {
    pub library_path: PathBuf,
    /// Trusted, immutable native dependency files, loaded in this order before
    /// cuDNN. Empty preserves the existing deployment-loader behavior. Explicit
    /// dependencies currently require the Linux GNU loader; no environment or
    /// global symbol visibility is changed. Explicit dependencies stay mapped
    /// for the process lifetime, including between successive runtimes. Restart
    /// the process to switch deployments. Their memory belongs to this same
    /// declared opaque allowance, which is not a measured upper bound.
    pub dependency_libraries: Vec<PathBuf>,
    pub opaque_memory_bytes: u64,
    pub workspace_limit_bytes: u64,
    pub opaque_memory_profile: String,
}

/// An automatically discovered library must target the same CUDA major as the
/// linked backend. Explicit deployments may already provide a separate runtime.
#[derive(Clone, Copy)]
pub enum CudnnLibrarySelection<'a> {
    Explicit(&'a CudaCudnnConfig),
    Discovered(&'a CudaCudnnConfig),
}

impl<'a> From<&'a CudaCudnnConfig> for CudnnLibrarySelection<'a> {
    fn from(config: &'a CudaCudnnConfig) -> Self {
        Self::Explicit(config)
    }
}

impl CudaCudnnConfig {
    pub(crate) fn validate(&self) -> Result<(), CudaDeviceRuntimeError> {
        if !self.library_path.is_absolute()
            || self.opaque_memory_bytes == 0
            || self.workspace_limit_bytes > isize::MAX as u64
            || self.opaque_memory_profile.trim().is_empty()
            || self.opaque_memory_profile.len() > 256
            || self
                .opaque_memory_profile
                .bytes()
                .any(|b| b.is_ascii_control())
        {
            return Err(CudaDeviceRuntimeError::contract(
                "cuDNN requires an absolute library path, positive opaque allowance, bounded workspace and versioned profile",
            ));
        }
        dependencies::validate_paths(&self.dependency_libraries)
            .map_err(CudaDeviceRuntimeError::contract)?;
        Ok(())
    }
}

/// All dimensions and byte ranges are checked by the provider before this
/// descriptor reaches a submitted command. Input may be explicit-pad scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CudnnConv2dDescriptor {
    pub scalar: CudnnConvScalar,
    pub input: [i32; 4],
    pub filter: [i32; 4],
    pub output: [i32; 4],
    pub padding: [i32; 2],
    pub stride: [i32; 2],
    pub dilation: [i32; 2],
    pub groups: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConvolutionDirection {
    Forward,
    BackwardData,
}
impl ConvolutionDirection {
    fn algorithms(self) -> usize {
        match self {
            Self::Forward => ffi::ALGORITHMS,
            Self::BackwardData => ffi::BACKWARD_DATA_ALGORITHMS,
        }
    }
    fn tag(self) -> u8 {
        match self {
            Self::Forward => 0,
            Self::BackwardData => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ConvolutionAlgorithm {
    algo: i32,
    math_type: i32,
    required_bytes: usize,
}
impl ConvolutionAlgorithm {
    fn validate(self, cap: usize) -> Result<(), String> {
        self.validate_for(cap, CudnnConvScalar::Bf16)
    }
    fn validate_for(self, cap: usize, scalar: CudnnConvScalar) -> Result<(), String> {
        self.validate_direction(cap, scalar, ConvolutionDirection::Forward)
    }
    fn validate_direction(
        self,
        cap: usize,
        scalar: CudnnConvScalar,
        direction: ConvolutionDirection,
    ) -> Result<(), String> {
        if !(0..direction.algorithms() as i32).contains(&self.algo)
            || !scalar.permits_math(self.math_type)
            || self.required_bytes > cap
        {
            return Err(
                "cuDNN convolution selection exceeds admitted algorithm/math/workspace policy"
                    .into(),
            );
        }
        Ok(())
    }

    fn validate_workspace(self, workspace: u64, bytes: u64) -> Result<(), String> {
        if bytes != self.required_bytes as u64 || (bytes == 0) != (workspace == 0) {
            return Err("cuDNN workspace differs from prepared actual requirement".into());
        }
        Ok(())
    }
}

/// Immutable metadata prepared before resource admission. The compiled plan and
/// each encoded command retain this exact selection and its native owner.
/// There is no separate convolution cache or limit on retained shape records.
pub(crate) struct PreparedConv {
    workspace_limit_bytes: u64,
    owner: Arc<CudaCudnnOwner>,
    shape: ConvolutionDimensions,
    direction: ConvolutionDirection,
    selected: ConvolutionAlgorithm,
    fingerprint: String,
}

impl PreparedConv {
    pub(crate) fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub(crate) fn workspace_bytes(&self) -> u64 {
        self.selected.required_bytes as u64
    }

    pub(crate) fn validate_invocation(
        &self,
        owner: &Arc<CudaCudnnOwner>,
        shape: impl Into<ConvolutionDimensions>,
        fingerprint: Option<&str>,
    ) -> Result<(), String> {
        self.validate_direction_invocation(
            owner,
            shape.into(),
            fingerprint,
            ConvolutionDirection::Forward,
        )
    }

    pub(crate) fn validate_transposed_invocation(
        &self,
        owner: &Arc<CudaCudnnOwner>,
        shape: CudnnConv2dDescriptor,
        fingerprint: Option<&str>,
    ) -> Result<(), String> {
        self.validate_direction_invocation(
            owner,
            shape.into(),
            fingerprint,
            ConvolutionDirection::BackwardData,
        )
    }

    fn validate_direction_invocation(
        &self,
        owner: &Arc<CudaCudnnOwner>,
        shape: ConvolutionDimensions,
        fingerprint: Option<&str>,
        direction: ConvolutionDirection,
    ) -> Result<(), String> {
        if self.direction != direction
            || !Arc::ptr_eq(&self.owner, owner)
            || self.shape != shape
            || fingerprint != Some(self.fingerprint())
        {
            return Err("cuDNN convolution owner/shape/prepared identity mismatch".into());
        }
        self.selected.validate_direction(
            self.workspace_limit_bytes as usize,
            self.shape.scalar(),
            direction,
        )
    }

    /// Submission only consumes the admitted selection; it never queries an
    /// algorithm or workspace size. All bindings remain command-owned.
    pub(crate) fn convolution(
        &self,
        stream: &CudaStream,
        input: u64,
        filter: u64,
        output: u64,
        workspace: u64,
        workspace_bytes: u64,
    ) -> Result<(), CudaDeviceRuntimeError> {
        self.execute_convolution(
            ConvolutionDirection::Forward,
            stream,
            input,
            filter,
            output,
            workspace,
            workspace_bytes,
        )
    }

    /// The descriptor is the ordinary convolution's dual: shape.input is dx
    /// (the transposed output), shape.output is dy (the transposed input), and
    /// the filter is IOHW. The argument order remains logical input/filter/output.
    pub(crate) fn transposed_convolution(
        &self,
        stream: &CudaStream,
        input_dy: u64,
        filter: u64,
        output_dx: u64,
        workspace: u64,
        workspace_bytes: u64,
    ) -> Result<(), CudaDeviceRuntimeError> {
        self.execute_convolution(
            ConvolutionDirection::BackwardData,
            stream,
            input_dy,
            filter,
            output_dx,
            workspace,
            workspace_bytes,
        )
    }

    fn execute_convolution(
        &self,
        direction: ConvolutionDirection,
        stream: &CudaStream,
        input: u64,
        filter: u64,
        output: u64,
        workspace: u64,
        workspace_bytes: u64,
    ) -> Result<(), CudaDeviceRuntimeError> {
        if self.direction != direction {
            return Err(CudaDeviceRuntimeError::contract(
                "cuDNN convolution direction differs from prepared selection",
            ));
        }
        self.selected
            .validate_direction(
                self.workspace_limit_bytes as usize,
                self.shape.scalar(),
                direction,
            )
            .map_err(CudaDeviceRuntimeError::contract)?;
        self.selected
            .validate_workspace(workspace, workspace_bytes)
            .map_err(CudaDeviceRuntimeError::contract)?;
        let mut guard = self
            .owner
            .inner
            .lock()
            .map_err(|_| CudaDeviceRuntimeError::contract("cuDNN owner is poisoned"))?;
        let native = guard
            .as_mut()
            .ok_or_else(|| CudaDeviceRuntimeError::contract("cuDNN owner is closed"))?;
        if native.failed {
            return Err(CudaDeviceRuntimeError::contract(
                "cuDNN owner requires quarantine",
            ));
        }
        native
            .context
            .bind_to_thread()
            .map_err(|e| CudaDeviceRuntimeError::driver("cuDNN execution context bind", e))?;
        unsafe {
            native.convolution(
                stream,
                direction,
                self.shape,
                self.selected,
                input,
                filter,
                output,
                workspace,
            )
        }
        .map_err(CudaDeviceRuntimeError::contract)
    }
}

/// Native errors and unwinds retain quarantine. A fully successful preparation
/// or forward call is the only path that restores the reusable owner state.
fn guarded_convolution<T>(
    failed: &mut bool,
    operation: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    if *failed {
        return Err("cuDNN owner requires quarantine".into());
    }
    *failed = true;
    let result = operation()?;
    *failed = false;
    Ok(result)
}

/// A successful native query can still have no selection inside the policy
/// cap. Reject that prepared plan without quarantining the reusable owner.
/// Native query failures and unwinds remain inside the guarded boundary.
fn prepare_convolution_selection(
    failed: &mut bool,
    workspace_cap: usize,
    query: impl FnOnce() -> Result<Option<ConvolutionAlgorithm>, String>,
) -> Result<ConvolutionAlgorithm, String> {
    prepare_convolution_selection_for(failed, workspace_cap, CudnnConvScalar::Bf16, query)
}
fn prepare_convolution_selection_for(
    failed: &mut bool,
    workspace_cap: usize,
    scalar: CudnnConvScalar,
    query: impl FnOnce() -> Result<Option<ConvolutionAlgorithm>, String>,
) -> Result<ConvolutionAlgorithm, String> {
    prepare_convolution_selection_direction(
        failed,
        workspace_cap,
        scalar,
        ConvolutionDirection::Forward,
        query,
    )
}
fn prepare_convolution_selection_direction(
    failed: &mut bool,
    workspace_cap: usize,
    scalar: CudnnConvScalar,
    direction: ConvolutionDirection,
    query: impl FnOnce() -> Result<Option<ConvolutionAlgorithm>, String>,
) -> Result<ConvolutionAlgorithm, String> {
    let selected = guarded_convolution(failed, query)?
        .ok_or("no deterministic cuDNN convolution fits configured workspace policy")?;
    selected.validate_direction(workspace_cap, scalar, direction)?;
    Ok(selected)
}

pub(crate) struct CudaCudnnOwner {
    inner: Mutex<Option<NativeOwner>>,
    fingerprint: String,
    workspace_limit_bytes: u64,
}

struct NativeOwner {
    handle: Handle,
    input: Descriptor,
    output: Descriptor,
    filter: Descriptor,
    convolution: Descriptor,
    failed: bool,
    // Native objects are explicitly destroyed before any of these fields.
    api: Api,
    context: Arc<CudaContext>,
    _opaque: DeviceCapacityRetention,
    _bootstrap: DeviceCapacityRetention,
}

// Access is serialized by CudaCudnnOwner.inner; every access binds the original
// CUDA context to the calling thread. No raw handle escapes this module.
unsafe impl Send for NativeOwner {}

fn validate_discovered_cuda_major(
    cudart: usize,
    backend: u32,
) -> Result<(), CudaDeviceRuntimeError> {
    if cudart / 1000 != (backend / 1000) as usize {
        return Err(CudaDeviceRuntimeError::contract(format!(
            "discovered cuDNN was built for CUDA {cudart}; Ferrum was built for CUDA {backend}. Install cuDNN for CUDA {} or explicitly configure your compatible libraries", backend / 1000
        )));
    }
    Ok(())
}

impl CudaDeviceRuntime {
    /// Check an automatically configured cuDNN library against this CUDA
    /// build. Use the regular admitted owner so library loading, context
    /// binding, version checks and cleanup obey the same rules as execution.
    /// This submits no work and retains no handle on success.
    pub fn check_cudnn_compatibility(
        &self,
        config: &CudaCudnnConfig,
    ) -> Result<(), CudaDeviceRuntimeError> {
        CudaCudnnOwner::new(self, CudnnLibrarySelection::Discovered(config)).map(drop)
    }
}

impl CudaCudnnOwner {
    pub(crate) fn new<'a>(
        runtime: &CudaDeviceRuntime,
        selection: impl Into<CudnnLibrarySelection<'a>>,
    ) -> Result<Arc<Self>, CudaDeviceRuntimeError> {
        let selection = selection.into();
        let (CudnnLibrarySelection::Explicit(config) | CudnnLibrarySelection::Discovered(config)) =
            selection;
        config.validate()?;
        // Hash streams bounded stack chunks, never a library-sized payload Vec.
        // The complete sibling bundle is pinned as deployment provenance;
        // callers must not replace it or preload a conflicting cuDNN instance.
        let library_identity = library_fingerprint(config)?;
        let dependencies = dependencies::Selection::prepare(&config.dependency_libraries)
            .map_err(CudaDeviceRuntimeError::contract)?;
        dependencies
            .validate_loader_support()
            .map_err(CudaDeviceRuntimeError::contract)?;
        let bootstrap = runtime.tensor_bootstrap_retention()?;
        let opaque = runtime.reserve_tensor_opaque(config.opaque_memory_bytes)?;
        let context = Arc::clone(runtime.context());
        context
            .bind_to_thread()
            .map_err(|e| CudaDeviceRuntimeError::driver("cuDNN context bind", e))?;
        let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            Api::load(&config.library_path, &dependencies)
        }));
        let api = match loaded {
            Ok(Ok(api)) => api,
            Ok(Err(error)) => {
                // A native library initializer may have partially run.
                std::mem::forget((opaque, bootstrap, context));
                return Err(CudaDeviceRuntimeError::contract(error));
            }
            Err(payload) => {
                std::mem::forget((opaque, bootstrap, context));
                std::panic::resume_unwind(payload);
            }
        };
        let version = unsafe { (api.version)() };
        if !(90_000..100_000).contains(&version) {
            std::mem::forget((api, opaque, bootstrap, context));
            return Err(CudaDeviceRuntimeError::contract(format!(
                "cuDNN 9 is required, got {version}"
            )));
        }
        if matches!(selection, CudnnLibrarySelection::Discovered(_)) {
            let built_for = unsafe { (api.cudart_version)() };
            if let Err(error) =
                validate_discovered_cuda_major(built_for, cudarc::driver::sys::CUDA_VERSION)
            {
                std::mem::forget((api, opaque, bootstrap, context));
                return Err(error);
            }
        }
        let mut native = NativeOwner {
            handle: std::ptr::null_mut(),
            input: std::ptr::null_mut(),
            output: std::ptr::null_mut(),
            filter: std::ptr::null_mut(),
            convolution: std::ptr::null_mut(),
            failed: false,
            api,
            context,
            _opaque: opaque,
            _bootstrap: bootstrap,
        };
        let created = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            check((native.api.create)(&mut native.handle), "create handle")?;
            check(
                (native.api.create_tensor)(&mut native.input),
                "create input descriptor",
            )?;
            check(
                (native.api.create_tensor)(&mut native.output),
                "create output descriptor",
            )?;
            check(
                (native.api.create_filter)(&mut native.filter),
                "create filter descriptor",
            )?;
            check(
                (native.api.create_convolution)(&mut native.convolution),
                "create convolution descriptor",
            )
        }));
        match created {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                std::mem::forget(native);
                return Err(CudaDeviceRuntimeError::contract(error));
            }
            Err(payload) => {
                std::mem::forget(native);
                std::panic::resume_unwind(payload);
            }
        }
        let mut digest = Sha256::new();
        digest.update(library_identity);
        digest.update(dependencies.fingerprint());
        digest.update(version.to_le_bytes());
        digest.update(config.opaque_memory_bytes.to_le_bytes());
        digest.update(config.workspace_limit_bytes.to_le_bytes());
        digest.update(config.opaque_memory_profile.as_bytes());
        digest.update(include_bytes!("cudnn.rs"));
        digest.update(include_bytes!("cudnn/convolution_scalar.rs"));
        digest.update(include_bytes!("cudnn/ffi.rs"));
        digest.update(include_bytes!("cudnn/dependencies.rs"));
        digest.update(include_bytes!("cudnn/dependencies/linux.rs"));
        digest.update(include_bytes!("cudnn/sdpa.rs"));
        digest.update(include_bytes!("cudnn/sdpa/native.rs"));
        digest.update(include_bytes!("cudnn/sdpa/native/causal.rs"));
        Ok(Arc::new(Self {
            inner: Mutex::new(Some(native)),
            fingerprint: format!("{:x}", digest.finalize()),
            workspace_limit_bytes: config.workspace_limit_bytes,
        }))
    }

    pub(crate) fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    pub(crate) fn workspace_limit_bytes(&self) -> u64 {
        self.workspace_limit_bytes
    }

    /// Query a deterministic algorithm and its actual workspace before the
    /// provider publishes its resource estimate. No payload or device workspace
    /// is allocated here, and the selection is not reconstructed during encode.
    pub(crate) fn prepare_convolution(
        self: &Arc<Self>,
        shape: impl Into<ConvolutionDimensions>,
    ) -> Result<Arc<PreparedConv>, CudaDeviceRuntimeError> {
        self.prepare_convolution_with_limit(shape, self.workspace_limit_bytes())
    }

    pub(crate) fn prepare_convolution_with_limit(
        self: &Arc<Self>,
        shape: impl Into<ConvolutionDimensions>,
        workspace_limit_bytes: u64,
    ) -> Result<Arc<PreparedConv>, CudaDeviceRuntimeError> {
        self.prepare_convolution_direction(
            shape.into(),
            ConvolutionDirection::Forward,
            workspace_limit_bytes,
        )
    }

    /// Prepare backward-data as a transposed convolution using the same native
    /// descriptors and owner. The provider supplies the checked dual geometry.
    pub(crate) fn prepare_transposed_convolution(
        self: &Arc<Self>,
        shape: CudnnConv2dDescriptor,
    ) -> Result<Arc<PreparedConv>, CudaDeviceRuntimeError> {
        self.prepare_convolution_direction(
            shape.into(),
            ConvolutionDirection::BackwardData,
            self.workspace_limit_bytes(),
        )
    }

    fn prepare_convolution_direction(
        self: &Arc<Self>,
        shape: ConvolutionDimensions,
        direction: ConvolutionDirection,
        workspace_limit_bytes: u64,
    ) -> Result<Arc<PreparedConv>, CudaDeviceRuntimeError> {
        if let ConvolutionDimensions::Spatial3(s) = shape {
            s.validate().map_err(CudaDeviceRuntimeError::contract)?;
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| CudaDeviceRuntimeError::contract("cuDNN owner is poisoned"))?;
        let native = guard
            .as_mut()
            .ok_or_else(|| CudaDeviceRuntimeError::contract("cuDNN owner is closed"))?;
        if native.failed {
            return Err(CudaDeviceRuntimeError::contract(
                "cuDNN owner requires quarantine",
            ));
        }
        native
            .context
            .bind_to_thread()
            .map_err(|e| CudaDeviceRuntimeError::driver("cuDNN preparation context bind", e))?;
        let selected =
            unsafe { native.prepare_convolution(shape, direction, workspace_limit_bytes as usize) }
                .map_err(CudaDeviceRuntimeError::contract)?;
        Ok(Arc::new(PreparedConv {
            workspace_limit_bytes,
            owner: Arc::clone(self),
            shape,
            direction,
            selected,
            fingerprint: convolution_direction_fingerprint(
                self.fingerprint(),
                shape,
                workspace_limit_bytes,
                selected,
                direction,
            ),
        }))
    }
}

#[derive(Clone, Copy)]
struct ConvolutionDescriptors {
    input: Descriptor,
    output: Descriptor,
    filter: Descriptor,
    convolution: Descriptor,
}

impl ConvolutionDescriptors {
    unsafe fn configure(self, a: &Api, shape: ConvolutionDimensions) -> Result<(), String> {
        let s = match shape {
            ConvolutionDimensions::Spatial2(s) => s,
            ConvolutionDimensions::Spatial3(s) => return self.configure3d(a, s),
        };
        check(
            (a.set_tensor)(
                self.input,
                ffi::NCHW,
                s.scalar.data_type(),
                s.input[0],
                s.input[1],
                s.input[2],
                s.input[3],
            ),
            "set input",
        )?;
        check(
            (a.set_tensor)(
                self.output,
                ffi::NCHW,
                s.scalar.data_type(),
                s.output[0],
                s.output[1],
                s.output[2],
                s.output[3],
            ),
            "set output",
        )?;
        check(
            (a.set_filter)(
                self.filter,
                s.scalar.data_type(),
                ffi::NCHW,
                s.filter[0],
                s.filter[1],
                s.filter[2],
                s.filter[3],
            ),
            "set filter",
        )?;
        check(
            (a.set_convolution)(
                self.convolution,
                s.padding[0],
                s.padding[1],
                s.stride[0],
                s.stride[1],
                s.dilation[0],
                s.dilation[1],
                ffi::CROSS_CORRELATION,
                ffi::FLOAT,
            ),
            "set convolution",
        )?;
        check((a.set_groups)(self.convolution, s.groups), "set groups")
    }
}

impl NativeOwner {
    fn convolution_descriptors(&self) -> ConvolutionDescriptors {
        ConvolutionDescriptors {
            input: self.input,
            output: self.output,
            filter: self.filter,
            convolution: self.convolution,
        }
    }

    unsafe fn prepare_convolution(
        &mut self,
        shape: ConvolutionDimensions,
        direction: ConvolutionDirection,
        workspace_cap: usize,
    ) -> Result<ConvolutionAlgorithm, String> {
        let d = self.convolution_descriptors();
        let a = &self.api;
        let handle = self.handle;
        let started = Instant::now();
        let selected = prepare_convolution_selection_direction(
            &mut self.failed,
            workspace_cap,
            shape.scalar(),
            direction,
            || unsafe {
                check(
                    (a.set_stream)(handle, std::ptr::null_mut()),
                    "clear stream for convolution preparation",
                )?;
                d.configure(a, shape)?;
                check(
                    (a.set_math)(d.convolution, shape.scalar().requested_math()),
                    "set math policy",
                )?;
                let mut candidates = [ForwardPerformance::default(); ffi::ALGORITHMS];
                let mut count = 0;
                let (query, workspace_query, first, second, result) = match direction {
                    ConvolutionDirection::Forward => {
                        (a.algorithms, a.workspace, d.input, d.filter, d.output)
                    }
                    ConvolutionDirection::BackwardData => (
                        a.backward_algorithms,
                        a.backward_workspace,
                        d.filter,
                        d.output,
                        d.input,
                    ),
                };
                check(
                    query(
                        handle,
                        first,
                        second,
                        d.convolution,
                        result,
                        direction.algorithms() as i32,
                        &mut count,
                        candidates.as_mut_ptr(),
                    ),
                    "query convolution algorithms",
                )?;
                let count = usize::try_from(count)
                    .ok()
                    .filter(|&n| n > 0 && n <= direction.algorithms())
                    .ok_or("cuDNN returned an invalid algorithm count")?;
                let Some(candidate) = choose_algorithm_direction(
                    &candidates[..count],
                    workspace_cap,
                    shape.scalar(),
                    direction,
                ) else {
                    return Ok(None);
                };
                check(
                    (a.set_math)(d.convolution, candidate.math_type),
                    "set selected math type",
                )?;
                let mut required = 0;
                check(
                    workspace_query(
                        handle,
                        first,
                        second,
                        d.convolution,
                        result,
                        candidate.algo,
                        &mut required,
                    ),
                    "query workspace",
                )?;
                Ok(Some(ConvolutionAlgorithm {
                    algo: candidate.algo,
                    math_type: candidate.math_type,
                    required_bytes: required,
                }))
            },
        )?;
        tracing::debug!(
            shape = ?shape,
            direction = ?direction,
            workspace_cap_bytes = workspace_cap,
            algorithm = selected.algo,
            math_type = selected.math_type,
            required_workspace_bytes = selected.required_bytes,
            selection_query_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            "cuDNN convolution prepared selection"
        );
        Ok(selected)
    }

    unsafe fn convolution(
        &mut self,
        stream: &CudaStream,
        direction: ConvolutionDirection,
        shape: ConvolutionDimensions,
        selected: ConvolutionAlgorithm,
        input: u64,
        filter: u64,
        output: u64,
        workspace: u64,
    ) -> Result<(), String> {
        let d = self.convolution_descriptors();
        let a = &self.api;
        let handle = self.handle;
        guarded_convolution(&mut self.failed, || unsafe {
            check(
                (a.set_stream)(handle, stream.cu_stream() as *mut c_void),
                "set stream",
            )?;
            d.configure(a, shape)?;
            check(
                (a.set_math)(d.convolution, selected.math_type),
                "set selected math type",
            )?;
            let alpha = 1.0_f32;
            let beta = 0.0_f32;
            let (execute, first, first_data, second, second_data, result) = match direction {
                ConvolutionDirection::Forward => {
                    (a.forward, d.input, input, d.filter, filter, d.output)
                }
                ConvolutionDirection::BackwardData => {
                    (a.backward_data, d.filter, filter, d.output, input, d.input)
                }
            };
            check(
                execute(
                    handle,
                    (&alpha as *const f32).cast(),
                    first,
                    first_data as *const c_void,
                    second,
                    second_data as *const c_void,
                    d.convolution,
                    selected.algo,
                    workspace as *mut c_void,
                    selected.required_bytes,
                    (&beta as *const f32).cast(),
                    result,
                    output as *mut c_void,
                ),
                match direction {
                    ConvolutionDirection::Forward => "convolution forward",
                    ConvolutionDirection::BackwardData => "convolution backward data",
                },
            )?;
            check((a.set_stream)(handle, std::ptr::null_mut()), "clear stream")
        })
    }

    fn destroy(&mut self) -> bool {
        if self.failed || self.context.bind_to_thread().is_err() {
            return false;
        }
        unsafe {
            for (pointer, destroy) in [
                (&mut self.convolution, self.api.destroy_convolution),
                (&mut self.filter, self.api.destroy_filter),
                (&mut self.output, self.api.destroy_tensor),
                (&mut self.input, self.api.destroy_tensor),
            ] {
                if !pointer.is_null() && destroy(*pointer) != ffi::SUCCESS {
                    return false;
                }
                *pointer = std::ptr::null_mut();
            }
            if !self.handle.is_null() && (self.api.destroy)(self.handle) != ffi::SUCCESS {
                return false;
            }
            self.handle = std::ptr::null_mut();
        }
        true
    }
}

impl Drop for CudaCudnnOwner {
    fn drop(&mut self) {
        let owner = self
            .inner
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(mut native) = owner {
            if !native.destroy() {
                std::mem::forget(native);
            }
        }
    }
}

fn choose_algorithm(candidates: &[ForwardPerformance], cap: usize) -> Option<ForwardPerformance> {
    choose_algorithm_for(candidates, cap, CudnnConvScalar::Bf16)
}
fn choose_algorithm_for(
    candidates: &[ForwardPerformance],
    cap: usize,
    scalar: CudnnConvScalar,
) -> Option<ForwardPerformance> {
    choose_algorithm_direction(candidates, cap, scalar, ConvolutionDirection::Forward)
}
fn choose_algorithm_direction(
    candidates: &[ForwardPerformance],
    cap: usize,
    scalar: CudnnConvScalar,
    direction: ConvolutionDirection,
) -> Option<ForwardPerformance> {
    candidates.iter().copied().find(|c| {
        c.status == ffi::SUCCESS
            && c.determinism == ffi::DETERMINISTIC
            && c.memory <= cap
            && (0..direction.algorithms() as i32).contains(&c.algo)
            && scalar.permits_math(c.math_type)
    })
}

fn convolution_fingerprint(
    owner: &str,
    shape: CudnnConv2dDescriptor,
    workspace_cap: u64,
    selected: ConvolutionAlgorithm,
) -> String {
    convolution_direction_fingerprint(
        owner,
        shape,
        workspace_cap,
        selected,
        ConvolutionDirection::Forward,
    )
}
fn convolution_direction_fingerprint(
    owner: &str,
    shape: impl Into<ConvolutionDimensions>,
    workspace_cap: u64,
    selected: ConvolutionAlgorithm,
    direction: ConvolutionDirection,
) -> String {
    let shape = match shape.into() {
        ConvolutionDimensions::Spatial2(s) => s,
        ConvolutionDimensions::Spatial3(s) => {
            return s.fingerprint(owner, workspace_cap, selected, direction)
        }
    };
    let mut digest = Sha256::new();
    digest.update(b"cuda.cudnn.conv2d.prepared-direction-actual-workspace.v2");
    digest.update([direction.tag()]);
    digest.update(owner.as_bytes());
    digest.update([shape.scalar.tag()]);
    for dimensions in [shape.input, shape.filter, shape.output] {
        for value in dimensions {
            digest.update(value.to_le_bytes());
        }
    }
    for dimensions in [shape.padding, shape.stride, shape.dilation] {
        for value in dimensions {
            digest.update(value.to_le_bytes());
        }
    }
    digest.update(shape.groups.to_le_bytes());
    digest.update(workspace_cap.to_le_bytes());
    digest.update(selected.algo.to_le_bytes());
    digest.update(selected.math_type.to_le_bytes());
    digest.update((selected.required_bytes as u64).to_le_bytes());
    format!("{:x}", digest.finalize())
}

fn library_fingerprint(config: &CudaCudnnConfig) -> Result<[u8; 32], CudaDeviceRuntimeError> {
    let directory = config
        .library_path
        .parent()
        .ok_or_else(|| CudaDeviceRuntimeError::contract("cuDNN library has no parent"))?;
    let mut digest = Sha256::new();
    let paths = [
        config.library_path.clone(),
        directory.join("libcudnn_cnn.so.9"),
        directory.join("libcudnn_ops.so.9"),
        directory.join("libcudnn_graph.so.9"),
        directory.join("libcudnn_heuristic.so.9"),
        directory.join("libcudnn_engines_precompiled.so.9"),
        directory.join("libcudnn_engines_runtime_compiled.so.9"),
    ];
    let mut chunk = [0_u8; 64 * 1024];
    for path in paths {
        let mut file = File::open(&path).map_err(|e| {
            CudaDeviceRuntimeError::contract(format!("cuDNN identity {}: {e}", path.display()))
        })?;
        let length = file
            .metadata()
            .map_err(|e| CudaDeviceRuntimeError::contract(e.to_string()))?
            .len();
        digest.update(length.to_le_bytes());
        loop {
            let count = file
                .read(&mut chunk)
                .map_err(|e| CudaDeviceRuntimeError::contract(e.to_string()))?;
            if count == 0 {
                break;
            }
            digest.update(&chunk[..count]);
        }
    }
    Ok(digest.finalize().into())
}

#[cfg(test)]
mod tests;
