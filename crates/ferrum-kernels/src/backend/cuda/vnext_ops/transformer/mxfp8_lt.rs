//! Zero-workspace cuBLASLt TN projection with UE8M0 scales in 128x4 tiles.
use super::CudaDeviceRuntimeError;
use cudarc::cublaslt::{result as lt, sys};
use cudarc::driver::{CudaContext, CudaStream};
use std::{
    collections::VecDeque,
    ffi::c_void,
    mem::size_of_val,
    ptr,
    sync::{Arc, Mutex},
};

// These CUDA 12.8 attributes have a stable C ABI; older CUDA SDK enum bindings
// omit them. device_supported checks the loaded library before creating a plan.
unsafe extern "C" {
    fn cublasLtMatmulDescSetAttribute(
        desc: sys::cublasLtMatmulDesc_t,
        attr: i32,
        value: *const c_void,
        bytes: usize,
    ) -> sys::cublasStatus_t;
}
struct Layout(sys::cublasLtMatrixLayout_t);
impl Layout {
    fn new(
        ty: sys::cudaDataType_t,
        rows: i32,
        cols: i32,
        ld: i32,
    ) -> Result<Self, lt::CublasError> {
        lt::create_matrix_layout(ty, rows as u64, cols as u64, i64::from(ld)).map(Self)
    }
}
impl Drop for Layout {
    fn drop(&mut self) {
        unsafe {
            let _ = lt::destroy_matrix_layout(self.0);
        }
    }
}
struct Desc(sys::cublasLtMatmulDesc_t);
impl Desc {
    fn set<T>(&self, attr: i32, value: &T) -> Result<(), lt::CublasError> {
        unsafe {
            cublasLtMatmulDescSetAttribute(
                self.0,
                attr,
                ptr::from_ref(value).cast(),
                size_of_val(value),
            )
            .result()
        }
    }
}
impl Drop for Desc {
    fn drop(&mut self) {
        unsafe {
            let _ = lt::destroy_matmul_desc(self.0);
        }
    }
}
struct Preference(sys::cublasLtMatmulPreference_t);
impl Drop for Preference {
    fn drop(&mut self) {
        unsafe {
            let _ = lt::destroy_matmul_pref(self.0);
        }
    }
}
struct Plan {
    desc: Desc,
    weights: Layout,
    inputs: Layout,
    outputs: Layout,
    algo: sys::cublasLtMatmulAlgo_t,
}
impl Plan {
    fn new(
        handle: sys::cublasLtHandle_t,
        [m, n, k, ld]: [i32; 4],
        scales: [u64; 2],
    ) -> Result<Self, lt::CublasError> {
        use sys::cudaDataType_t::*;
        let desc = Desc(lt::create_matmul_desc(
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        )?);
        desc.set(3, &1i32)?; // TRANSA = T; row-major weights, rows = output channels.
        desc.set(31, &2i32)?; // A_SCALE_MODE = VEC32_UE8M0
        desc.set(32, &2i32)?; // B_SCALE_MODE = VEC32_UE8M0
        desc.set(17, &scales[0])?;
        desc.set(18, &scales[1])?;
        let weights = Layout::new(CUDA_R_8F_E4M3, k, n, k)?;
        let inputs = Layout::new(CUDA_R_8F_E4M3, k, m, k)?;
        let outputs = Layout::new(CUDA_R_16BF, n, m, ld)?;
        let pref = Preference(lt::create_matmul_pref()?);
        // cuBLASLt's default preference admits only zero-workspace algorithms.
        let result = unsafe {
            lt::get_matmul_algo_heuristic(
                handle, desc.0, weights.0, inputs.0, outputs.0, outputs.0, pref.0,
            )?
        };
        Ok(Self {
            desc,
            weights,
            inputs,
            outputs,
            algo: result.algo,
        })
    }
}
struct Resident {
    context: Arc<CudaContext>,
    handle: sys::cublasLtHandle_t,
    plans: VecDeque<([i32; 4], Option<Plan>)>,
}
// cuBLASLt accepts handles from any thread with the correct current context.
// All access to the handle and its mutable descriptors is under the mutex.
unsafe impl Send for Resident {}
impl Drop for Resident {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        self.plans.clear();
        unsafe {
            let _ = lt::destroy_handle(self.handle);
        }
    }
}
pub(super) struct Projector(Mutex<Resident>);
fn error(e: lt::CublasError) -> CudaDeviceRuntimeError {
    CudaDeviceRuntimeError::contract(format!("cuBLASLt group-32 MXFP8 projection: {e:?}"))
}
impl Projector {
    pub(super) fn new(context: Arc<CudaContext>) -> Result<Self, CudaDeviceRuntimeError> {
        Ok(Self(Mutex::new(Resident {
            context,
            handle: lt::create_handle().map_err(error)?,
            plans: VecDeque::new(),
        })))
    }
    /// Returns false if cuBLASLt has no zero-workspace algorithm for this shape.
    pub(super) fn project(
        &self,
        stream: &CudaStream,
        shape: [i32; 4],
        matrices: [u64; 2],
        scales: [u64; 2],
        output: u64,
    ) -> Result<bool, CudaDeviceRuntimeError> {
        let mut state = self
            .0
            .lock()
            .map_err(|_| CudaDeviceRuntimeError::contract("MXFP8 handle lock poisoned"))?;
        let index = if let Some(index) = state.plans.iter().position(|(s, _)| *s == shape) {
            index
        } else {
            let plan = match Plan::new(state.handle, shape, scales) {
                Ok(plan) => Some(plan),
                Err(lt::CublasError(sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED)) => None,
                Err(e) => return Err(error(e)),
            };
            // Bound host descriptor retention under varying prefill lengths while
            // keeping differently shaped projections of the current decode batch hot.
            if state.plans.len() == 16 {
                state.plans.pop_front();
            }
            state.plans.push_back((shape, plan));
            state.plans.len() - 1
        };
        let Some(plan) = state.plans[index].1.as_ref() else {
            return Ok(false);
        };
        plan.desc.set(17, &scales[0]).map_err(error)?;
        plan.desc.set(18, &scales[1]).map_err(error)?;
        unsafe {
            lt::matmul(
                state.handle,
                plan.desc.0,
                ptr::from_ref(&1.0f32).cast(),
                ptr::from_ref(&0.0f32).cast(),
                matrices[0] as *const _,
                plan.weights.0,
                matrices[1] as *const _,
                plan.inputs.0,
                output as *const _,
                plan.outputs.0,
                output as *mut _,
                plan.outputs.0,
                &plan.algo,
                ptr::null_mut(),
                0,
                stream.cu_stream().cast(),
            )
        }
        .map_err(error)?;
        Ok(true)
    }
}
