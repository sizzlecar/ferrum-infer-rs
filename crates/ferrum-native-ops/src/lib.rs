//! Native operator ABI and manifest resolver.
//!
//! This crate intentionally does not contain third-party CUDA/C++ operator
//! sources. It only defines the ABI surface and fail-closed artifact resolver
//! used by later release gates and runtime integration work.

pub mod abi;
pub mod artifact_set;
pub mod build_cache;
pub mod build_unit;
pub mod coff;
pub mod cutlass_fp8;
pub mod cutlass_fused_f32_attention;
pub mod cutlass_int8_fused_output;
pub mod cutlass_nvfp4;
pub mod cutlass_spatial_bf16;
pub mod flashinfer_xqa;
pub mod layer_norm_f32_affine_bf16_io;
pub mod manifest;
pub mod registry;
pub mod resolver;
pub mod sage_dense;
pub mod sage_vsa_fp4;
pub mod source_material;
pub mod upstream_extra_linear;
pub mod upstream_linear;
pub mod upstream_q6_f16_linear;
pub mod upstream_q6_f32_linear;

pub use abi::*;
pub use artifact_set::*;
pub use build_cache::*;
pub use build_unit::*;
pub use coff::*;
pub use manifest::*;
pub use registry::*;
pub use resolver::*;
