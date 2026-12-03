use ferrum_native_ops::sage_dense::{Bindings, GroupBindings, GroupRequest, Info, Request};
use std::{
    error::Error,
    ffi::{c_void, OsStr},
};

type Prepare<R> = unsafe extern "C" fn(*const R, *mut Info) -> i32;
type Run<R, B> = unsafe extern "C" fn(*const R, *const B, *mut c_void) -> i32;

pub(super) struct Boundary {
    pub prepare: Prepare<Request>,
    pub run: Run<Request, Bindings>,
    pub group_prepare: Option<Prepare<GroupRequest>>,
    pub group_run: Option<Run<GroupRequest, GroupBindings>>,
    // The dynamic symbol addresses remain valid for the entire qualification.
    _library: Option<libloading::Library>,
}
impl Boundary {
    pub(super) fn load(path: &OsStr) -> Result<Self, Box<dyn Error>> {
        if path == "--locked" {
            return Self::linked();
        }
        let library = unsafe { libloading::Library::new(path)? };
        Ok(unsafe {
            Self {
                prepare: *library.get(b"ferrum_sage_dense_prepare_v1\\0")?,
                run: *library.get(b"ferrum_sage_dense_run_v1\\0")?,
                group_prepare: *library.get(b"ferrum_sage_dense_group_prepare_v1\\0")?,
                group_run: *library.get(b"ferrum_sage_dense_group_run_v1\\0")?,
                _library: Some(library),
            }
        })
    }
    #[cfg(not(feature = "cuda-sage-dense-attention"))]
    fn linked() -> Result<Self, Box<dyn Error>> {
        Err("--locked requires the cuda-sage-dense-attention package feature".into())
    }
    #[cfg(feature = "cuda-sage-dense-attention")]
    fn linked() -> Result<Self, Box<dyn Error>> {
        let artifacts = ferrum_kernels::native_ops::compiled_native_operator_artifacts();
        if !artifacts
            .iter()
            .any(|a| a.operator == ferrum_native_ops::sage_dense::OPERATOR)
        {
            return Err("linked operator inventory is missing dense SageAttention".into());
        }
        unsafe extern "C" {
            fn ferrum_sage_dense_prepare_v1(r: *const Request, i: *mut Info) -> i32;
            fn ferrum_sage_dense_run_v1(
                r: *const Request,
                b: *const Bindings,
                stream: *mut c_void,
            ) -> i32;
            fn ferrum_sage_dense_group_prepare_v1(r: *const GroupRequest, i: *mut Info) -> i32;
            fn ferrum_sage_dense_group_run_v1(
                r: *const GroupRequest,
                b: *const GroupBindings,
                stream: *mut c_void,
            ) -> i32;
        }
        Ok(Self {
            prepare: ferrum_sage_dense_prepare_v1,
            run: ferrum_sage_dense_run_v1,
            group_prepare: Some(ferrum_sage_dense_group_prepare_v1),
            group_run: Some(ferrum_sage_dense_group_run_v1),
            _library: None,
        })
    }
}
