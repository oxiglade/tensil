use crate::{Error, Result};
use cubecl_core::{self as cubecl, prelude::*, Compiler};
use cubecl_cpp::shared::CppCompiler;
use std::ffi::{CStr, CString};
use std::sync::LazyLock;

pub(crate) const THREADS: u32 = 128;

#[cube(no_debug_symbols)]
fn gather(src: &[u32], dst: &mut [u32], count: u32, q: u32, k: u32, r: u32) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let row = i / k;
        let col = i % k;
        let last = k - q + row % q;
        dst[i as usize] = if col <= last && last - col < r {
            src[(row * r + (last - col)) as usize]
        } else {
            0u32
        };
    }
}

#[cfg(tensil_metal)]
#[cube(no_debug_symbols)]
fn metal(src: &[u32], dst: &mut [u32], size: &[u32]) {
    // RunSize starts with rows, width, rank, shape[0], shape[1].
    gather(src, dst, size[0], size[3], size[4], size[1]);
}

pub(crate) fn source() -> Result<&'static CStr> {
    static SOURCE: LazyLock<Result<CString>> = LazyLock::new(lower);
    SOURCE.as_deref().map_err(|&e| e)
}

fn lower() -> Result<CString> {
    let builder = KernelBuilder::new(
        KernelSettings::new(
            CubeDim::new_1d(THREADS).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
        .no_debug_info()
        .kernel_name("gather_relative_bias"),
    );
    let scope = &builder.scope;
    let buffer = |slot| {
        slice::from_raw_parts::<u32>(
            scope,
            scope.global(slot, None, u32::__expand_as_type(scope)),
            0usize.into_expand(scope),
            (u32::MAX as usize).into_expand(scope),
        )
    };
    let (src, mut dst) = (buffer(0), buffer(1));
    #[cfg(tensil_metal)]
    let mut compiler = {
        metal::expand(scope, &src, &mut dst, &buffer(2));
        CppCompiler::<cubecl_cpp::target::Metal>::default()
    };
    #[cfg(tensil_cuda)]
    let mut compiler = {
        use cubecl::ir::FuncOpExt;
        let arg = || {
            let id = scope
                .state()
                .entry_func
                .push_argument(scope.ctx(), u32::__expand_as_type(scope));
            scope.kernel_arg(id).into()
        };
        gather::expand(scope, &src, &mut dst, arg(), arg(), arg(), arg());
        CppCompiler::<cubecl_cpp::target::Cuda>::default()
    };
    let kernel = compiler
        .compile(builder.build(), &Default::default())
        .map_err(|_| Error::Device("could not lower relative bias gather"))?;
    CString::new(kernel.source).map_err(|_| Error::Invalid("invalid relative bias gather source"))
}
