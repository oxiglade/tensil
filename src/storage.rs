use crate::{Device, Error, Layout, Result, TensorView, WorkingPrecision};
#[cfg(any(tensil_cuda, all(test, tensil_metal)))]
use std::slice;
use std::{cell::Cell, marker::PhantomData};

mod sealed {
    pub trait Primitive: Copy + Default + Send + Sync + 'static {
        const CODE: u32;
        fn bits(self) -> u32;
        fn raw(bits: u32) -> Self;
        fn cast<T: Primitive>(x: T) -> Self;
    }
}

/// Plain tensor elements with no padding or invalid bit patterns. Device masks use `u8`.
pub trait Element: sealed::Primitive {}

macro_rules! primitive {
    ($ty:ty, $code:literal, $bits:expr, $raw:expr) => {
        impl Element for $ty {}
        impl sealed::Primitive for $ty {
            const CODE: u32 = $code;
            fn bits(self) -> u32 {
                ($bits)(self)
            }
            fn raw(bits: u32) -> Self {
                ($raw)(bits)
            }
            fn cast<T: sealed::Primitive>(x: T) -> Self {
                match T::CODE {
                    0 => f32::from_bits(x.bits()) as Self,
                    2 => x.bits() as i32 as Self,
                    _ => x.bits() as Self,
                }
            }
        }
    };
}
primitive!(f32, 0, f32::to_bits, f32::from_bits);
primitive!(u32, 1, |x| x, |x| x);
primitive!(i32, 2, |x| x as u32, |x| x as i32);
primitive!(u16, 3, u32::from, |x| x as u16);
primitive!(u8, 4, u32::from, |x| x as u8);

/// A plan input or requested output. Reads borrow only the active prefix.
///
/// ```compile_fail,E0277
/// let _ = tensil::Device::Scalar.reserve_io::<bool>(8);
/// ```
pub struct IoBuffer<const R: usize = 1, T: Element = f32> {
    pub(super) memory: Memory<T>,
    pub(super) capacity: usize,
    pub(super) input_id: u64,
    pub(super) active: usize,
    pub(super) invalidated: bool,
    pub(super) axes: [usize; R],
    exclusive: PhantomData<Cell<()>>,
}

pub(super) enum Memory<T: Element> {
    Scalar(Box<[T]>),
    #[cfg(tensil_metal)]
    Metal(crate::metal::Buffer<T>),
    #[cfg(tensil_cuda)]
    Cuda {
        allocation: crate::cuda::Allocation,
        staging: Box<[T]>,
        current: Cell<Current>,
    },
}

#[cfg(tensil_cuda)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Current {
    Host,
    Device,
    Both,
}

pub trait BufferShape<const R: usize> {
    fn axes(self) -> [usize; R];
}

impl<const R: usize> BufferShape<R> for [usize; R] {
    fn axes(self) -> [usize; R] {
        self
    }
}

impl BufferShape<1> for usize {
    fn axes(self) -> [usize; 1] {
        [self]
    }
}

impl<T: Element, const R: usize> IoBuffer<R, T> {
    pub fn shape(&self) -> Option<[usize; R]> {
        (self.active != 0).then(|| self.logical_axes().try_into().unwrap())
    }

    /// Discard the active prefix without moving or freeing storage.
    pub fn clear(&mut self) {
        #[cfg(tensil_metal)]
        if let Memory::Metal(b) = &self.memory {
            let _ = b.usage.host(false);
            b.usage.reset();
        }
        self.active = 0;
        self.invalidated = false;
    }

    /// Keep the last `n` rows along axis zero in order without changing capacity.
    /// Reject rank-zero buffers, buffers marked invalid after a failed write,
    /// and requests for more rows than are active. Errors leave the buffer unchanged.
    ///
    /// Zero calls [`Self::clear`]. Keeping all rows does not check for pending
    /// device errors. Keeping fewer but nonzero rows calls [`Self::read`] first
    /// and moves data on the host, which may require a download and a later upload.
    pub fn retain_last_rows(&mut self, n: usize) -> Result<()> {
        if R == 0 {
            return Err(Error::Invalid("rows need an axis"));
        }
        if self.invalidated {
            return Err(Error::Invalid("clear or refill invalidated buffer"));
        }
        let rows = self.shape().map_or(0, |shape| shape[0]);
        if n > rows {
            return Err(Error::Invalid("cannot retain more rows than are active"));
        }
        if n == 0 {
            self.clear();
        } else if n < rows {
            let end = self.read()?.len();
            let keep = end / rows * n;
            self.host_mut().copy_within(end - keep..end, 0);
            self.active = keep;
            self.axes[0] = n;
        }
        Ok(())
    }

    /// Borrow the active prefix in its recorded shape. An empty buffer has no view.
    pub fn view(&mut self) -> Result<TensorView<'_, R, T>> {
        let shape = self.shape().ok_or(Error::Invalid("empty I/O buffer"))?;
        TensorView::from_slice(self.read()?, shape)
    }

    /// Copy rows into axis zero, overwriting existing rows or extending without a gap.
    /// Trailing extents must match while rows are present. Validation leaves the
    /// buffer unchanged; a failed device transfer leaves it empty.
    pub fn write_rows(&mut self, at: usize, rows: &TensorView<'_, R, T>) -> Result<()> {
        let mut shape = rows.shape();
        let (&n, trailing) = shape
            .split_first()
            .ok_or(Error::Invalid("rows need an axis"))?;
        let old = self.logical_axes();
        let old_rows = if self.active != 0 { old[0] } else { 0 };
        if at > old_rows {
            return Err(Error::Invalid("row write leaves a gap"));
        }
        if old_rows != 0 && trailing != &old[1..] {
            return Err(Error::Invalid("row write changes trailing extents"));
        }
        if n == 0 {
            return Ok(());
        }
        let overflow = Error::Invalid("row write range overflow");
        let end_row = at.checked_add(n).ok_or(overflow)?;
        let count = rows.numel();
        let end = end_row.checked_mul(count / n).ok_or(overflow)?;
        if end > self.capacity {
            return Err(Error::Capacity {
                needed: end,
                available: self.capacity,
            });
        }
        let start = end - count;
        let copy = |storage: &mut [T]| -> Result<()> {
            let dst = &mut storage[start..end];
            if let Some(src) = rows.as_slice() {
                dst.copy_from_slice(src);
            } else {
                rows.copy_into(dst)?;
            }
            Ok(())
        };
        match &mut self.memory {
            Memory::Scalar(storage) => copy(storage)?,
            #[cfg(tensil_metal)]
            Memory::Metal(buffer) => {
                buffer.usage.host(self.active != 0)?;
                copy(buffer.as_mut_slice())?;
                buffer.usage.reset();
            }
            #[cfg(tensil_cuda)]
            Memory::Cuda {
                allocation,
                staging,
                current,
            } => {
                copy(staging)?;
                // A host-only fill still needs its full prefix uploaded on first use.
                if current.get() != Current::Host {
                    let dirty = &staging[start..end];
                    let offset = size_of_val(&staging[..start]);
                    // Element is sealed to primitives with initialized bytes.
                    let bytes =
                        unsafe { slice::from_raw_parts(dirty.as_ptr().cast(), size_of_val(dirty)) };
                    if let Err(error) = allocation.upload_at(offset, bytes) {
                        self.active = 0;
                        self.invalidated = true;
                        return Err(error);
                    }
                    if start == 0 && end >= self.active {
                        current.set(Current::Both);
                    }
                }
            }
        }
        shape[0] = end_row.max(old_rows);
        self.axes = shape;
        self.active = end.max(self.active);
        self.invalidated = false;
        Ok(())
    }

    pub(super) fn logical_axes(&self) -> &[usize] {
        if R == 1 {
            std::slice::from_ref(&self.active)
        } else {
            &self.axes
        }
    }

    /// Replace the active prefix without reading its previous values. A panicking
    /// producer leaves the buffer empty; a capacity error leaves it unchanged.
    pub fn fill(
        &mut self,
        shape: impl BufferShape<R>,
        mut value: impl FnMut(usize) -> T,
    ) -> Result<()> {
        self.replace(shape.axes(), |dst| {
            for (i, x) in dst.iter_mut().enumerate() {
                *x = value(i);
            }
            Ok(())
        })
    }

    /// Write a new prefix with a host operation. The slice starts at zero without
    /// fetching device data. An error or panic from the writer leaves the buffer empty.
    pub fn fill_with(
        &mut self,
        shape: impl BufferShape<R>,
        write: impl FnOnce(&mut [T]) -> Result<()>,
    ) -> Result<()> {
        self.replace(shape.axes(), |dst| {
            dst.fill(T::default());
            write(dst)
        })
    }

    // A parity test fills an output's whole capacity with one byte per arm on the host and the device, so a write a
    // kernel skips keeps its arm's pattern and differs from the other arm.
    #[cfg(all(test, any(tensil_metal, tensil_cuda)))]
    pub(crate) fn poison(&mut self, byte: u8) -> Result<()> {
        #[cfg(tensil_metal)]
        if let Memory::Metal(b) = &self.memory {
            b.usage.host(false)?;
            b.usage.reset();
        }
        let capacity = self.capacity;
        let all = &mut self.host_mut()[..capacity];
        // Element is sealed to primitives for which all bit patterns are valid.
        unsafe { slice::from_raw_parts_mut(all.as_mut_ptr().cast::<u8>(), size_of_val(all)) }
            .fill(byte);
        self.active = 0;
        #[cfg(tensil_cuda)]
        if matches!(self.memory, Memory::Cuda { .. }) {
            self.cuda_input(self.capacity)?;
        }
        Ok(())
    }

    // A run writes only the rows it was given. `read` stages only the active prefix on CUDA, so a check that the
    // rows past a run kept their poison reads the whole capacity from the device.
    #[cfg(all(test, any(tensil_metal, tensil_cuda)))]
    pub(crate) fn read_capacity(&mut self) -> Result<&[T]> {
        #[cfg(tensil_metal)]
        if let Memory::Metal(b) = &self.memory {
            b.usage.host(true)?;
        }
        #[cfg(tensil_cuda)]
        if let Memory::Cuda {
            allocation,
            staging,
            current,
        } = &mut self.memory
        {
            let dst = &mut staging[..self.capacity];
            // Element is sealed to primitives for which all bit patterns are valid.
            let bytes =
                unsafe { slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), size_of_val(dst)) };
            allocation.download(bytes)?;
            current.set(Current::Both);
        }
        Ok(&self.host()[..self.capacity])
    }

    fn replace(
        &mut self,
        axes: [usize; R],
        write: impl FnOnce(&mut [T]) -> Result<()>,
    ) -> Result<()> {
        let len = axes
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .ok_or(Error::Invalid("buffer shape overflow"))?;
        if len > self.capacity {
            return Err(Error::Capacity {
                needed: len,
                available: self.capacity,
            });
        }
        self.active = 0;
        self.invalidated = true;
        #[cfg(tensil_metal)]
        if let Memory::Metal(b) = &self.memory {
            b.usage.host(false)?;
            b.usage.reset();
        }
        write(&mut self.host_mut()[..len])?;
        self.axes = axes;
        self.active = len;
        self.invalidated = false;
        Ok(())
    }

    // The caller has fenced all device users before taking this host slice.
    pub(super) fn host_mut(&mut self) -> &mut [T] {
        match &mut self.memory {
            Memory::Scalar(s) => s,
            #[cfg(tensil_metal)]
            Memory::Metal(b) => b.as_mut_slice(),
            #[cfg(tensil_cuda)]
            Memory::Cuda {
                staging, current, ..
            } => {
                current.set(Current::Host);
                staging
            }
        }
    }

    // The caller has checked completion before borrowing a synchronous result.
    pub(super) fn host(&self) -> &[T] {
        match &self.memory {
            Memory::Scalar(s) => s,
            #[cfg(tensil_metal)]
            Memory::Metal(b) => b.as_slice(),
            #[cfg(tensil_cuda)]
            Memory::Cuda { staging, .. } => staging,
        }
    }

    /// Borrow completed values. Shared storage is borrowed in place; a discrete
    /// backend stages the active prefix only on its first read after a run.
    pub fn read(&mut self) -> Result<&[T]> {
        #[cfg(tensil_metal)]
        if let Memory::Metal(b) = &self.memory {
            b.usage.host(true)?;
        }
        #[cfg(tensil_cuda)]
        if let Memory::Cuda {
            allocation,
            staging,
            current,
        } = &mut self.memory
        {
            if current.get() == Current::Device {
                let dst = &mut staging[..self.active];
                // Element is sealed to primitives for which all bit patterns are valid.
                let bytes =
                    unsafe { slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), size_of_val(dst)) };
                allocation.download(bytes)?;
                current.set(Current::Both);
            }
        }
        Ok(&self.host()[..self.active])
    }

    #[cfg(tensil_cuda)]
    pub(super) fn cuda_input(&self, needed: usize) -> Result<&crate::cuda::Allocation> {
        let Memory::Cuda {
            allocation,
            staging,
            current,
        } = &self.memory
        else {
            return Err(Error::Invalid("device mismatch"));
        };
        // Only legacy Rows can bind past the active prefix. Their host tail is authoritative.
        if current.get() == Current::Host || needed > self.active {
            let src = &staging[..self.active.max(needed)];
            let bytes = unsafe { slice::from_raw_parts(src.as_ptr().cast(), size_of_val(src)) };
            allocation.upload(bytes)?;
            current.set(Current::Both);
        }
        Ok(allocation)
    }
}

/// Reusable execution resources. Plans run serially through an exclusive borrow.
pub struct Workspace(
    pub(super) Queue,
    pub(super) Scratch,
    pub(super) Vec<crate::rows::StageRun>,
    PhantomData<Cell<()>>,
    pub(super) WorkingPrecision,
);

pub(super) enum Scratch {
    Empty,
    Scalar(Vec<Vec<f32>>),
    #[cfg(tensil_metal)]
    Metal(crate::metal::Scratch),
    #[cfg(tensil_cuda)]
    Cuda(Vec<crate::cuda::Allocation>),
}

impl Scratch {
    pub(super) fn reserve_scalar(&mut self, sizes: &[usize]) -> Result<()> {
        if sizes.is_empty() {
            return Ok(());
        }
        if !matches!(self, Self::Scalar(_)) {
            *self = Self::Scalar(Vec::new());
        }
        let Self::Scalar(buffers) = self else {
            unreachable!()
        };
        for (i, &words) in sizes.iter().enumerate() {
            if words > isize::MAX as usize / size_of::<f32>() {
                return Err(Error::Invalid("Scalar scratch too large"));
            }
            match buffers.get_mut(i) {
                Some(buf) if buf.len() < words => buf.resize(words, 0.),
                None => buffers.push(vec![0.; words]),
                _ => (),
            }
        }
        Ok(())
    }

    pub(super) fn scalar_slots(&mut self, sizes: &[usize]) -> Result<&mut [Vec<f32>]> {
        if sizes.is_empty() {
            return Ok(&mut []);
        }
        if let Self::Scalar(buffers) = self {
            if buffers.len() >= sizes.len() && buffers.iter().zip(sizes).all(|(b, &n)| b.len() >= n)
            {
                return Ok(&mut buffers[..sizes.len()]);
            }
        }
        Err(Error::Invalid("Scalar scratch not reserved for this plan"))
    }
}

#[cfg(tensil_cuda)]
impl Scratch {
    pub(super) fn reserve_cuda(&mut self, sizes: &[usize]) -> Result<()> {
        for (i, &words) in sizes.iter().enumerate() {
            let bytes = words
                .checked_mul(size_of::<f32>())
                .ok_or(Error::Invalid("CUDA scratch size overflow"))?;
            if !matches!(self, Self::Cuda(_)) {
                *self = Self::Cuda(Vec::new());
            }
            let Self::Cuda(buffers) = self else {
                unreachable!()
            };
            match buffers.get_mut(i) {
                Some(buf) if buf.bytes < bytes => *buf = crate::cuda::Allocation::new(bytes)?,
                None => buffers.push(crate::cuda::Allocation::new(bytes)?),
                _ => (),
            }
        }
        Ok(())
    }

    pub(super) fn cuda_scratch(
        &mut self,
        sizes: &[usize],
    ) -> Result<&mut [crate::cuda::Allocation]> {
        let n = sizes.len();
        if n == 0 {
            return Ok(&mut []);
        }
        if let Self::Cuda(buffers) = self {
            if buffers.len() >= n
                && buffers
                    .iter()
                    .zip(sizes)
                    .all(|(b, &words)| b.bytes / size_of::<f32>() >= words)
            {
                return Ok(&mut buffers[..n]);
            }
        }
        Err(Error::Invalid("CUDA scratch not reserved for this plan"))
    }
}

#[cfg(tensil_metal)]
impl Scratch {
    pub(super) fn reserve_metal(&mut self, elements: &[usize]) -> Result<()> {
        if elements.is_empty() {
            return Ok(());
        }
        if let Self::Metal(s) = self {
            return s.reserve(elements);
        }
        let mut scratch = crate::metal::Scratch::new();
        scratch.reserve(elements)?;
        *self = Self::Metal(scratch);
        Ok(())
    }

    pub(super) fn metal_handles(
        &mut self,
        elements: &[usize],
    ) -> Result<&[std::ptr::NonNull<std::ffi::c_void>]> {
        if elements.is_empty() {
            return Ok(&[]);
        }
        match self {
            Self::Metal(s) => s
                .handles(elements)
                .ok_or(Error::Invalid("Metal scratch not reserved for this plan")),
            _ => Err(Error::Invalid("Metal scratch not reserved for this plan")),
        }
    }
}

#[cfg(test)]
#[test]
fn scalar_scratch_reserves_both_slots_independently() -> Result<()> {
    let mut scratch = Scratch::Empty;
    assert!(scratch.scalar_slots(&[])?.is_empty());
    scratch.reserve_scalar(&[2, 5])?;
    scratch.reserve_scalar(&[7, 1])?;
    assert!(scratch.scalar_slots(&[6, 6]).is_err());
    let [a, b] = scratch.scalar_slots(&[7, 5])? else {
        unreachable!()
    };
    a.fill(1.);
    b.fill(2.);
    assert_eq!(a, &[1.; 7]);
    assert_eq!(b, &[2.; 5]);
    Ok(())
}

// A projection prepared on the graph path for up to `cap` rows of width `k`, for the kernel tests.
#[cfg(all(test, any(tensil_metal, tensil_cuda)))]
pub(crate) struct Projection {
    k: usize,
    y: crate::RowOutput<2>,
    exec: crate::RowExecution,
    input: IoBuffer<2>,
    pub(crate) out: IoBuffer<2>,
}

#[cfg(all(test, any(tensil_metal, tensil_cuda)))]
impl Projection {
    pub(crate) fn new(device: Device, layer: &crate::Linear, cap: usize, k: usize) -> Result<Self> {
        use crate::{Dim, Input, Outputs, Tensor};
        let x = Input::new((Dim::dynamic(1..=cap)?, k))?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&x).project(layer)?);
        let exec = outputs.prepare_in(device.workspace()?)?;
        let (input, out) = (x.reserve(device)?, y.reserve(device)?);
        Ok(Self {
            k,
            y,
            exec,
            input,
            out,
        })
    }

    // Runs `n` rows with x[i][j] = x(i, j) into an output poisoned with `poison`, and returns the live rows.
    pub(crate) fn run(
        &mut self,
        n: usize,
        poison: u8,
        x: impl Fn(usize, usize) -> f32,
    ) -> Result<&[f32]> {
        let k = self.k;
        self.input.fill_with([n, k], |dst| {
            dst.iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = x(i / k, i % k));
            Ok(())
        })?;
        self.out.poison(poison)?;
        self.exec.run(&self.input, [self.y.bind(&mut self.out)])?;
        self.out.read()
    }
}

// The shapes and live row counts the projection tests run, at the Metal partial tiles, short MX batches, CUDA's MX
// rows and the rectangular dense case: every element past the rows a run was given keeps its poison.
#[cfg(all(test, any(tensil_metal, tensil_cuda)))]
#[test]
#[cfg_attr(tensil_cuda, ignore = "requires a physical CUDA device")]
fn projections_write_only_their_rows() -> Result<()> {
    #[cfg(tensil_metal)]
    let _counters = crate::metal::COUNTERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    use crate::{Linear, MxFp4, NvFp4, PackedInt};
    #[cfg(tensil_cuda)]
    let device = crate::Device::Cuda;
    #[cfg(tensil_metal)]
    let device = crate::Device::Metal;
    let mx = |[width, inputs]: [usize; 2]| {
        MxFp4::from_parts(
            [width, inputs],
            vec![0x31; width * inputs / 2],
            vec![127; width * inputs / 32],
        )
    };
    let mut cases: Vec<(Linear, [usize; 2], usize, &[usize])> = vec![
        (
            Linear::dense([128, 96], vec![0.5; 128 * 96])?,
            [128, 96],
            66,
            &[1, 4, 31, 32, 39, 65, 33],
        ),
        (
            Linear::dense_bf16([8960, 1536], vec![0x3f80; 8960 * 1536])?,
            [8960, 1536],
            512,
            &[32, 31, 33, 1],
        ),
        (
            Linear::dense_bf16([1536, 8960], vec![0x3f80; 1536 * 8960])?,
            [1536, 8960],
            512,
            &[32, 33, 1],
        ),
        (
            Linear::dense_bf16([256, 1536], vec![0x3f80; 256 * 1536])?,
            [256, 1536],
            512,
            &[32, 160, 192, 416, 448, 33, 1],
        ),
        (
            Linear::dense_bf16([1536, 1536], vec![0x3f80; 1536 * 1536])?,
            [1536, 1536],
            512,
            &[32, 192, 224, 33, 1],
        ),
        (
            Linear::from(PackedInt::from_parts(
                [2, 9],
                8,
                vec![1; 18],
                vec![0.25, 0.1],
            )?),
            [2, 9],
            10,
            &[8],
        ),
        (
            Linear::from(NvFp4::from_parts(
                [2, 32],
                vec![0x95; 32],
                vec![1, 0x3b, 0, 0x7e],
                0.1,
            )?),
            [2, 32],
            4,
            &[3],
        ),
        (Linear::from(mx([64, 64])?), [64, 64], 34, &[3, 4, 33]),
        (Linear::from(mx([3, 64])?), [3, 64], 34, &[33]),
        (Linear::from(mx([896, 832])?), [896, 832], 18, &[17]),
        (Linear::from(mx([128, 832])?), [128, 832], 34, &[33]),
        (Linear::from(mx([67, 96])?), [67, 96], 5, &[1, 3, 4]),
        (Linear::from(mx([67, 128])?), [67, 128], 5, &[1, 3, 4]),
        (Linear::from(mx([67, 160])?), [67, 160], 5, &[1, 3, 4]),
        (Linear::from(mx([2052, 2080])?), [2052, 2080], 5, &[1, 3, 4]),
        (Linear::from(mx([251, 32])?), [251, 32], 17, &[16]),
        (Linear::from(mx([2880, 2880])?), [2880, 2880], 2, &[1]),
        (Linear::from(mx([5760, 2880])?), [5760, 2880], 2, &[1]),
        (
            Linear::from(NvFp4::from_parts(
                [127, 48],
                vec![0x31; 127 * 24],
                vec![0x3b; 127 * 3],
                0.0137,
            )?),
            [127, 48],
            3,
            &[2],
        ),
    ];
    for [width, k] in [[67, 33], [64, 32]] {
        let layer = Linear::dense_bf16([width, k], vec![0x3f80; width * k])?;
        cases.push((layer, [width, k], 34, &[33]));
    }
    for bits in 2..=7u8 {
        let codes = vec![1; 2 * (9 * usize::from(bits)).div_ceil(8)];
        let layer = PackedInt::from_parts([2, 9], bits, codes, vec![0.25, 0.1])?;
        cases.push((Linear::from(layer), [2, 9], 10, &[9]));
    }
    for (layer, [width, k], cap, counts) in cases {
        let mut p = Projection::new(device, &layer, cap, k)?;
        for &n in counts {
            p.run(n, 0xc3, |_, _| 0.5)?;
            let (live, tail) = p.out.read_capacity()?.split_at(n * width);
            assert!(
                live.iter().all(|v| v.to_bits() != 0xc3c3_c3c3)
                    && tail.iter().all(|v| v.to_bits() == 0xc3c3_c3c3),
                "{width} x {k} at {n} of {cap} rows"
            );
        }
    }
    Ok(())
}

pub(super) enum Queue {
    Scalar,
    #[cfg(tensil_metal)]
    Metal(crate::metal::Workspace),
    #[cfg(tensil_cuda)]
    Cuda(Box<crate::cuda::Workspace>),
}

/// A checked input layout and a kernel that writes a dense row-major prefix.
pub struct Materialize<const R: usize, T: Element, U: Element = T> {
    layout: Layout<R>,
    kernel: Kernel,
    convert: fn(T) -> U,
}

enum Kernel {
    Scalar,
    #[cfg(tensil_metal)]
    Metal(Option<crate::metal::CopyPlan>),
    #[cfg(tensil_cuda)]
    Cuda(Option<crate::cuda::CopyPlan>),
}

impl Device {
    pub fn reserve_io<T: Element>(self, capacity: usize) -> Result<IoBuffer<1, T>> {
        self.reserve_ranked(capacity)
    }

    pub(crate) fn reserve_ranked<T: Element, const R: usize>(
        self,
        capacity: usize,
    ) -> Result<IoBuffer<R, T>> {
        if capacity > isize::MAX as usize / size_of::<T>() {
            return Err(Error::Invalid("I/O buffer too large"));
        }
        let memory = match self {
            Device::Scalar => Memory::Scalar(vec![T::default(); capacity].into()),
            #[cfg(tensil_metal)]
            Device::Metal => Memory::Metal(crate::metal::Buffer::new(capacity)?),
            #[cfg(tensil_cuda)]
            Device::Cuda => Memory::Cuda {
                allocation: crate::cuda::Allocation::new(capacity * size_of::<T>())?,
                staging: vec![T::default(); capacity].into(),
                current: Cell::new(Current::Host),
            },
        };
        Ok(IoBuffer {
            memory,
            capacity,
            input_id: 0,
            active: 0,
            invalidated: false,
            axes: [0; R],
            exclusive: PhantomData,
        })
    }

    pub fn workspace(self) -> Result<Workspace> {
        self.workspace_with(WorkingPrecision::F32)
    }

    /// A workspace whose graph plans use `precision`. Only Metal supports
    /// `WorkingPrecision::Bf16Inputs`. gpt-oss expert plans ignore it and stay FP32.
    pub fn workspace_with(self, precision: WorkingPrecision) -> Result<Workspace> {
        #[cfg(tensil_metal)]
        let metal = matches!(self, Device::Metal);
        #[cfg(not(tensil_metal))]
        let metal = false;
        if precision == WorkingPrecision::Bf16Inputs && !metal {
            return Err(Error::Unsupported(
                "BF16-input working precision requires Metal",
            ));
        }
        Ok(Workspace(
            match self {
                Device::Scalar => Queue::Scalar,
                #[cfg(tensil_metal)]
                Device::Metal => Queue::Metal(crate::metal::Workspace::new()?),
                #[cfg(tensil_cuda)]
                Device::Cuda => Queue::Cuda(Box::new(crate::cuda::Workspace::new()?)),
            },
            Scratch::Empty,
            Vec::new(),
            PhantomData,
            precision,
        ))
    }

    /// JSON describing the Metal device and the BF16 kernels encoded since the last
    /// reset: GEMM path, shapes and split-K, flash attention, and self-check results.
    /// `implementations` counts dispatches by bound kernel as `[stock, generated]`,
    /// including self-checks. Reset after prepare to measure only runs.
    /// `implementation_fallbacks` counts prepare-time substitutions by requested kernel.
    /// A nonzero `missing_implementation` means attribution is incomplete. Both error
    /// counts persist across resets because prepared pipelines can be reused.
    /// Under `TENSIL_M5_PREFILL_GEMM=fp16x2`, `prefill_mlp_dispatches` counts `fp16x2_swiglu`
    /// and `fp16x2_down` in stage runs only, gate/up only in plans whose rows include 512;
    /// `fp16x2_fallbacks` counts calls that kept default bits for a non-finite or near-overflow
    /// row, complete once the run's results are read; and `self_checks` reports `fp16x2` and
    /// whether its matrix unit kept or flushed a subnormal half, `fp16x2_subnormal_half`.
    #[doc(hidden)]
    pub fn bf16_route(self, reset: bool) -> Option<String> {
        match self {
            #[cfg(tensil_metal)]
            Device::Metal => Some(crate::metal::bf16_route(reset)),
            _ => {
                let _ = reset;
                None
            }
        }
    }

    pub fn prepare_copy<const R: usize, T: Element>(
        self,
        layout: Layout<R>,
    ) -> Result<Materialize<R, T>> {
        self.prepare_bitcopy(layout)
    }

    /// Reinterpret equal-width elements while materializing, preserving all bits.
    pub fn prepare_bitcopy<const R: usize, T: Element, U: Element>(
        self,
        layout: Layout<R>,
    ) -> Result<Materialize<R, T, U>> {
        if size_of::<T>() != size_of::<U>() {
            return Err(Error::Invalid("bit copy changes element width"));
        }
        Materialize::new(self, layout, false)
    }

    /// Materialize with Rust's numeric `as` conversion, including float-to-integer saturation.
    pub fn prepare_cast<const R: usize, T: Element, U: Element>(
        self,
        layout: Layout<R>,
    ) -> Result<Materialize<R, T, U>> {
        Materialize::new(self, layout, true)
    }
}

impl<const R: usize, T: Element, U: Element> Materialize<R, T, U> {
    fn new(device: Device, layout: Layout<R>, numeric: bool) -> Result<Self> {
        #[cfg(any(tensil_cuda, tensil_metal))]
        let native = || {
            #[cfg(tensil_cuda)]
            use crate::cuda::CopyPlan;
            #[cfg(tensil_metal)]
            use crate::metal::CopyPlan;
            if layout.numel() == 0 {
                return Ok(None);
            }
            if layout.numel() > u32::MAX as usize || R > u32::MAX as usize {
                return Err(Error::Unsupported("copy exceeds device index range"));
            }
            CopyPlan::new(
                &layout.shape().map(|x| x as u32),
                &layout.strides.map(|x| x as i64),
                layout.offset as u64,
                T::CODE,
                U::CODE,
                numeric.into(),
            )
            .map(Some)
        };
        let kernel = match device {
            Device::Scalar => Kernel::Scalar,
            #[cfg(tensil_metal)]
            Device::Metal => Kernel::Metal(native()?),
            #[cfg(tensil_cuda)]
            Device::Cuda => Kernel::Cuda(native()?),
        };
        Ok(Self {
            layout,
            kernel,
            convert: if numeric {
                U::cast
            } else {
                |x| U::raw(x.bits())
            },
        })
    }

    /// Finish the device work before releasing either borrow. No host read is implied.
    /// Validation errors and errors from earlier submissions leave the destination unchanged.
    /// If the copy dispatch itself fails, the destination has no active elements. On Metal,
    /// a successful copy replaces even an invalidated destination, including with an empty prefix.
    ///
    /// ```compile_fail,E0499
    /// # use tensil::{IoBuffer, Materialize, Workspace};
    /// # fn copy(plan: &Materialize<1, u8>, ws: &mut Workspace, src: &IoBuffer<1, u8>, out: &mut IoBuffer<1, u8>) {
    /// let previous = out.read().unwrap();
    /// plan.run_into(ws, src, out).unwrap();
    /// println!("{previous:?}");
    /// # }
    /// ```
    pub fn run_into(
        &self,
        ws: &mut Workspace,
        src: &IoBuffer<1, T>,
        dst: &mut IoBuffer<1, U>,
    ) -> Result<()> {
        if src.active < self.layout.data {
            return Err(Error::Capacity {
                needed: self.layout.data,
                available: src.active,
            });
        }
        self.run(ws, src, dst, self.layout)
    }

    /// Materialize only the filled leading rows. Reserve the input at the layout's
    /// maximum size. Axis zero must step by one whole storage row; inner axes may be strided.
    pub fn run_active_rows_into(
        &self,
        ws: &mut Workspace,
        src: &IoBuffer<1, T>,
        dst: &mut IoBuffer<1, U>,
    ) -> Result<()> {
        let mut shape = self.layout.shape();
        let width = self.layout.strides.first().copied().unwrap_or(0);
        if width <= 0 || (width as usize).checked_mul(shape[0]) != Some(self.layout.data) {
            return Err(Error::Invalid("layout has no leading storage row"));
        }
        if src.capacity < self.layout.data {
            return Err(Error::Capacity {
                needed: self.layout.data,
                available: src.capacity,
            });
        }
        if !src.active.is_multiple_of(width as usize) || src.active > self.layout.data {
            return Err(Error::Invalid(
                "active input does not fit whole prepared rows",
            ));
        }
        shape[0] = src.active / width as usize;
        let offset = if shape.contains(&0) {
            0
        } else {
            self.layout.offset
        };
        let layout = Layout::strided(src.active, shape, self.layout.strides, offset)?;
        self.run(ws, src, dst, layout)
    }

    fn run(
        &self,
        ws: &mut Workspace,
        src: &IoBuffer<1, T>,
        dst: &mut IoBuffer<1, U>,
        layout: Layout<R>,
    ) -> Result<()> {
        let n = layout.numel();
        if n > dst.capacity {
            return Err(Error::Capacity {
                needed: n,
                available: dst.capacity,
            });
        }
        match (&self.kernel, &mut ws.0, &src.memory, &mut dst.memory) {
            (Kernel::Scalar, Queue::Scalar, Memory::Scalar(x), Memory::Scalar(out)) => {
                layout
                    .bind(&x[..layout.data])?
                    .map_into(out, self.convert)?;
            }
            #[cfg(tensil_metal)]
            (Kernel::Metal(plan), Queue::Metal(ws), Memory::Metal(x), Memory::Metal(out)) => {
                ws.drain()?;
                x.usage.host(true)?;
                out.usage.host(false)?;
                if let Some(plan) = plan.as_ref().filter(|_| n != 0) {
                    dst.active = 0;
                    plan.run(ws, x, out, n as u32)?;
                }
                out.usage.reset();
                dst.invalidated = false;
            }
            #[cfg(tensil_cuda)]
            (
                Kernel::Cuda(plan),
                Queue::Cuda(ws),
                Memory::Cuda { .. },
                Memory::Cuda {
                    allocation: out,
                    current: written,
                    ..
                },
            ) => {
                if let Some(plan) = plan.as_ref().filter(|_| n != 0) {
                    let x = src.cuda_input(layout.data)?;
                    dst.active = 0;
                    plan.run(ws, x, out, n as u32)?;
                    written.set(Current::Device);
                }
            }
            #[cfg(any(tensil_cuda, tensil_metal))]
            _ => return Err(Error::Invalid("plan, workspace and I/O backends differ")),
        }
        dst.active = n;
        Ok(())
    }
}
