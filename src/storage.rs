use crate::{Device, Error, Layout, Result};
#[cfg(tensil_cuda)]
use std::{cell::Cell, slice};

mod sealed {
    pub trait Primitive: Copy + Default + Send {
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

/// A plan input or requested output. Only the last completed fill or run is readable.
pub struct IoBuffer<T: Element> {
    memory: Memory<T>,
    capacity: usize,
    active: usize,
}

enum Memory<T: Element> {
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
enum Current {
    Host,
    Device,
    Both,
}

impl<T: Element> IoBuffer<T> {
    /// Replace the active prefix without reading its previous values. A panicking
    /// producer leaves the buffer empty; a capacity error leaves it unchanged.
    pub fn fill(&mut self, len: usize, mut value: impl FnMut(usize) -> T) -> Result<()> {
        if len > self.capacity {
            return Err(Error::Capacity {
                needed: len,
                available: self.capacity,
            });
        }
        self.active = 0;
        let dst: &mut [T] = match &mut self.memory {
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
        };
        for (i, x) in dst[..len].iter_mut().enumerate() {
            *x = value(i);
        }
        self.active = len;
        Ok(())
    }

    /// Borrow completed values. Shared storage is borrowed in place; a discrete
    /// backend stages the active prefix only on its first read after a run.
    pub fn read(&mut self) -> Result<&[T]> {
        let src: &[T] = match &mut self.memory {
            Memory::Scalar(s) => s,
            #[cfg(tensil_metal)]
            Memory::Metal(b) => b.as_slice(),
            #[cfg(tensil_cuda)]
            Memory::Cuda {
                allocation,
                staging,
                current,
            } => {
                if current.get() == Current::Device {
                    let dst = &mut staging[..self.active];
                    // Element is sealed to primitives for which all bit patterns are valid.
                    let bytes = unsafe {
                        slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), size_of_val(dst))
                    };
                    allocation.download(bytes)?;
                    current.set(Current::Both);
                }
                staging
            }
        };
        Ok(&src[..self.active])
    }
}

/// Reusable execution resources. Plans run serially through an exclusive borrow.
pub struct Workspace(Queue);
enum Queue {
    Scalar,
    #[cfg(tensil_metal)]
    Metal(crate::metal::Workspace),
    #[cfg(tensil_cuda)]
    Cuda(crate::cuda::Workspace),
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
    pub fn reserve_io<T: Element>(self, capacity: usize) -> Result<IoBuffer<T>> {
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
            active: 0,
        })
    }

    pub fn workspace(self) -> Result<Workspace> {
        Ok(Workspace(match self {
            Device::Scalar => Queue::Scalar,
            #[cfg(tensil_metal)]
            Device::Metal => Queue::Metal(crate::metal::Workspace::new()?),
            #[cfg(tensil_cuda)]
            Device::Cuda => Queue::Cuda(crate::cuda::Workspace::new()?),
        }))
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
    /// Validation errors preserve the destination; a failed dispatch leaves it empty.
    pub fn run_into(
        &self,
        ws: &mut Workspace,
        src: &IoBuffer<T>,
        dst: &mut IoBuffer<U>,
    ) -> Result<()> {
        let n = self.layout.numel();
        if src.active < self.layout.data {
            return Err(Error::Capacity {
                needed: self.layout.data,
                available: src.active,
            });
        }
        if n > dst.capacity {
            return Err(Error::Capacity {
                needed: n,
                available: dst.capacity,
            });
        }
        match (&self.kernel, &mut ws.0, &src.memory, &mut dst.memory) {
            (Kernel::Scalar, Queue::Scalar, Memory::Scalar(x), Memory::Scalar(out)) => {
                self.layout
                    .bind(&x[..self.layout.data])?
                    .map_into(out, self.convert)?;
            }
            #[cfg(tensil_metal)]
            (Kernel::Metal(plan), Queue::Metal(ws), Memory::Metal(x), Memory::Metal(out)) => {
                if let Some(plan) = plan {
                    dst.active = 0;
                    plan.run(ws, x, out, n as u32)?;
                }
            }
            #[cfg(tensil_cuda)]
            (
                Kernel::Cuda(plan),
                Queue::Cuda(ws),
                Memory::Cuda {
                    allocation: x,
                    staging,
                    current,
                },
                Memory::Cuda {
                    allocation: out,
                    current: written,
                    ..
                },
            ) => {
                if let Some(plan) = plan {
                    if current.get() == Current::Host {
                        let active = &staging[..src.active];
                        let bytes = unsafe {
                            slice::from_raw_parts(active.as_ptr().cast(), size_of_val(active))
                        };
                        x.upload(bytes)?;
                        current.set(Current::Both);
                    }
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
