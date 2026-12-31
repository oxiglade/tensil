use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;
use tensil::{Error, TensorView};

struct Count;
thread_local! { static ALLOCS: Cell<usize> = const { Cell::new(0) }; }
#[global_allocator]
static ALLOCATOR: Count = Count;
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.set(ALLOCS.get() + 1);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn reshapes_follow_stride_breaks_without_copying() -> Result<(), Error> {
    let data: [f32; 24] = std::array::from_fn(|i| i as f32);
    let before = ALLOCS.get();
    let matrix = TensorView::view(&data, [6, 4])?;
    let rows = matrix.narrow(0, 1, 4)?.reshape([2, 2, 2, 2])?;
    assert!(ptr::eq(&rows[[1, 0, 1, 1]], &data[15]));
    let column = matrix.transpose().narrow(0, 1, 1)?.reshape([2, 3])?;
    for i in 0..6 {
        assert!(ptr::eq(&column[[i / 3, i % 3]], &data[1 + 4 * i]));
    }
    let gaps = matrix.narrow(1, 1, 2)?;
    assert!(gaps.reshape([12]).is_err());
    let pairs = gaps.reshape([3, 2, 1, 2])?;
    assert!(ptr::eq(&pairs[[2, 1, 0, 1]], &data[22]));
    assert!(matrix.transpose().reshape([24]).is_err());
    let repeats = TensorView::view(&data[..2], [2])?.broadcast_to([3, 4, 2])?;
    assert!(repeats.reshape([2, 12]).is_err());
    assert!(ptr::eq(&repeats.reshape([12, 2])?[[10, 1]], &data[1]));
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn signed_views_keep_their_origin_through_layout_changes() -> Result<(), Error> {
    let data: [u32; 12] = std::array::from_fn(|i| i as u32);
    let before = ALLOCS.get();
    let reversed = TensorView::from_strides(&data, [2, 3], [-3, -1], 8)?;
    assert!(reversed.as_slice().is_none());
    let mut out = [99; 7];
    reversed.reshape([6])?.copy_into(&mut out)?;
    assert_eq!(out, [8, 7, 6, 5, 4, 3, 99]);
    let column = reversed.transpose().narrow(0, 1, 1)?;
    column.broadcast_to([3, 2])?.copy_into(&mut out)?;
    assert_eq!(out, [7, 4, 7, 4, 7, 4, 99]);
    let overlapping = TensorView::from_strides(&data, [2, 3], [1, -1], 4)?;
    overlapping.copy_into(&mut out)?;
    assert_eq!(out, [4, 3, 2, 5, 4, 3, 99]);
    assert!(TensorView::from_strides(&data, [2, 3], [1, -1], 1).is_err());
    assert!(TensorView::from_strides(&data, [2, 3], [1, -1], 11).is_err());
    assert!(TensorView::from_strides(&data, [3], [isize::MIN], 0).is_err());
    assert!(reversed.slice(1, 1, 3, -1).is_err());
    assert!(reversed.slice(1, 0, 3, isize::MIN).is_err());
    let empty = TensorView::from_strides(&data, [0, usize::MAX], [isize::MIN, -1], 12)?;
    assert!(empty.as_slice().unwrap().is_empty());
    assert!(TensorView::from_strides(&data, [0], [0], 13).is_err());
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn elementwise_permuted_and_broadcast_views() -> Result<(), Error> {
    let data: [f32; 24] = std::array::from_fn(|i| i as f32);
    let factors = [10., -2.];
    let mut sums = [-99.; 13];
    let mut products = [-99.; 13];
    let before = ALLOCS.get();
    let x = TensorView::view(&data, [2, 3, 4])?
        .narrow(2, 1, 2)?
        .permute([2, 0, 1])?;
    let y = TensorView::view(&factors, [2, 1])?.broadcast_to([2, 2, 3])?;
    let s = x.add_into(&y, &mut sums)?;
    let p = y.mul_into(&x, &mut products)?;
    assert_eq!(s.shape(), [2, 2, 3]);
    for a in 0..2 {
        for b in 0..2 {
            for c in 0..3 {
                let v = data[b * 12 + c * 4 + 1 + a];
                assert_eq!(s[[a, b, c]], v + factors[b]);
                assert_eq!(p[[a, b, c]], v * factors[b]);
            }
        }
    }
    assert_eq!([sums[12], products[12]], [-99.; 2]);
    let mut reduced = [-99.; 7];
    let r = x.sum_axis_into(1, &mut reduced)?;
    assert_eq!(r.shape(), [2, 1, 3]);
    assert_eq!(reduced, [14., 22., 30., 16., 24., 32., -99.]);
    y.sum_axis_into(2, &mut reduced)?;
    assert_eq!(reduced, [30., -6., 30., -6., 24., 32., -99.]);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn materializations(device: tensil::Device) -> Result<(), Error> {
    use tensil::Layout;
    let view = Layout::contiguous([3, 4])?
        .slice(1, 3, 4, -1)?
        .diagonal::<1>(0, 1, 1)?
        .broadcast_to([2, 3])?;
    let mut ws = device.workspace()?;
    let first = device.prepare_bitcopy(view)?;
    let transpose = device.prepare_copy(Layout::contiguous([2, 3])?.transpose())?;
    let empty = device.prepare_copy(Layout::contiguous([0, usize::MAX])?)?;
    let vacant = device.reserve_io(0)?;
    let cast = device.prepare_cast(Layout::contiguous([3, 4])?)?;
    let mut input = device.reserve_io::<f32>(16)?;
    let mut mid = device.reserve_io::<u32>(10)?;
    let mut out = device.reserve_io::<u32>(8)?;
    let mut integers = device.reserve_io::<u16>(12)?;
    let values = [
        0.,
        1.5,
        -0.,
        -1.,
        65536.,
        f32::from_bits(0x7fa1_4567),
        -0.5,
        f32::INFINITY,
        2.75,
        65535.,
        f32::NEG_INFINITY,
        32768.,
    ];
    let before = ALLOCS.get();
    input.fill(12, |i| values[i])?;
    first.run_into(&mut ws, &input, &mut mid)?;
    transpose.run_into(&mut ws, &mid, &mut out)?;
    let expected = [
        0x8000_0000,
        0x8000_0000,
        0x7fa1_4567,
        0x7fa1_4567,
        2.75f32.to_bits(),
        2.75f32.to_bits(),
    ];
    let ptr = out.read()?.as_ptr();
    assert_eq!(out.read()?, expected);
    cast.run_into(&mut ws, &input, &mut integers)?;
    assert_eq!(
        integers.read()?,
        [0, 1, 0, 0, 65535, 0, 0, 65535, 2, 65535, 0, 32768]
    );
    mid.fill(6, |i| 31 - i as u32)?;
    transpose.run_into(&mut ws, &mid, &mut out)?;
    assert_eq!(out.read()?, [31, 28, 30, 27, 29, 26]);
    assert_eq!(ptr, out.read()?.as_ptr());
    mid.fill(5, |_| 7)?;
    assert_eq!(
        transpose.run_into(&mut ws, &mid, &mut out),
        Err(Error::Capacity {
            needed: 6,
            available: 5
        })
    );
    assert_eq!(out.read()?, [31, 28, 30, 27, 29, 26]);
    empty.run_into(&mut ws, &vacant, &mut out)?;
    assert!(out.read()?.is_empty());
    assert_eq!(ALLOCS.get(), before);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        mid.fill(6, |i| if i == 2 { panic!("producer failed") } else { 1 })
    }));
    assert!(panic.is_err());
    assert!(mid.read()?.is_empty());
    Ok(())
}

#[test]
fn prepared_materializations() -> Result<(), Error> {
    materializations(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    {
        assert!(tensil::Device::Metal
            .reserve_io::<u8>(isize::MAX as usize)
            .is_err());
        materializations(tensil::Device::Metal)?;
    }
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_materializations() -> Result<(), Error> {
    materializations(tensil::Device::Cuda)
}

fn projection_chain(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Layout, Linear, RowProgram};
    let weights = Linear::from_rows(vec![[2., -3., 1.], [1., 2., 3.]])?;
    let slot = weights.input(1..=5);
    let mut ws = device.workspace()?;
    let project = RowProgram::new(&slot)?
        .project(&weights)?
        .prepare(&mut ws, 0)?;
    let reverse = device.prepare_copy(Layout::contiguous([5, 3])?.slice(1, 2, 3, -1)?)?;
    let cast = device.prepare_cast(Layout::contiguous([5, 2])?)?;
    let transposed = device.prepare_copy(Layout::contiguous([5, 3])?.transpose())?;
    let no_columns = device.prepare_copy(Layout::strided(15, [5, 0], [3, 1], 15)?)?;
    let mut host = device.reserve_io::<f32>(15)?;
    let mut input = device.reserve_io(15)?;
    let mut result = device.reserve_io(10)?;
    let mut output = device.reserve_io::<i32>(10)?;
    let before = ALLOCS.get();
    for n in [3, 1, 5, 2] {
        host.fill_with(3 * n, |dst| {
            for (i, row) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *row = [i as f32 + 1., 2., n as f32];
            }
            Ok(())
        })?;
        reverse.run_active_rows_into(&mut ws, &host, &mut input)?;
        project.run_into(&mut ws, &input, &mut result)?;
        cast.run_active_rows_into(&mut ws, &result, &mut output)?;
        let values = output.read()?;
        assert_eq!(values.len(), n * 2);
        for (i, &row) in values.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(
                row,
                [2 * n as i32 - 5 + i as i32, n as i32 + 7 + 3 * i as i32]
            );
        }
    }
    host.fill(4, |_| 0.)?;
    assert!(slot.bind_io(&host).is_err());
    assert!(reverse
        .run_active_rows_into(&mut ws, &host, &mut input)
        .is_err());
    assert!(transposed
        .run_active_rows_into(&mut ws, &host, &mut input)
        .is_err());
    assert_eq!(input.read()?, [2., 2., 1., 2., 2., 2.]);
    host.fill(3, |_| 1.)?;
    no_columns.run_active_rows_into(&mut ws, &host, &mut input)?;
    assert!(input.read()?.is_empty());
    assert!(host
        .fill_with(3, |dst| {
            dst[1] = 17.;
            Err(Error::Invalid("producer"))
        })
        .is_err());
    reverse.run_active_rows_into(&mut ws, &host, &mut input)?;
    assert!(input.read()?.is_empty());
    assert_eq!(ALLOCS.get(), before);
    cast_matrix(device)
}

fn cast_matrix(device: tensil::Device) -> Result<(), Error> {
    let mut ws = device.workspace()?;
    macro_rules! check_source {
        ($values:expr) => {{
            let values = $values;
            let mut src = device.reserve_io(values.len())?;
            src.fill(values.len(), |i| values[i])?;
            macro_rules! check_dest {
                ($ty:ty) => {{
                    let mut dst = device.reserve_io::<$ty>(values.len())?;
                    let plan = device.prepare_cast(tensil::Layout::contiguous([values.len()])?)?;
                    let before = ALLOCS.get();
                    plan.run_into(&mut ws, &src, &mut dst)?;
                    let output = dst.read()?;
                    assert_eq!(output.len(), values.len());
                    for (&got, value) in output.iter().zip(values) {
                        assert_eq!(got.to_ne_bytes(), (value as $ty).to_ne_bytes());
                    }
                    assert_eq!(ALLOCS.get(), before);
                }};
            }
            check_dest!(f32);
            check_dest!(u32);
            check_dest!(i32);
            check_dest!(u16);
            check_dest!(u8);
        }};
    }
    check_source!([
        f32::from_bits(0x7fa1_1234),
        f32::NEG_INFINITY,
        f32::INFINITY,
        -0.,
        -1.75,
        1.75,
        65536.,
        2147483648.,
        4294967296.
    ]);
    check_source!([0u32, 255, 256, 65535, 65536, 16777217, 1 << 31, u32::MAX]);
    check_source!([i32::MIN, -16777217, -257, -1, 0, 65536, i32::MAX]);
    check_source!([0u16, 255, 256, 32769, 65535]);
    check_source!([0u8, 1, 127, 128, 255]);
    Ok(())
}

#[test]
fn resident_projections_and_casts() -> Result<(), Error> {
    projection_chain(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    projection_chain(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_resident_projections_and_casts() -> Result<(), Error> {
    projection_chain(tensil::Device::Cuda)
}

fn row_program(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Layout, Linear, RowProgram};
    let w = Linear::from_rows(vec![[0., 1., 0.], [1., 0., -1.]])?;
    let input = w.input(1..=5);
    let reverse = Layout::contiguous([3])?.slice(0, 2, 3, -1)?;
    let program = || RowProgram::new(&input)?.copy(reverse)?.project(&w);
    let mut ws = device.workspace()?;
    assert!(matches!(
        program()?.cast::<u16>().prepare(&mut ws, 99),
        Err(Error::Capacity {
            needed: 100,
            available: 99
        })
    ));
    let integer = program()?.cast::<u16>().prepare(&mut ws, 100)?;
    let wide = program()?
        .cast::<u16>()
        .cast::<f32>()
        .prepare(&mut ws, 100)?;
    let mut x = device.reserve_io(18)?;
    let mut y = device.reserve_io(10)?;
    let mut z = device.reserve_io(10)?;
    let before = ALLOCS.get();
    for n in [3, 1, 5, 2] {
        x.fill_with(3 * n, |data| {
            for (i, row) in data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                row.copy_from_slice(&[i as f32 + 0.5, 1.75, 2.25 - i as f32]);
            }
            Ok(())
        })?;
        integer.run_into(&mut ws, &x, &mut y)?;
        wide.run_into(&mut ws, &x, &mut z)?;
        assert_eq!(y.read()?, &[1, 1, 1, 0, 1, 0, 1, 0, 1, 0][..2 * n]);
        assert_eq!(
            z.read()?,
            &[1., 1., 1., 0., 1., 0., 1., 0., 1., 0.][..2 * n]
        );
    }
    x.fill(18, |_| 1.)?;
    assert_eq!(
        wide.run_into(&mut ws, &x, &mut z),
        Err(Error::Rows {
            rows: 6,
            min: 1,
            max: 5
        })
    );
    assert_eq!(z.read()?, &[1., 1., 1., 0.]);
    x.fill(3, |i| [2.5, 4.75, 12.25][i])?;
    wide.run_into(&mut ws, &x, &mut z)?;
    assert_eq!(z.read()?, &[4., 9.]);
    assert_eq!(ALLOCS.get(), before);

    let column = tensil::RowInput::matrix(1..=1, 1)?;
    let narrow = RowProgram::new(&column)?
        .cast::<u8>()
        .cast::<f32>()
        .prepare(&mut ws, 4)?;
    std::thread::scope(|scope| {
        let run = |value| -> Result<(), Error> {
            let mut worker = device.workspace()?;
            let mut x = device.reserve_io(1)?;
            let mut y = device.reserve_io(1)?;
            x.fill(1, |_| value)?;
            assert!(narrow.run_into(&mut worker, &x, &mut y).is_err());
            narrow.reserve_workspace(&mut worker)?;
            let before = ALLOCS.get();
            narrow.run_into(&mut worker, &x, &mut y)?;
            assert_eq!(y.read()?, &[f32::from(value as u8)]);
            assert_eq!(ALLOCS.get(), before);
            Ok(())
        };
        let a = scope.spawn(move || run(257.));
        run(13.75)?;
        a.join().unwrap()
    })?;
    Ok(())
}

#[test]
fn prepared_row_program() -> Result<(), Error> {
    row_program(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    row_program(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_row_program() -> Result<(), Error> {
    row_program(tensil::Device::Cuda)
}

fn row_bindings(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Comparison, Layout, RowInput, RowProgram};
    let primary = RowInput::matrix(1..=3, 1)?;
    let yes = RowInput::matrix(1..=3, 3)?;
    let no = RowInput::matrix(1..=1, 1)?;
    let repeat = Layout::contiguous([1])?.broadcast_to([3])?;
    let program = || {
        RowProgram::<u8>::typed(&primary)?
            .copy(repeat)?
            .select::<f32>(&yes, &no)
    };
    let mut ws = device.workspace()?;
    assert!(matches!(
        program()?.prepare(&mut ws, 11),
        Err(Error::Capacity {
            needed: 12,
            available: 11
        })
    ));
    let plan = program()?.prepare(&mut ws, 12)?;
    assert!(RowProgram::new(&primary)?
        .compare(Comparison::Equal, &yes)
        .is_err());
    assert!(RowProgram::<u8>::typed(&primary)?
        .select::<f32>(&primary, &no)
        .is_err());
    let foreign = RowInput::matrix(1..=3, 3)?;
    let mut a = device.reserve_io(3)?;
    let mut b = device.reserve_io(9)?;
    let mut c = device.reserve_io(1)?;
    let mut out = device.reserve_io(6)?;
    a.fill(2, |i| [128u8, 0][i])?;
    b.fill(6, |i| [-0., 1., 2., 3., 4., 5.][i])?;
    c.fill(1, |_| f32::from_bits(0x7fc0_abcd))?;
    let before = ALLOCS.get();
    plan.run_bound_into(
        &mut ws,
        [no.bind_arg(&c), yes.bind_arg(&b), primary.bind_arg(&a)],
        &mut out,
    )?;
    for (i, &value) in out.read()?.iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            [
                0x80000000,
                1f32.to_bits(),
                2f32.to_bits(),
                0x7fc0_abcd,
                0x7fc0_abcd,
                0x7fc0_abcd
            ][i]
        );
    }
    let prev = out.read()?[0].to_bits();
    for bad in [yes.bind_arg(&a), primary.bind_arg(&a), foreign.bind_arg(&b)] {
        assert!(plan
            .run_bound_into(
                &mut ws,
                [primary.bind_arg(&a), bad, no.bind_arg(&c)],
                &mut out
            )
            .is_err());
    }
    assert!(plan.run_into(&mut ws, &a, &mut out).is_err());
    b.fill(3, |_| 9.)?;
    assert!(plan
        .run_bound_into(
            &mut ws,
            [primary.bind_arg(&a), yes.bind_arg(&b), no.bind_arg(&c)],
            &mut out
        )
        .is_err());
    assert_eq!(out.read()?.len(), 6);
    assert_eq!(out.read()?[0].to_bits(), prev);
    a.fill(1, |_| 1)?;
    plan.run_bound_into(
        &mut ws,
        [yes.bind_arg(&b), no.bind_arg(&c), primary.bind_arg(&a)],
        &mut out,
    )?;
    assert_eq!(out.read()?, &[9.; 3]);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn prepared_row_bindings() -> Result<(), Error> {
    row_bindings(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    row_bindings(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_row_bindings() -> Result<(), Error> {
    row_bindings(tensil::Device::Cuda)
}

fn row_reductions(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Binary, Layout, Reduce::*, RowInput, RowProgram, Unary};
    let mut ws = device.workspace()?;
    let slot = RowInput::matrix(1..=5, 4)?;
    let bias = RowInput::matrix(1..=1, 4)?;
    let root = RowProgram::new(&slot)?;
    let logits = root.binary(Binary::Add, &bias)?;
    let max = logits.reduce(Maximum);
    let _unused = max
        .copy(Layout::contiguous([1])?.broadcast_to([4096])?)?
        .unary(Unary::Exp);
    assert!(max.binary(Binary::Div, &logits).is_err());
    assert!(root
        .binary(Binary::Add, &RowProgram::new(&bias)?.unary(Unary::Neg))
        .is_err());
    let softmax = logits.softmax()?;
    assert!(matches!(
        softmax.prepare(&mut ws, 179),
        Err(Error::Capacity {
            needed: 180,
            available: 179
        })
    ));
    let plan = softmax.prepare(&mut ws, 180)?;
    let mut x = device.reserve_io(20)?;
    let mut b = device.reserve_io(4)?;
    let mut y = device.reserve_io(20)?;
    b.fill(4, |i| [2., -3., 1., -1.][i])?;
    let before = ALLOCS.get();
    for n in [3, 1, 5, 2] {
        x.fill(n * 4, |i| 1000. + (i % 4 * (i / 4 + 1)) as f32)?;
        plan.run_bound_into(&mut ws, [bias.bind_arg(&b), slot.bind_arg(&x)], &mut y)?;
        for (r, row) in y.read()?.as_chunks::<4>().0.iter().enumerate() {
            let weights = [2., -3., 1., -1.].map(f64::from);
            let terms =
                std::array::from_fn::<_, 4, _>(|c| (weights[c] + (c * (r + 1)) as f64).exp());
            let sum = terms.iter().sum::<f64>();
            for (&got, t) in row.iter().zip(terms) {
                assert!((f64::from(got) - t / sum).abs() < 2e-6);
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    let nan = f32::NAN;
    let data = [-0., 0., -0., 0., 2., -3., 2., 5., 1., nan, nan, 4.];
    x.fill(data.len(), |i| data[i])?;
    for (op, expected) in [
        (Sum, [0., 6., nan]),
        (Mean, [0., 1.5, nan]),
        (Product, [0., -60., nan]),
        (Minimum, [-0., -3., nan]),
        (Maximum, [0., 5., nan]),
        (
            LogSumExp,
            [
                4f32.ln(),
                (2. * 2f64.exp() + (-3f64).exp() + 5f64.exp()).ln() as f32,
                nan,
            ],
        ),
    ] {
        root.reduce(op)
            .prepare(&mut ws, 0)?
            .run_into(&mut ws, &x, &mut y)?;
        for (&got, want) in y.read()?.iter().zip(expected) {
            if want.is_nan() {
                assert!(got.is_nan());
            } else if op == LogSumExp {
                assert!((got - want).abs() < 2e-6);
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "{op:?}");
            }
        }
    }
    let mut indices = device.reserve_io(5)?;
    for (p, expected) in [(root.argmin(), [0, 1, 1]), (root.argmax(), [0, 3, 1])] {
        p.prepare(&mut ws, 0)?.run_into(&mut ws, &x, &mut indices)?;
        assert_eq!(indices.read()?, &expected);
    }
    let mut masks = device.reserve_io(20)?;
    let mut flags = device.reserve_io(5)?;
    masks.fill(12, |i| [0u8, 0, 0, 0, 128, 1, 255, 1, 0, 0, 7, 0][i])?;
    let mask = RowProgram::<u8>::typed(&slot)?;
    for (p, expected) in [(mask.all(), [0, 1, 0]), (mask.any(), [0, 1, 1])] {
        p.prepare(&mut ws, 0)?
            .run_into(&mut ws, &masks, &mut flags)?;
        assert_eq!(flags.read()?, &expected);
    }
    // Both computed selection arms and the mask are live at the final dispatch.
    let select = root
        .classify(tensil::Classify::IsNan)
        .select::<f32>(&root.reduce(Mean), &root.unary(Unary::Neg))?;
    select
        .prepare(&mut ws, usize::MAX)?
        .run_into(&mut ws, &x, &mut y)?;
    for (&got, v) in y.read()?.iter().zip(data) {
        if v.is_nan() {
            assert!(got.is_nan());
        } else {
            assert_eq!(got.to_bits(), (-v).to_bits());
        }
    }
    Ok(())
}

#[test]
fn prepared_row_reductions() -> Result<(), Error> {
    row_reductions(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    row_reductions(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_row_reductions() -> Result<(), Error> {
    row_reductions(tensil::Device::Cuda)
}

fn row_statistics(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Layout, Reduce, RowInput, RowProgram};
    let mut ws = device.workspace()?;
    let row = RowProgram::new(&RowInput::matrix(1..=5, 4)?)?;
    let mut x = device.reserve_io(20)?;
    let mut y = device.reserve_io(20)?;
    let mut counts = device.reserve_io(5)?;
    let a = 16777216.;
    let m = f32::MAX;
    let tiny = f32::from_bits(1);
    let data = [
        a,
        a + 2.,
        a + 6.,
        a,
        m,
        -m,
        -m,
        m,
        -0.,
        tiny,
        -tiny,
        0.,
        f32::NAN,
        1.,
        2.,
        3.,
        1.,
        m,
        f32::INFINITY,
        m,
    ];
    x.fill(20, |i| data[i])?;
    for (p, want) in [
        (
            row.reduce(Reduce::Variance),
            [6., f32::INFINITY, 0., f32::NAN, f32::NAN],
        ),
        (
            row.reduce(Reduce::StdDev),
            [6f32.sqrt(), m, tiny, f32::NAN, f32::NAN],
        ),
        (row.median()?, [a, 0., 0., f32::NAN, m]),
    ] {
        let plan = p.prepare(&mut ws, usize::MAX)?;
        let before = ALLOCS.get();
        plan.run_into(&mut ws, &x, &mut y)?;
        assert_eq!(y.read()?.len(), want.len());
        for (&got, expected) in y.read()?.iter().zip(want) {
            if expected.is_nan() {
                assert!(got.is_nan());
            } else if expected.is_infinite() || expected == 0. || expected == m {
                assert_eq!(got, expected);
            } else {
                assert!(
                    (got - expected).abs() <= tiny.max(2e-6 * expected),
                    "{got} vs {expected}"
                );
            }
        }
        assert_eq!(ALLOCS.get(), before);
    }
    row.count_nonzero()
        .prepare(&mut ws, 0)?
        .run_into(&mut ws, &x, &mut counts)?;
    assert_eq!(counts.read()?, &[4, 4, 2, 4, 4]);
    x.fill(8, |i| [1., 5., 2., -6., 10., -3., 9., 6.][i])?;
    let matrix = Layout::contiguous([2, 2])?;
    row.copy(matrix.diagonal::<1>(0, 1, 0)?)?
        .reduce(Reduce::Sum)
        .prepare(&mut ws, 16 * 5)?
        .run_into(&mut ws, &x, &mut y)?;
    assert_eq!(y.read()?, &[-5., 16.]);
    let diff = row.diff()?;
    diff.prepare(&mut ws, usize::MAX)?
        .run_into(&mut ws, &x, &mut y)?;
    assert_eq!(y.read()?, &[4., -3., -8., -13., 12., -3.]);
    diff.median()?
        .prepare(&mut ws, usize::MAX)?
        .run_into(&mut ws, &x, &mut y)?;
    assert_eq!(y.read()?, &[-3., -3.]);
    Ok(())
}

#[test]
fn prepared_row_statistics() -> Result<(), Error> {
    row_statistics(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    row_statistics(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_row_statistics() -> Result<(), Error> {
    row_statistics(tensil::Device::Cuda)
}

fn row_indexing(device: tensil::Device) -> Result<(), Error> {
    use tensil::{RowInput, RowProgram, Scatter};
    let mut ws = device.workspace()?;
    let xslot = RowInput::matrix(1..=2, 8)?;
    let prog = RowProgram::new(&xslot)?;
    let mut x = device.reserve_io(16)?;
    let mut ids = device.reserve_io(16)?;
    let mut y = device.reserve_io(16)?;
    let tiny = f32::from_bits(1);
    let data = [
        f32::from_bits(0x7fc01234),
        0.,
        -tiny,
        -0.,
        tiny,
        4.,
        f32::from_bits(0xffc0abcd),
        4.,
    ];
    x.fill(16, |i| data[(i + i / 8) % 8])?;
    for (descending, order) in [
        (false, [2, 1, 3, 4, 5, 7, 0, 6]),
        (true, [5, 7, 4, 1, 3, 2, 0, 6]),
    ] {
        let indices = prog.argsort(descending).prepare(&mut ws, 0)?;
        let values = prog.sort(descending)?.prepare(&mut ws, 64)?;
        let before = ALLOCS.get();
        indices.run_into(&mut ws, &x, &mut ids)?;
        values.run_into(&mut ws, &x, &mut y)?;
        assert_eq!(&ids.read()?[..8], &order);
        let second = if descending {
            [4, 6, 3, 0, 2, 1, 5, 7]
        } else {
            [1, 0, 2, 3, 4, 6, 5, 7]
        };
        assert_eq!(&ids.read()?[8..], &second);
        for (&v, &i) in y.read()?[..8].iter().zip(&order) {
            assert_eq!(v.to_bits(), data[i as usize].to_bits());
        }
        assert_eq!(ALLOCS.get(), before);
    }
    let top = prog.topk_indices(3)?.prepare(&mut ws, 64)?;
    top.run_into(&mut ws, &x, &mut ids)?;
    assert_eq!(ids.read()?, &[5, 7, 4, 4, 6, 3]);
    assert!(prog.topk_indices(0).is_err() && prog.topk_indices(9).is_err());
    let bias = RowInput::matrix(1..=1, 8)?;
    let mut b = device.reserve_io(8)?;
    b.fill(8, |i| if i == 4 { 10. } else { 0. })?;
    let routes = prog.binary(tensil::Binary::Add, &bias)?.topk_indices(2)?;
    let weights = prog.take_along(&routes)?.prepare(&mut ws, 128)?;
    let before = ALLOCS.get();
    weights.run_bound_into(&mut ws, [bias.bind_arg(&b), xslot.bind_arg(&x)], &mut y)?;
    assert_eq!(y.read()?, &[tiny, 4., 4., 4.]);
    assert_eq!(ALLOCS.get(), before);
    let j = RowInput::matrix(1..=1, 3)?;
    let v = RowInput::matrix(1..=2, 3)?;
    let mut jbuf = device.reserve_io(3)?;
    let mut vbuf = device.reserve_io(6)?;
    jbuf.fill(3, |i| [2u32, 0, 2][i])?;
    let values = [10., 20., 30., 40., 50., 60., 70., 80.];
    x.fill(16, |i| values[i % 8] + (i / 8) as f32)?;
    vbuf.fill(6, |i| [5., -2., 3., -1., 4., -3.][i])?;
    for (op, expected) in [
        (Scatter::Replace, [-2., 3., 4., -3.]),
        (Scatter::Add, [8., 38., 15., 27.]),
        (Scatter::Product, [-20., 450., 44., 93.]),
        (Scatter::Minimum, [-2., 3., 4., -3.]),
        (Scatter::Maximum, [10., 30., 11., 31.]),
    ] {
        let plan = prog.scatter(op, &j, &v)?.prepare(&mut ws, 0)?;
        let before = ALLOCS.get();
        plan.run_bound_into(
            &mut ws,
            [xslot.bind_arg(&x), j.bind_arg(&jbuf), v.bind_arg(&vbuf)],
            &mut y,
        )?;
        let got = y.read()?;
        assert_eq!([got[0], got[2], got[8], got[10]], expected);
        for r in 0..2 {
            for c in [1, 3, 4, 5, 6, 7] {
                assert_eq!(got[r * 8 + c], values[c] + r as f32);
            }
        }
        jbuf.fill(3, |i| [2, 0, u32::MAX][i])?;
        assert_eq!(
            plan.run_bound_into(
                &mut ws,
                [xslot.bind_arg(&x), j.bind_arg(&jbuf), v.bind_arg(&vbuf)],
                &mut y
            ),
            Err(Error::Invalid("row index out of bounds"))
        );
        assert!(y.read()?.is_empty());
        jbuf.fill(3, |i| [2, 0, 2][i])?;
        assert_eq!(ALLOCS.get(), before);
    }
    let gather = prog.cast::<u16>().take_along(&j)?.prepare(&mut ws, 32)?;
    let mut words = device.reserve_io(6)?;
    let before = ALLOCS.get();
    for id in [2, 8, 2] {
        jbuf.fill(3, |i| [2, 0, id][i])?;
        let result =
            gather.run_bound_into(&mut ws, [xslot.bind_arg(&x), j.bind_arg(&jbuf)], &mut words);
        if id == 8 {
            assert_eq!(result, Err(Error::Invalid("row index out of bounds")));
            assert!(words.read()?.is_empty());
        } else {
            result?;
            assert_eq!(words.read()?, &[30, 10, 30, 31, 11, 31]);
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn prepared_row_indexing() -> Result<(), Error> {
    row_indexing(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    row_indexing(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_row_indexing() -> Result<(), Error> {
    row_indexing(tensil::Device::Cuda)
}

fn row_outputs(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Binary, Layout, Reduce, RowInput, RowOutputs, RowProgram};
    let mut ws = device.workspace()?;
    let slot = RowInput::matrix(1..=3, 3)?;
    let bias = RowInput::matrix(1..=1, 3)?;
    let scores = RowProgram::new(&slot)?;
    let ids = scores.binary(Binary::Add, &bias)?.topk_indices(2)?;
    let selected = scores.take_along(&ids)?;
    let weights = selected.binary(Binary::Div, &selected.reduce(Reduce::Sum))?;
    let mut outputs = RowOutputs::new();
    let indices = outputs.request(&ids);
    let raw = outputs.request(&selected);
    let normalized = outputs.request(&weights);
    let plan = outputs.prepare(&mut ws)?;
    let mut x = device.reserve_io(9)?;
    let mut b = device.reserve_io(3)?;
    let mut routes = device.reserve_io(6)?;
    let mut gates = device.reserve_io(6)?;
    let mut unscaled = device.reserve_io(6)?;
    b.fill(3, |i| [-0.45, 0., 0.20][i])?;
    let before = ALLOCS.get();
    for rows in [2, 1, 3] {
        x.fill(3 * rows, |i| {
            [0.50, 0.30, 0.20, 0.90, 0.05, 0.05, 0.10, 0.70, 0.20][i]
        })?;
        plan.run_bound_into(
            &mut ws,
            [bias.bind_arg(&b), slot.bind_arg(&x)],
            [
                normalized.bind(&mut gates),
                indices.bind(&mut routes),
                raw.bind(&mut unscaled),
            ],
        )?;
        assert_eq!(routes.read()?, &[2, 1, 0, 2, 1, 2][..2 * rows]);
        assert_eq!(
            unscaled.read()?,
            &[0.2, 0.3, 0.9, 0.05, 0.7, 0.2][..2 * rows]
        );
        let got = gates.read()?;
        assert_eq!(got.len(), 2 * rows);
        for (&g, expected) in got
            .iter()
            .zip([0.4, 0.6, 18. / 19., 1. / 19., 7. / 9., 2. / 9.])
        {
            assert!((g - expected).abs() < 2e-6);
        }
    }
    assert_eq!(ALLOCS.get(), before);
    let mut short = device.reserve_io(1)?;
    short.fill(1, |_| 73.)?;
    assert_eq!(
        plan.run_bound_into(
            &mut ws,
            [bias.bind_arg(&b), slot.bind_arg(&x)],
            [
                indices.bind(&mut routes),
                raw.bind(&mut unscaled),
                normalized.bind(&mut short)
            ]
        ),
        Err(Error::Capacity {
            needed: 6,
            available: 1
        })
    );
    assert_eq!(short.read()?, &[73.]);
    assert_eq!(routes.read()?, &[2, 1, 0, 2, 1, 2]);

    let narrow = scores.copy(Layout::contiguous([3])?.narrow(0, 0, 2)?)?;
    let gathered = narrow.take_along(&ids)?;
    let mut outputs = RowOutputs::new();
    let gathered = outputs.request(&gathered);
    let ids = outputs.request(&ids);
    let scores_out = outputs.request(&selected);
    let checked = outputs.prepare(&mut ws)?;
    let args = [slot.bind_arg(&x), bias.bind_arg(&b)];
    assert_eq!(
        checked.run_bound_into(
            &mut ws,
            args,
            [gathered.bind(&mut unscaled), ids.bind(&mut routes)]
        ),
        Err(Error::Invalid("wrong row output count"))
    );
    assert_eq!(unscaled.read()?, &[0.2, 0.3, 0.9, 0.05, 0.7, 0.2]);
    assert_eq!(routes.read()?, &[2, 1, 0, 2, 1, 2]);
    for wrong in [&normalized, &gathered] {
        assert_eq!(
            checked.run_bound_into(
                &mut ws,
                args,
                [
                    ids.bind(&mut routes),
                    gathered.bind(&mut gates),
                    wrong.bind(&mut unscaled)
                ]
            ),
            Err(Error::Invalid("invalid row output binding"))
        );
        assert_eq!(unscaled.read()?, &[0.2, 0.3, 0.9, 0.05, 0.7, 0.2]);
        assert_eq!(routes.read()?, &[2, 1, 0, 2, 1, 2]);
        assert_eq!(gates.read()?.len(), 6);
    }
    for (values, ok) in [([0., 0., 1.], false), ([3., 2., 0.], true)] {
        x.fill(3, |i| values[i])?;
        let result = checked.run_bound_into(
            &mut ws,
            [slot.bind_arg(&x), bias.bind_arg(&b)],
            [
                gathered.bind(&mut gates),
                scores_out.bind(&mut unscaled),
                ids.bind(&mut routes),
            ],
        );
        if ok {
            result?;
            assert_eq!(gates.read()?, &[3., 2.]);
            assert_eq!(routes.read()?, &[0, 1]);
            assert_eq!(unscaled.read()?, &[3., 2.]);
        } else {
            assert_eq!(result, Err(Error::Invalid("row index out of bounds")));
            assert!(
                gates.read()?.is_empty()
                    && routes.read()?.is_empty()
                    && unscaled.read()?.is_empty()
            );
        }
    }

    let sorted = scores.argsort(false);
    let reverse = sorted.copy(Layout::contiguous([3])?.slice(0, 2, 3, -1)?)?;
    let mut outputs = RowOutputs::new();
    let forward = outputs.request(&sorted);
    let backward = outputs.request(&reverse);
    let reversed = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    let mut first = device.reserve_io(3)?;
    let mut second = device.reserve_io(3)?;
    reversed.run_bound_into(
        &mut ws,
        [slot.bind_arg(&x)],
        [backward.bind(&mut second), forward.bind(&mut first)],
    )?;
    assert_eq!(first.read()?, &[2, 1, 0]);
    assert_eq!(second.read()?, &[0, 1, 2]);

    let external = RowInput::matrix(1..=1, 3)?;
    let mut outputs = RowOutputs::new();
    let ids = outputs.request(&sorted);
    let values = outputs.request(&scores.take_along(&external)?);
    let pair = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    let mut other = device.workspace()?;
    let args = [slot.bind_arg(&x), external.bind_arg(&second)];
    if device != tensil::Device::Scalar {
        assert!(pair
            .run_bound_into(
                &mut other,
                args,
                [ids.bind(&mut first), values.bind(&mut gates)]
            )
            .is_err());
        assert_eq!(first.read()?, &[2, 1, 0]);
        assert_eq!(gates.read()?, &[3., 2.]);
    }
    pair.reserve_workspace(&mut other)?;
    pair.run_bound_into(
        &mut other,
        args,
        [ids.bind(&mut first), values.bind(&mut gates)],
    )?;
    assert_eq!(first.read()?, &[2, 1, 0]);
    assert_eq!(gates.read()?, &[3., 2., 0.]);
    Ok(())
}

fn shaped_values(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let q = Dim::dynamic(1..=6)?;
    let k = Dim::dynamic(1..=6)?;
    let a = Input::<2>::new((q, 1))?;
    let b = Input::<2>::new((1, k))?;
    let bias = Input::<2>::new((q, k))?;
    let scores = (&Tensor::input(&a) * &Tensor::input(&b))?;
    let scores = (&scores + &Tensor::input(&bias))?;
    assert!(scores.reshape([36]).is_err());
    let permuted = scores.reshape((q, 1, k))?.permute([2, 0, 1])?;
    let sums = permuted.sum(1)?;
    let probabilities = permuted.softmax(1)?;
    let mut outputs = Outputs::new();
    let p = outputs.request(&probabilities);
    let s = outputs.request(&scores);
    let t = outputs.request(&sums);
    let mean = outputs.request(&permuted.reduce(1, tensil::Reduce::Mean)?);
    let delta = (&Tensor::input(&a) - &Tensor::input(&b))?;
    let d = outputs.request(&delta);
    let peak = outputs.request(&delta.abs().max(1)?);
    let rms = outputs.request(&delta.mul(&delta)?.reduce(1, tensil::Reduce::Mean)?.sqrt());
    let neg = outputs.request(&Tensor::input(&bias).sub(&scores)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut outputs = Outputs::new();
    let shifted = outputs.request(&Tensor::input(&bias).add(&Tensor::input(&a))?);
    let shift = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    let (mut x, mut y, mut z) = (
        a.reserve(device)?,
        b.reserve(device)?,
        bias.reserve(device)?,
    );
    let (mut prob, mut raw, mut sum) = (p.reserve(device)?, s.reserve(device)?, t.reserve(device)?);
    let mut avg = mean.reserve(device)?;
    let mut diff = d.reserve(device)?;
    let mut peaks = peak.reserve(device)?;
    let mut error = rms.reserve(device)?;
    let mut negated = neg.reserve(device)?;
    assert_eq!(raw.shape(), None);
    let before = ALLOCS.get();
    for (m, n) in [(5, 6), (2, 6), (3, 4)] {
        x.fill([m, 1], |i| (i + 1) as f32)?;
        y.fill([1, n], |j| (j + 1) as f32)?;
        z.fill([m, n], |_| 0.)?;
        shift.run(
            &mut ws,
            [bias.bind(&z), a.bind(&x)],
            [shifted.bind(&mut raw)],
        )?;
        shift.run(
            &mut ws,
            [bias.bind(&raw), a.bind(&x)],
            [shifted.bind(&mut negated)],
        )?;
        shift.run(
            &mut ws,
            [bias.bind(&negated), a.bind(&x)],
            [shifted.bind(&mut raw)],
        )?;
        for (i, &v) in raw.read()?.iter().enumerate() {
            assert_eq!(v, (3 * (i / n + 1)) as f32);
        }
        plan.run(
            &mut ws,
            [bias.bind(&z), b.bind(&y), a.bind(&x)],
            [
                t.bind(&mut sum),
                mean.bind(&mut avg),
                s.bind(&mut raw),
                p.bind(&mut prob),
                d.bind(&mut diff),
                peak.bind(&mut peaks),
                rms.bind(&mut error),
                neg.bind(&mut negated),
            ],
        )?;
        assert_eq!(peaks.shape(), Some([m, 1]));
        for (i, &v) in peaks.read()?.iter().enumerate() {
            assert_eq!(v, i.max(i.abs_diff(n - 1)) as f32);
        }
        assert_eq!(error.shape(), Some([m, 1]));
        for (i, &got) in error.read()?.iter().enumerate() {
            let squares = (0..n).map(|j| (i as f64 - j as f64).powi(2)).sum::<f64>();
            assert!((f64::from(got) - (squares / n as f64).sqrt()).abs() < 1e-6);
        }
        assert_eq!(raw.shape(), Some([m, n]));
        assert_eq!(sum.shape(), Some([n, 1, 1]));
        assert_eq!(avg.shape(), Some([n, 1, 1]));
        assert_eq!(prob.shape(), Some([n, m, 1]));
        let raw = raw.read()?;
        let sum = sum.read()?;
        let avg = avg.read()?;
        let prob = prob.read()?;
        let diff = diff.read()?;
        let negated = negated.read()?;
        for j in 0..n {
            assert_eq!(sum[j], ((j + 1) * m * (m + 1) / 2) as f32);
            assert_eq!(avg[j], ((j + 1) * (m + 1)) as f32 / 2.);
            let denom: f64 = (1..=m).map(|i| (((j + 1) * i) as f64).exp()).sum();
            for i in 0..m {
                let value = ((i + 1) * (j + 1)) as f64;
                assert_eq!(diff[i * n + j], i as f32 - j as f32);
                assert_eq!(negated[i * n + j], -value as f32);
                assert_eq!(raw[i * n + j], value as f32);
                assert!((prob[j * m + i] as f64 - value.exp() / denom).abs() < 1e-5);
            }
        }
    }
    z.fill([2, 6], |_| 1.)?;
    assert!(plan
        .run(
            &mut ws,
            [a.bind(&x), b.bind(&y), bias.bind(&z)],
            [
                p.bind(&mut prob),
                s.bind(&mut raw),
                t.bind(&mut sum),
                mean.bind(&mut avg),
                d.bind(&mut diff),
                peak.bind(&mut peaks),
                rms.bind(&mut error),
                neg.bind(&mut negated)
            ]
        )
        .is_err());
    assert_eq!(raw.shape(), Some([3, 4]));
    assert_eq!(&raw.read()?[8..], &[3., 6., 9., 12.]);
    assert_eq!(ALLOCS.get(), before);
    let edges = [-0., f32::INFINITY, -1., f32::NAN, f32::from_bits(1 << 21)];
    let mut outputs = Outputs::new();
    let roots = outputs.request(&Tensor::constant([5], &edges)?.sqrt());
    let plan = outputs.prepare(&mut ws)?;
    let mut dst = roots.reserve(device)?;
    plan.run(&mut ws, [], [roots.bind(&mut dst)])?;
    let v = dst.read()?;
    assert_eq!(v[0].to_bits(), (-0.0f32).to_bits());
    assert_eq!(v[1], f32::INFINITY);
    assert!(v[2].is_nan() && v[3].is_nan());
    assert!(v[4] == 2f32.powi(-64) || (device != tensil::Device::Scalar && v[4].to_bits() == 0));
    shaped_timestep_embedding(device)?;
    shaped_concat(device)?;
    shaped_geglu(device)?;
    shaped_projected_geglu(device)?;
    shaped_gate(device)?;
    shaped_pointwise(device)?;
    shaped_masks(device)?;
    shaped_relative_bias(device)?;
    shaped_layer_norm(device)?;
    shaped_group_norm(device)?;
    shaped_conv2d(device)?;
    shaped_pad(device)?;
    shaped_conv2d_sides(device)?;
    shaped_conv1d(device)?;
    shaped_resample(device)?;
    shaped_time_injection(device)?;
    shaped_upsample_conv(device)?;
    shaped_skip_conv(device)?;
    shaped_guidance(device)?;
    shaped_window_mask(device)?;
    shaped_image_tokens(device)?;
    shaped_cross_attention(device)?;
    shaped_decoder_attention(device)?;
    shaped_embedding(device)?;
    shaped_routes(device)?;
    shaped_scatter(device)?;
    shaped_argmin(device)?;
    shaped_argmax(device)?;
    shaped_argmax_where(device)?;
    shaped_scan(device, 0)?;
    shaped_scan(device, 1)?;
    reserved_guidance_inputs(device)?;
    owned_outputs_handoff(device)?;
    shaped_windows(device)
}

fn shaped_relative_bias(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let q = Dim::dynamic(1..=3)?;
    let k = Dim::dynamic(1..=8)?;
    let r = Dim::dynamic(1..=4)?;
    let query = Input::new((2, q, 1))?;
    let rel = Input::new((2, q, r))?;
    let tau = Input::new((q, 1))?;
    let keys = Input::new((k, 1))?;
    let scale = Tensor::input(&tau);
    let scores = Tensor::input(&query)
        .mul(&scale)?
        .matmul(&Tensor::input(&keys).permute([1, 0])?)?;
    let bias = Tensor::input(&rel)
        .mul(&scale)?
        .gather_relative_bias(scores.dims()[2])?;
    let mut outputs = Outputs::new();
    let logits = outputs.request(&scores.add(&bias)?);
    let mut ws = device.workspace()?;
    #[cfg(all(tensil_cuda, not(feature = "cubecl")))]
    if device == tensil::Device::Cuda {
        assert!(matches!(
            outputs.prepare(&mut ws),
            Err(Error::Unsupported(
                "CUDA relative bias gather needs the cubecl feature"
            ))
        ));
        return Ok(());
    }
    let plan = outputs.prepare(&mut ws)?;
    let chunk = Input::new((q, 1))?;
    let mut writes = Outputs::new();
    let (_, history) = Tensor::input(&chunk).append_rows(k, &mut writes)?;
    let append = writes.prepare(&mut ws)?;
    let (mut x, mut b, mut t) = (
        query.reserve(device)?,
        rel.reserve(device)?,
        tau.reserve(device)?,
    );
    let (mut cache, mut new, mut out) = (
        history.reserve(device)?,
        chunk.reserve(device)?,
        logits.reserve(device)?,
    );
    let attend = |ws: &mut _, cache: &_, x: &_, b: &_, t: &_, out: &mut _| {
        plan.run(
            ws,
            [query.bind(x), rel.bind(b), tau.bind(t), keys.bind(cache)],
            [logits.bind(out)],
        )
    };
    let before = ALLOCS.get();
    let mut start = 0;
    for (n, extent) in [(3, 4), (2, 2), (1, 3)] {
        x.fill([2, n, 1], |a| (a + 1) as f32)?;
        b.fill([2, n, extent], |a| {
            (10 * (a / extent + 1) + a % extent) as f32
        })?;
        t.fill([n, 1], |i| 1.25 + 0.25 * i as f32)?;
        new.fill([n, 1], |i| (start + i + 1) as f32)?;
        if start == 3 {
            // Before append, K=3 still fits Q=2. Key 2 looks future to query 0 at position 3.
            attend(&mut ws, &cache, &x, &b, &t, &mut out)?;
            assert_eq!(out.read()?[2], 1.25 * 3.);
        }
        append.run(&mut ws, &new, [history.bind(&mut cache)])?;
        attend(&mut ws, &cache, &x, &b, &t, &mut out)?;
        let end = start + n;
        assert_eq!(out.shape(), Some([2, n, end]));
        let got = out.read()?;
        for (row, lane) in got.chunks_exact(end).enumerate() {
            let i = row % n;
            let pos = start + i;
            for (j, &v) in lane.iter().enumerate() {
                let relative = match pos.checked_sub(j) {
                    Some(d) if d < extent => 10 * (row + 1) + d,
                    _ => 0,
                };
                assert_eq!(
                    v,
                    ((row + 1) * (j + 1) + relative) as f32 * (1.25 + 0.25 * i as f32)
                );
            }
        }
        start = end;
    }
    cache.fill([1, 1], |_| 0.)?;
    x.fill([2, 2, 1], |_| 0.)?;
    b.fill([2, 2, 3], |_| 0.)?;
    t.fill([2, 1], |_| 1.)?;
    assert_eq!(
        attend(&mut ws, &cache, &x, &b, &t, &mut out),
        Err(Error::Invalid(
            "relative bias needs at least as many keys as queries"
        ))
    );
    assert_eq!(out.shape(), Some([2, 1, 6]));
    assert_eq!(ALLOCS.get(), before);

    let bits = [0x80000000, 0x7fc01234, 1, 0xff800000];
    let rel = Tensor::constant([2, 2], &bits.map(f32::from_bits))?;
    let mut outputs = Outputs::new();
    let raw = outputs.request(&rel.gather_relative_bias(3)?);
    let plan = outputs.prepare(&mut ws)?;
    let mut out = raw.reserve(device)?;
    plan.run(&mut ws, [], [raw.bind(&mut out)])?;
    assert!(out
        .read()?
        .iter()
        .map(|v| v.to_bits())
        .eq([bits[1], bits[0], 0, 0, bits[3], bits[2]]));
    Ok(())
}

fn shaped_scan(device: tensil::Device, axis: usize) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Scan::*, ScanMode::*, Tensor};
    let mut dims = [2.into(); 2];
    dims[axis] = Dim::dynamic(1..=4)?;
    let slot = Input::new(dims)?;
    let x = Tensor::input(&slot);
    let mut ws = device.workspace()?;
    let mut input = slot.reserve(device)?;
    let data = [1., 2., -16777216., 3., 1., 5., 16777216., 7.];
    for (mode, reverse, inclusive) in [
        (ForwardInclusive, false, true),
        (ForwardExclusive, false, false),
        (ReverseInclusive, true, true),
        (ReverseExclusive, true, false),
    ] {
        for op in [Sum, Product, Minimum, Maximum, LogAddExp] {
            let mut outputs = Outputs::new();
            let dest = outputs.request(&x.scan(axis, op, mode)?);
            let plan = outputs.prepare(&mut ws)?;
            let mut out = dest.reserve(device)?;
            let before = ALLOCS.get();
            for n in [4, 3, 1, 4] {
                let mut shape = [2; 2];
                shape[axis] = n;
                input.fill(shape, |i| data[i])?;
                plan.run(&mut ws, [slot.bind(&input)], [dest.bind(&mut out)])?;
                assert_eq!(out.shape(), Some(shape));
                let mut expected = [0.; 8];
                TensorView::view(&data[..2 * n], shape)?.scan_axis_into(
                    axis,
                    op,
                    reverse,
                    inclusive,
                    &mut expected,
                )?;
                for (&got, &want) in out.read()?.iter().zip(&expected[..2 * n]) {
                    assert!(
                        got.to_bits() == want.to_bits()
                            || (op == LogAddExp && (got - want).abs() < 1e-6),
                        "{op:?} {mode:?}: {got} vs {want}"
                    );
                }
            }
            assert_eq!(ALLOCS.get(), before);
        }
    }
    Ok(())
}

fn owned_outputs_handoff(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let rows = Dim::dynamic(1..=2)?;
    let (x, r) = (Input::new((rows, 2))?, Input::new((rows, 2))?);
    let value = (&Tensor::input(&x) * 2.).add(&Tensor::input(&r))?;
    let mut outputs = Outputs::new();
    let (_, cache) = value.append_rows(Dim::dynamic(1..=3)?, &mut outputs)?;
    let last = outputs.request(&value);
    let mut producer = outputs
        .with_scratch_limit(4096)
        .prepare_in(device.workspace()?)?;
    let next = Input::new((Dim::dynamic(1..=3)?, 2))?;
    let mut outputs = Outputs::new();
    let dst = outputs.request(&(&Tensor::input(&next) * -2.));
    let mut consumer = outputs
        .with_scratch_limit(4096)
        .prepare_in(device.workspace()?)?;
    let (mut xb, mut rb) = (x.reserve(device)?, r.reserve(device)?);
    let (mut prefix, mut latest, mut result) = (
        cache.reserve(device)?,
        last.reserve(device)?,
        dst.reserve(device)?,
    );
    let before = ALLOCS.get();
    for (n, xv, rv) in [(2, 1., 10.), (1, 10., 1.)] {
        xb.fill([n, 2], |_| xv)?;
        rb.fill([n, 2], |_| rv)?;
        producer.run(
            (&rb, &xb),
            [last.bind(&mut latest), cache.bind(&mut prefix)],
        )?;
        consumer.run([next.bind(&prefix)], [dst.bind(&mut result)])?;
        assert_eq!(latest.read()?, &[2. * xv + rv; 4][..2 * n]);
        let want: &[f32] = if n == 2 {
            &[-24.; 4]
        } else {
            &[-24., -24., -24., -24., -42., -42.]
        };
        assert_eq!(result.read()?, want);
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[cfg(tensil_metal)]
#[test]
fn owned_outputs_keep_workspace_precision() -> Result<(), Error> {
    use tensil::{Device, Input, Linear, Outputs, Tensor, WorkingPrecision};
    let device = Device::Metal;
    let slot = Input::new([32, 16])?;
    let mut weights = vec![0; 64 * 16];
    for row in weights.chunks_mut(16) {
        row[0] = 0x3f80;
    }
    let y = Tensor::input(&slot).project(&Linear::dense_bf16([64, 16], weights)?)?;
    let mut input = slot.reserve(device)?;
    input.fill([32, 16], |i| if i % 16 == 0 { 1.00390625 } else { 0. })?;
    for (precision, want) in [
        (WorkingPrecision::F32, 1.00390625),
        (WorkingPrecision::Bf16Inputs, 1.),
    ] {
        let mut outputs = Outputs::new();
        let out = outputs.request(&y);
        let mut result = out.reserve(device)?;
        let mut exec = outputs.prepare_in(device.workspace_with(precision)?)?;
        let before = ALLOCS.get();
        exec.run(&input, [out.bind(&mut result)])?;
        let values = result.read()?;
        assert_eq!(values.len(), 32 * 64);
        assert!(
            values.iter().all(|&x| x == want),
            "{precision}: {}",
            values[0]
        );
        assert_eq!(ALLOCS.get(), before);
    }
    Ok(())
}

fn reserved_guidance_inputs(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Input, Outputs, Tensor};
    let shape = [1, 4, 6, 10];
    let cond = Input::new(shape)?;
    let uncond = Input::new(shape)?;
    let (c, u) = (Tensor::input(&cond), Tensor::input(&uncond));
    let mut outputs = Outputs::new();
    let guided = outputs.request(&u.add(&(&c.sub(&u)? * 3.5))?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut a, mut b) = (cond.reserve(device)?, uncond.reserve(device)?);
    let mut out = guided.reserve(device)?;
    let mut unstamped = guided.reserve(device)?;
    let mut foreign = Input::new(shape)?.reserve(device)?;
    unstamped.fill(shape, |_| 2.)?;
    foreign.fill(shape, |_| 4.)?;
    a.fill(shape, |i| 3. * i as f32 - 2.)?;
    b.fill(shape, |i| i as f32 + 1.)?;
    let before = ALLOCS.get();
    for _ in 0..2 {
        plan.run(&mut ws, (&a, &b), [guided.bind(&mut out)])?;
        for (i, &v) in out.read()?.iter().enumerate() {
            assert_eq!(v, 8. * i as f32 - 9.5);
        }
        std::mem::swap(&mut a, &mut b);
    }
    out.fill(shape, |_| -77.)?;
    for wrong in [&a, &unstamped, &foreign] {
        assert!(plan
            .run(&mut ws, (&a, wrong), [guided.bind(&mut out)])
            .is_err());
        assert_eq!(out.read()?, &[-77.; 240]);
    }
    plan.run(
        &mut ws,
        (&a, uncond.bind(&foreign)),
        [guided.bind(&mut out)],
    )?;
    assert_eq!(out.read()?[0], -17.);
    plan.run(
        &mut ws,
        (cond.bind(&b), uncond.bind(&a)),
        [guided.bind(&mut out)],
    )?;
    assert_eq!(out.read()?[0], 8.5);
    plan.run(&mut ws, (&b, &a), [guided.bind(&mut out)])?;
    assert_eq!(out.read()?[0], -9.5);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_routes(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let n = Dim::dynamic(1..=2)?;
    let scores = Input::new((n, 4, 2))?;
    let labels = Input::<3, u32>::new(scores.dims())?;
    let x = Tensor::input(&scores);
    let ids = x.topk_indices(1, 2)?;
    assert!(x.argsort(0, false).is_err());
    assert!(x.sort(0, false).is_err());
    let asc = x.argsort(1, false)?;
    let mut outputs = Outputs::new();
    let routes = outputs.request(&ids);
    let selected = outputs.request(&Tensor::input(&labels).take_along(1, &ids)?);
    let ascending = outputs.request(&asc);
    let descending = outputs.request(&x.argsort(1, true)?);
    let sorted = outputs.request(&x.take_along(1, &asc)?);
    let falling = outputs.request(&x.sort(1, true)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut s, mut l) = (scores.reserve(device)?, labels.reserve(device)?);
    let (mut i, mut y) = (routes.reserve(device)?, selected.reserve(device)?);
    let (mut a, mut d) = (ascending.reserve(device)?, descending.reserve(device)?);
    let (mut v, mut f) = (sorted.reserve(device)?, falling.reserve(device)?);
    let nans = [0x7fc01234, 0xffc0abcd].map(f32::from_bits);
    let values = [
        nans[0],
        -1.,
        nans[1],
        4.,
        f32::NAN,
        1.,
        2.,
        7.,
        0.,
        6.,
        -0.,
        6.,
        -1.,
        6.,
        1.,
        6.,
    ];
    let before = ALLOCS.get();
    for n in [2, 1] {
        s.fill([n, 4, 2], |j| values[j])?;
        l.fill([n, 4, 2], |j| u32::MAX - j as u32)?;
        plan.run(
            &mut ws,
            [scores.bind(&s), labels.bind(&l)],
            [
                routes.bind(&mut i),
                selected.bind(&mut y),
                ascending.bind(&mut a),
                descending.bind(&mut d),
                sorted.bind(&mut v),
                falling.bind(&mut f),
            ],
        )?;
        assert_eq!(i.shape(), Some([n, 2, 2]));
        assert_eq!(i.read()?, &[3, 3, 0, 1, 3, 0, 0, 1][..4 * n]);
        assert_eq!(a.shape(), Some([n, 4, 2]));
        assert_eq!(
            a.read()?,
            &[3, 0, 0, 2, 1, 1, 2, 3, 2, 0, 0, 1, 1, 2, 3, 3][..8 * n]
        );
        assert_eq!(
            d.read()?,
            &[3, 3, 0, 1, 1, 2, 2, 0, 3, 0, 0, 1, 1, 2, 2, 3][..8 * n]
        );
        let expected = [
            2.,
            -1.,
            nans[0],
            1.,
            nans[1],
            4.,
            f32::NAN,
            7.,
            -1.,
            6.,
            0.,
            6.,
            -0.,
            6.,
            1.,
            6.,
        ];
        assert!(v
            .read()?
            .iter()
            .map(|x| x.to_bits())
            .eq(expected[..8 * n].iter().map(|x| x.to_bits())));
        let expected = [
            2.,
            7.,
            nans[0],
            4.,
            nans[1],
            1.,
            f32::NAN,
            -1.,
            1.,
            6.,
            0.,
            6.,
            -0.,
            6.,
            -1.,
            6.,
        ];
        assert_eq!(f.shape(), Some([n, 4, 2]));
        assert!(f
            .read()?
            .iter()
            .map(|x| x.to_bits())
            .eq(expected[..8 * n].iter().map(|x| x.to_bits())));
        let offsets = [6, 7, 0, 3, 14, 9, 8, 11];
        assert_eq!(y.read()?, &offsets.map(|j| u32::MAX - j)[..4 * n]);
    }
    assert_eq!(ALLOCS.get(), before);

    let fewer = Tensor::input(&labels).narrow(1, 0, 3)?;
    let mut outputs = Outputs::new();
    let selected = outputs.request(&fewer.take_along(1, &ids)?);
    let plan = outputs.prepare(&mut ws)?;
    let mut out = selected.reserve(device)?;
    let run = |out: &mut _, ws: &mut _, s: &_| {
        plan.run(ws, [scores.bind(s), labels.bind(&l)], [selected.bind(out)])
    };
    assert_eq!(
        run(&mut out, &mut ws, &s),
        Err(Error::Invalid("row index out of bounds"))
    );
    assert_eq!(out.shape(), None);
    s.fill([1, 4, 2], |j| -(j as f32))?;
    run(&mut out, &mut ws, &s)?;
    assert_eq!(out.read()?, &l.read()?[..4]);
    Ok(())
}

fn shaped_scatter(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Scatter, Tensor};
    let n = Dim::dynamic(1..=2)?;
    let source = Input::new((n, 3, 2))?;
    let indices = Input::<3, u32>::new((n, 2, 2))?;
    let updates = Input::new((n, 2, 2))?;
    let x = Tensor::input(&source);
    let (ids, v) = (Tensor::input(&indices), Tensor::input(&updates));
    assert!(x.scatter(0, Scatter::Add, &ids, &v).is_err());
    assert!(x.scatter(2, Scatter::Add, &ids, &v).is_err());
    assert!(x.scatter(1, Scatter::Add, &ids, &x).is_err());
    let whole = Tensor::input(&Input::<3, u32>::new(source.dims())?);
    assert!(x.scatter(0, Scatter::Add, &whole, &x).is_err());
    let mut ws = device.workspace()?;
    let (mut s, mut i) = (source.reserve(device)?, indices.reserve(device)?);
    let mut u = updates.reserve(device)?;
    for (op, expected) in [
        (
            Scatter::Replace,
            [1., 3., 3., -1., 4., 6., -2., 8., 6., 10., 11., 0.25],
        ),
        (
            Scatter::Add,
            [1., 5., 3., 3., 9.5, 6., 5., 8., 15., 10., 11., 20.25],
        ),
        (
            Scatter::Product,
            [1., 6., 3., -4., 10., 6., -14., 8., 54., 10., 11., 24.],
        ),
        (
            Scatter::Minimum,
            [1., 2., 3., -1., 0.5, 6., -2., 8., 6., 10., 11., 0.25],
        ),
        (
            Scatter::Maximum,
            [1., 3., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
        ),
    ] {
        let mut outputs = Outputs::new();
        let scattered = outputs.request(&x.scatter(1, op, &ids, &v)?);
        let plan = outputs.prepare(&mut ws)?;
        let mut out = scattered.reserve(device)?;
        let before = ALLOCS.get();
        for n in [2, 1] {
            s.fill([n, 3, 2], |j| 1. + j as f32)?;
            i.fill([n, 2, 2], |j| [2, 1, 2, 0, 0, 2, 1, 2][j])?;
            u.fill([n, 2, 2], |j| [0.5, -1., 4., 3., -2., 8., 6., 0.25][j])?;
            plan.run(
                &mut ws,
                [source.bind(&s), indices.bind(&i), updates.bind(&u)],
                [scattered.bind(&mut out)],
            )?;
            assert_eq!(out.shape(), Some([n, 3, 2]));
            assert_eq!(out.read()?, &expected[..6 * n]);
        }
        assert_eq!(ALLOCS.get(), before);
        i.fill([1, 2, 2], |j| [2, 1, 3, 0][j])?;
        assert_eq!(
            plan.run(
                &mut ws,
                [source.bind(&s), indices.bind(&i), updates.bind(&u)],
                [scattered.bind(&mut out)],
            ),
            Err(Error::Invalid("row index out of bounds"))
        );
        assert_eq!(out.shape(), None);
    }

    let columns = Input::<3, u32>::new((n, 3, 1))?;
    let values = Input::new((n, 3, 1))?;
    let mut outputs = Outputs::new();
    let scattered = outputs.request(&x.scatter(
        2,
        Scatter::Replace,
        &Tensor::input(&columns),
        &Tensor::input(&values),
    )?);
    let plan = outputs.prepare(&mut ws)?;
    let (mut c, mut w) = (columns.reserve(device)?, values.reserve(device)?);
    let mut out = scattered.reserve(device)?;
    s.fill([1, 3, 2], |j| 1. + j as f32)?;
    c.fill([1, 3, 1], |j| [1, 0, 1][j])?;
    w.fill([1, 3, 1], |j| -1. - j as f32)?;
    plan.run(
        &mut ws,
        [source.bind(&s), columns.bind(&c), values.bind(&w)],
        [scattered.bind(&mut out)],
    )?;
    assert_eq!(out.shape(), Some([1, 3, 2]));
    assert_eq!(out.read()?, &[1., -1., -2., 4., 5., -3.]);

    assert!(x.slice_update(0, Scatter::Add, 0, 1, &x).is_err());
    assert!(x.slice_update(1, Scatter::Add, 2, -2, &x).is_err());
    assert!(x.slice_update(2, Scatter::Add, 0, 1, &v).is_err());
    for (axis, op, expected) in [
        (
            1,
            Scatter::Add,
            [-1., 10., 3., 4., 5.5, 5., 13., 8.25, 9., 10., 15., 15.],
        ),
        (
            1,
            Scatter::Replace,
            [-2., 8., 3., 4., 0.5, -1., 6., 0.25, 9., 10., 4., 3.],
        ),
    ] {
        let mut outputs = Outputs::new();
        let updated = outputs.request(&x.slice_update(axis, op, 2, -2, &v)?);
        let plan = outputs.prepare(&mut ws)?;
        let mut out = updated.reserve(device)?;
        let before = ALLOCS.get();
        for n in [2, 1] {
            s.fill([n, 3, 2], |j| 1. + j as f32)?;
            u.fill([n, 2, 2], |j| [0.5, -1., -2., 8., 4., 3., 6., 0.25][j])?;
            plan.run(
                &mut ws,
                [source.bind(&s), updates.bind(&u)],
                [updated.bind(&mut out)],
            )?;
            assert_eq!(out.shape(), Some([n, 3, 2]));
            assert_eq!(out.read()?, &expected[..6 * n]);
        }
        assert_eq!(ALLOCS.get(), before);
    }
    let mut outputs = Outputs::new();
    let updated =
        outputs.request(&x.slice_update(2, Scatter::Product, 1, 1, &Tensor::input(&values))?);
    let plan = outputs.prepare(&mut ws)?;
    let mut out = updated.reserve(device)?;
    s.fill([1, 3, 2], |j| 1. + j as f32)?;
    plan.run(
        &mut ws,
        [source.bind(&s), values.bind(&w)],
        [updated.bind(&mut out)],
    )?;
    assert_eq!(out.shape(), Some([1, 3, 2]));
    assert_eq!(out.read()?, &[1., -2., 3., -8., 5., -18.]);
    Ok(())
}

fn shaped_embedding(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Linear, MxFp4, NvFp4, Outputs, PackedInt, Tensor, NO_INDEX};
    let tokens = Dim::dynamic(1..=3)?;
    let input = Input::new([tokens])?;
    let ids = Tensor::input(&input);
    let mut ws = device.workspace()?;
    let mut src = input.reserve(device)?;
    let mut tables = vec![
        (
            Linear::dense_bf16([35, 3], (0..105).map(|i| 0x3f80 + i).collect())?,
            3,
        ),
        (
            Linear::dense([35, 3], (0..105).map(|i| 3. - i as f32).collect())?,
            3,
        ),
        (
            MxFp4::from_parts(
                [35, 32],
                (0..560).map(|i| i as u8).collect(),
                (0..35).map(|i| 125 + i % 5).collect(),
            )?
            .into(),
            32,
        ),
        (
            NvFp4::from_parts(
                [35, 32],
                (0..560).map(|i| i as u8).collect(),
                (0..70).map(|i| 40 + i % 13).collect(),
                0.5,
            )?
            .into(),
            32,
        ),
    ];
    for bits in 2u8..=8 {
        let stride = (9 * usize::from(bits)).div_ceil(8);
        tables.push((
            PackedInt::from_parts(
                [35, 9],
                bits,
                (0..35 * stride).map(|i| (73 * i + 19) as u8).collect(),
                (1..=35).map(|i| i as f32 / 32.).collect(),
            )?
            .into(),
            9,
        ));
    }
    for (table, width) in tables {
        let mut expected = vec![0.; 4 * width];
        table.gather_rows_into(&[34, 0, 34, 31], &mut expected)?;
        let mut outputs = Outputs::new();
        let rows = ids.embedding(&table)?;
        let (_, prefix) = rows.append_rows(Dim::dynamic(1..=6)?, &mut outputs)?;
        let output = outputs.request(&rows);
        let lookup = outputs.prepare(&mut ws)?;
        let (mut out, mut history) = (output.reserve(device)?, prefix.reserve(device)?);
        drop((rows, table));
        let before = ALLOCS.get();
        let mut step = |indices: &[u32], out: &mut _, history: &mut _| {
            src.fill([indices.len()], |i| indices[i])?;
            lookup.run(
                &mut ws,
                [input.bind(&src)],
                [output.bind(out), prefix.bind(history)],
            )
        };
        step(&[34, 0, 34], &mut out, &mut history)?;
        assert!(out
            .read()?
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        for invalid in [35, NO_INDEX] {
            assert_eq!(
                step(&[1, invalid], &mut out, &mut history),
                Err(Error::Invalid("row index out of bounds"))
            );
            assert_eq!(out.shape(), None);
            assert_eq!(history.shape(), Some([3, width]));
            assert_eq!(history.read()?, &expected[..3 * width]);
        }
        step(&[31], &mut out, &mut history)?;
        assert_eq!(out.shape(), Some([1, width]));
        assert_eq!(history.read()?, &expected);
        assert_eq!(ALLOCS.get(), before);
    }

    let input = Input::new((tokens, 2))?;
    let table = Linear::from_rows(vec![[-0., 4.], [3., 2.], [7., -6.]])?;
    let ids = [2, 0, 2, 1, 0, 1];
    let mut expected = [0.; 12];
    table.gather_rows_into(&ids, &mut expected)?;
    let mut outputs = Outputs::new();
    let rows = outputs.request(&Tensor::input(&input).embedding(&table)?);
    let plan = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    let (mut src, mut out) = (input.reserve(device)?, rows.reserve(device)?);
    let before = ALLOCS.get();
    for n in [3, 1] {
        src.fill([n, 2], |i| ids[i])?;
        plan.run(&mut ws, (&src,), [rows.bind(&mut out)])?;
        assert_eq!(out.shape(), Some([n, 2, 2]));
        assert!(out
            .read()?
            .iter()
            .map(|v| v.to_bits())
            .eq(expected[..4 * n].iter().map(|v| v.to_bits())));
    }
    src.fill([3, 2], |i| if i == 5 { 3 } else { ids[i] })?;
    assert_eq!(
        plan.run(&mut ws, (&src,), [rows.bind(&mut out)]),
        Err(Error::Invalid("row index out of bounds"))
    );
    assert_eq!(out.shape(), None);
    assert_eq!(ALLOCS.get(), before);

    let scores = Input::new((tokens, 3))?;
    let ids = Tensor::input(&scores).topk_indices(1, 1)?;
    let small = Linear::from_rows(vec![[1., 2., 3.], [4., 5., 6.]])?;
    let short = ids.embedding(&small)?.reshape((tokens, 3))?;
    let mut outputs = Outputs::new();
    let row = outputs.request(&short);
    let lookup = outputs.prepare(&mut ws)?;
    let mut src = scores.reserve(device)?;
    let mut result = row.reserve(device)?;
    src.fill([1, 3], |i| i as f32)?;
    assert_eq!(
        lookup.run(&mut ws, (&src,), [row.bind(&mut result)]),
        Err(Error::Invalid("row index out of bounds"))
    );
    assert_eq!(result.shape(), None);

    let mut outputs = Outputs::new();
    let wide = outputs.request(&ids.embedding(&table)?);
    let (_, prefix) = short.append_rows(Dim::dynamic(1..=2)?, &mut outputs)?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut out, mut history) = (wide.reserve(device)?, prefix.reserve(device)?);
    let before = ALLOCS.get();
    for winner in [1, 2, 0] {
        src.fill([1, 3], |i| if i == winner { 1. } else { 0. })?;
        let run = plan.run(
            &mut ws,
            (&src,),
            [wide.bind(&mut out), prefix.bind(&mut history)],
        );
        if winner == 2 {
            assert_eq!(run, Err(Error::Invalid("row index out of bounds")));
            assert_eq!(out.shape(), None);
            assert_eq!(history.shape(), Some([1, 3]));
            assert_eq!(history.read()?, &[4., 5., 6.]);
        } else {
            run?;
            assert_eq!(
                out.read()?,
                if winner == 1 { &[3., 2.] } else { &[-0., 4.] }
            );
        }
    }
    assert_eq!(history.read()?, &[4., 5., 6., 1., 2., 3.]);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_conv2d(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Conv2d, Dim, Input, Outputs, Tensor};
    let batch = Dim::dynamic(1..=2)?;
    let slot = Input::new((batch, 5, 6, 8))?;
    let x = Tensor::input(&slot)
        .permute([0, 2, 1, 3])?
        .narrow(3, 1, 6)?;
    let weights = Input::new([4, 3, 3, 2])?;
    let w = Tensor::input(&weights);
    let params = Conv2d {
        stride: [1, 2],
        padding: [[1, 1], [1, 1]],
        dilation: [2, 1],
        groups: 2,
    };
    assert!(x.conv2d(&w, Conv2d::default()).is_err());
    let mut outs = Outputs::new();
    let out = outs.request(&x.conv2d(&w, params)?);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut src, mut dst) = (slot.reserve(device)?, out.reserve(device)?);
    let mut filter = weights.reserve(device)?;
    let pixel = |i: usize| (i % 19) as i32 - 11;
    let tap = |i: usize| (i % 13) as i32 - 5;
    let mut expected = [[[[0i32; 4]; 3]; 4]; 2];
    for (b, image) in expected.iter_mut().enumerate() {
        for (o, plane) in image.iter_mut().enumerate() {
            for c in 0..3 {
                for h in 0..5 {
                    for x in 0..6 {
                        let v = pixel(((b * 5 + h) * 6 + o / 2 * 3 + c) * 8 + 1 + x);
                        for ky in 0..3 {
                            let y = h as isize + 1 - 2 * ky as isize;
                            if (0..3).contains(&y) {
                                let kx = (x + 1) % 2;
                                plane[y as usize][x.div_ceil(2)] +=
                                    v * tap(((o * 3 + c) * 3 + ky) * 2 + kx);
                            }
                        }
                    }
                }
            }
        }
    }
    let before = ALLOCS.get();
    for n in [2, 1] {
        filter.fill([4, 3, 3, 2], |i| (tap(i) * n as i32) as f32)?;
        src.fill([n, 5, 6, 8], |i| pixel(i) as f32)?;
        plan.run(
            &mut ws,
            [slot.bind(&src), weights.bind(&filter)],
            [out.bind(&mut dst)],
        )?;
        assert_eq!(dst.shape(), Some([n, 4, 3, 4]));
        let want = expected[..n].as_flattened().as_flattened().as_flattened();
        for (&v, &w) in dst.read()?.iter().zip(want) {
            assert_eq!(v.to_bits(), ((w * n as i32) as f32).to_bits());
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_pad(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Conv2d, Dim, Input, Outputs, Tensor};
    let slot = Input::new((Dim::dynamic(1..=2)?, 2, 3, 4))?;
    let x = Tensor::input(&slot);
    let weights = Input::new([1, 2, 3, 3])?;
    let stride = Conv2d {
        stride: [2, 2],
        ..Conv2d::default()
    };
    assert!(matches!(
        x.pad(4, 1, 1),
        Err(Error::Invalid("invalid pad axis"))
    ));
    assert!(matches!(
        x.pad(0, 0, 1),
        Err(Error::Invalid("pad needs a fixed axis"))
    ));
    let mut outs = Outputs::new();
    let padded = outs.request(&x.pad(3, 1, 2)?.pad(1, 0, 1)?);
    let down = x.pad(2, 0, 2)?.pad(3, 0, 1)?;
    let down = outs.request(&down.conv2d(&Tensor::input(&weights), stride)?);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut src, mut filter) = (slot.reserve(device)?, weights.reserve(device)?);
    let (mut a, mut b) = (padded.reserve(device)?, down.reserve(device)?);
    let pixel = |n: usize, c: usize, y: usize, x: isize| match usize::try_from(x) {
        Ok(x) if c < 2 && y < 3 && x < 4 => (((n * 2 + c) * 3 + y) * 4 + x) as i32 % 7 - 3,
        _ => 0,
    };
    let tap = |i: usize| i as i32 % 5 - 2;
    filter.fill([1, 2, 3, 3], |i| tap(i) as f32)?;
    let before = ALLOCS.get();
    for n in [2, 1] {
        src.fill([n, 2, 3, 4], |i| {
            pixel(i / 24, i / 12 % 2, i / 4 % 3, (i % 4) as isize) as f32
        })?;
        plan.run(
            &mut ws,
            [slot.bind(&src), weights.bind(&filter)],
            [padded.bind(&mut a), down.bind(&mut b)],
        )?;
        assert_eq!(a.shape(), Some([n, 3, 3, 7]));
        for (i, &v) in a.read()?.iter().enumerate() {
            let want = pixel(i / 63, i / 21 % 3, i / 7 % 3, (i % 7) as isize - 1);
            assert_eq!(v.to_bits(), (want as f32).to_bits());
        }
        assert_eq!(b.shape(), Some([n, 1, 2, 2]));
        for (i, &v) in b.read()?.iter().enumerate() {
            let want: i32 = (0..18)
                .map(|t| {
                    pixel(
                        i / 4,
                        t / 9,
                        i / 2 % 2 * 2 + t / 3 % 3,
                        (i % 2 * 2 + t % 3) as isize,
                    ) * tap(t)
                })
                .sum();
            assert_eq!(v, want as f32);
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_conv1d(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Conv1d, Dim, Input, Outputs, Tensor};
    let slot = Input::new((Dim::dynamic(1..=2)?, 2, 5))?;
    let weights = Input::new([4, 1, 3])?;
    let mut outs = Outputs::new();
    let y = outs.request(&Tensor::input(&slot).conv1d(
        &Tensor::input(&weights),
        Conv1d {
            stride: 3,
            padding: [1, 2],
            dilation: 2,
            groups: 2,
        },
    )?);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut src, mut filter) = (slot.reserve(device)?, weights.reserve(device)?);
    let mut dst = y.reserve(device)?;
    let sample = |b: usize, c: usize, i: usize| match i {
        0..5 => ((b * 2 + c) * 5 + i) as i32 % 7 - 3,
        _ => 0,
    };
    let tap = |o: usize, k: usize| (o * 3 + k) as i32 % 5 - 2;
    filter.fill([4, 1, 3], |i| tap(i / 3, i % 3) as f32)?;
    for n in [2, 1] {
        src.fill([n, 2, 5], |i| sample(i / 10, i / 5 % 2, i % 5) as f32)?;
        plan.run(
            &mut ws,
            [slot.bind(&src), weights.bind(&filter)],
            [y.bind(&mut dst)],
        )?;
        assert_eq!(dst.shape(), Some([n, 4, 2]));
        for (i, &v) in dst.read()?.iter().enumerate() {
            let (b, o) = (i / 8, i / 2 % 4);
            let want: i32 = (0..3)
                .map(|k| sample(b, o / 2, (i % 2 * 3 + k * 2).wrapping_sub(1)) * tap(o, k))
                .sum();
            assert_eq!(v, want as f32);
        }
    }
    Ok(())
}

fn shaped_resample(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Interpolation, Outputs, Pool2d, Tensor};
    let slot = Input::new((Dim::dynamic(1..=2)?, 2, 4, 3))?;
    let x = Tensor::input(&slot);
    assert!(x
        .interpolate(Interpolation::Bilinear, [usize::MAX, 6])
        .is_err());
    let mut outs = Outputs::new();
    let resized = outs.request(&x.interpolate(Interpolation::Bilinear, [2, 6])?);
    let taller = outs.request(&x.interpolate(Interpolation::Bilinear, [8, 3])?);
    let pooled = outs.request(&x.avg_pool2d(Pool2d {
        kernel: [2, 2],
        stride: [2, 1],
    })?);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let mut src = slot.reserve(device)?;
    let (mut big, mut small) = (resized.reserve(device)?, pooled.reserve(device)?);
    let mut tall = taller.reserve(device)?;
    let pixel = |i: usize| match i {
        2 => f32::NEG_INFINITY,
        _ => (i * 5 % 13) as f32 - 6.,
    };
    // Output `o` of a doubled axis: its first input, its second (before clamping to the last)
    // and the second's weight in quarters.
    let tap = |o: usize| match o {
        0 => (0, 1, 0.),
        _ => ((o - 1) / 2, o.div_ceil(2), [3., 1.][o % 2]),
    };
    let before = ALLOCS.get();
    for n in [2, 1] {
        src.fill([n, 2, 4, 3], pixel)?;
        plan.run(
            &mut ws,
            [slot.bind(&src)],
            [
                resized.bind(&mut big),
                taller.bind(&mut tall),
                pooled.bind(&mut small),
            ],
        )?;
        assert_eq!(big.shape(), Some([n, 2, 2, 6]));
        for (i, &v) in big.read()?.iter().enumerate() {
            let (plane, y, (left, right, t)) = (i / 12, i / 6 % 2, tap(i % 6));
            let row = |h: usize| {
                let at = |w: usize| pixel((plane * 4 + 2 * y + h) * 3 + w);
                (1. - t / 4.) * at(left) + t / 4. * at(right.min(2))
            };
            assert_eq!(v, 0.5 * row(0) + 0.5 * row(1));
        }
        assert_eq!(tall.shape(), Some([n, 2, 8, 3]));
        for (i, &v) in tall.read()?.iter().enumerate() {
            let (top, bottom, t) = tap(i / 3 % 8);
            let at = |h: usize| pixel((i / 24 * 4 + h) * 3 + i % 3);
            assert_eq!(v, (1. - t / 4.) * at(top) + t / 4. * at(bottom.min(3)));
        }
        assert_eq!(small.shape(), Some([n, 2, 2, 2]));
        for (i, &v) in small.read()?.iter().enumerate() {
            let sum: f32 = (0..4)
                .map(|k| pixel(i / 4 * 12 + (i / 2 % 2 * 2 + k / 2) * 3 + i % 2 + k % 2))
                .sum();
            assert_eq!(v, sum / 4.);
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_time_injection(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Input, Linear, Outputs, Tensor};
    let image = Input::new([2, 3, 4, 5])?;
    let time = Input::new([1, 1, 128])?;
    let weights = (0..3 * 128).map(|i| (i % 11) as f32 - 5.).collect();
    let bias = [1., -3., 7.];
    let t = Tensor::input(&time)
        .project(&Linear::dense([3, 128], weights)?)?
        .add(&Tensor::constant([3], &bias)?)?
        .reshape([1, 3, 1, 1])?;
    let y = &Tensor::input(&image) * 2.;
    let mut outs = Outputs::new();
    let out = outs.request(&y.add(&t)?);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut x, mut step) = (image.reserve(device)?, time.reserve(device)?);
    let mut dst = out.reserve(device)?;
    x.fill([2, 3, 4, 5], |i| i as f32 - 60.)?;
    let before = ALLOCS.get();
    for (offset, projected) in [(0, [-11., -157., 129.]), (5, [-64., 6., 79.])] {
        step.fill([1, 1, 128], |i| ((i + offset) % 17) as f32 - 8.)?;
        plan.run(
            &mut ws,
            [image.bind(&x), time.bind(&step)],
            [out.bind(&mut dst)],
        )?;
        assert_eq!(dst.shape(), Some([2, 3, 4, 5]));
        let got = dst.read()?;
        assert_eq!(got.len(), 120);
        for (i, &v) in got.iter().enumerate() {
            assert_eq!(v, 2. * (i as f32 - 60.) + projected[i / 20 % 3]);
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_skip_conv(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Conv2d, Dim, Input, Outputs, Tensor};
    let batch = Dim::dynamic(1..=2)?;
    let x = Input::new((batch, 2, 2, 3))?;
    let skip = Input::new((batch, 1, 2, 3))?;
    let up = &Tensor::input(&x) * 2.;
    let joined = Tensor::concat(&[&up, &Tensor::input(&skip)], 1)?;
    let weights: [_; 54] = std::array::from_fn(|i| (i * 7 % 17) as f32 - 8.);
    let y = joined.conv2d(
        &Tensor::constant([2, 3, 3, 3], &weights)?,
        Conv2d {
            padding: [[1, 1], [1, 1]],
            ..Conv2d::default()
        },
    )?;
    let shortcut = Tensor::constant([2, 3, 1, 1], &[1., -2., 3., -4., 2., 1.])?;
    let mut outs = Outputs::new();
    let out = outs.request(&y.add(&joined.conv2d(&shortcut, Conv2d::default())?)?);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut src, mut saved) = (x.reserve(device)?, skip.reserve(device)?);
    let mut dst = out.reserve(device)?;
    let want = [
        -204., -90., 214., 30., -14., 277., -2., -82., -208., 54., 46., -17., -52., 100., -217.,
        80., 142., -224., -112., 18., 89., 114., -30., -96., -135., -140., 280., 40., -62., 318.,
        79., -63., -266., 42., -44., 36.,
    ];
    let before = ALLOCS.get();
    for (n, expected) in [(2, &want[..24]), (1, &want[24..])] {
        src.fill([n, 2, 2, 3], |i| ((i * 7 + n) % 19) as f32 - 9.)?;
        saved.fill([n, 1, 2, 3], |i| ((i * 5 + 3 * n) % 13) as f32 - 6.)?;
        plan.run(
            &mut ws,
            [x.bind(&src), skip.bind(&saved)],
            [out.bind(&mut dst)],
        )?;
        assert_eq!(dst.shape(), Some([n, 2, 2, 3]));
        assert_eq!(dst.read()?, expected);
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_guidance(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Input, Outputs, Tensor};
    let shape = [1, 4, 2, 3];
    let latent = Input::new(shape)?;
    let sample = Input::new(shape)?;
    let history = [Input::new(shape)?, Input::new(shape)?, Input::new(shape)?];
    let mix = Input::new([4])?;
    let scale = Input::new([2])?;
    let x = Tensor::input(&latent);
    let offsets: [_; 48] = std::array::from_fn(|i| if i < 24 { -3. } else { i as f32 - 22. });
    let predictions =
        Tensor::concat(&[&x, &x], 0)?.add(&Tensor::constant([2, 4, 2, 3], &offsets)?)?;
    let u = predictions.narrow(0, 0, 1)?;
    let c = predictions.narrow(0, 1, 1)?;
    let guided = u.add(&(&c.sub(&u)? * 3.5))?;
    let pair = |slot: &Input<1>, i| Tensor::input(slot).narrow(0, i, 1);
    let mut noise = guided.mul(&pair(&mix, 0)?)?;
    for (i, slot) in history.iter().enumerate() {
        noise = noise.add(&Tensor::input(slot).mul(&pair(&mix, i + 1)?)?)?;
    }
    let next = Tensor::input(&sample)
        .mul(&pair(&scale, 0)?)?
        .sub(&noise.mul(&pair(&scale, 1)?)?)?;
    let mut outs = Outputs::new();
    let [u, c, g, y] = [u, c, guided, next].map(|v| outs.request(&v));
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut x, mut base) = (latent.reserve(device)?, sample.reserve(device)?);
    let [mut h1, mut h2, mut h3] = [
        history[0].reserve(device)?,
        history[1].reserve(device)?,
        history[2].reserve(device)?,
    ];
    let (mut m, mut s) = (mix.reserve(device)?, scale.reserve(device)?);
    let (mut ub, mut cb) = (u.reserve(device)?, c.reserve(device)?);
    let (mut gb, mut dst) = (g.reserve(device)?, y.reserve(device)?);
    let before = ALLOCS.get();
    for t in [1., -2., 1.] {
        x.fill(shape, |i| i as f32 - 7. * t)?;
        base.fill(shape, |i| 3. * t - i as f32)?;
        h1.fill(shape, |i| i as f32 + t)?;
        h2.fill(shape, |i| 2. * i as f32 - t)?;
        h3.fill(shape, |i| 4. * t - i as f32)?;
        m.fill([4], |i| t * [2., -1.5, 0.75, -0.25][i])?;
        s.fill([2], |i| t * [1.25, 0.5][i])?;
        plan.run(
            &mut ws,
            (&x, &base, &h1, &h2, &h3, &m, &s),
            [
                u.bind(&mut ub),
                c.bind(&mut cb),
                g.bind(&mut gb),
                y.bind(&mut dst),
            ],
        )?;
        for buf in [&ub, &cb, &gb, &dst] {
            assert_eq!(buf.shape(), Some(shape));
        }
        let (u, c, g, y) = (ub.read()?, cb.read()?, gb.read()?, dst.read()?);
        for i in 0..24 {
            let j = i as f32;
            let p = j - 7. * t;
            assert_eq!((u[i], c[i], g[i]), (p - 3., p + j + 2., p + 3.5 * j + 14.5));
            let noise = t * (9.25 * j + 29. - 17.25 * t);
            assert_eq!(y[i], t * (1.25 * (3. * t - j) - 0.5 * noise));
        }
    }
    assert_eq!(ALLOCS.get(), before);

    let reserve = || -> Result<_, Error> {
        Ok([
            u.reserve(device)?,
            c.reserve(device)?,
            g.reserve(device)?,
            y.reserve(device)?,
        ])
    };
    let mut steps = [reserve()?, reserve()?, reserve()?, reserve()?];
    let mut zero = history[0].reserve(device)?;
    zero.fill(shape, |_| 0.)?;
    let before = ALLOCS.get();
    for i in 0..steps.len() {
        let (done, rest) = steps.split_at_mut(i);
        let prev = done.last().map_or(&x, |last| &last[3]);
        let old = |n| done.iter().rev().nth(n).map_or(&zero, |step| &step[2]);
        let [ub, cb, gb, dst] = &mut rest[0];
        plan.run(
            &mut ws,
            (
                latent.bind(prev),
                sample.bind(if i == 1 { &x } else { prev }),
                history[0].bind(old(0)),
                history[1].bind(old(1)),
                history[2].bind(old(2)),
                &m,
                &s,
            ),
            [u.bind(ub), c.bind(cb), g.bind(gb), y.bind(dst)],
        )?;
    }
    let mut values: [_; 24] = std::array::from_fn(|i| i as f32 - 7.);
    let mut prior = [[0.; 3]; 24];
    for (step, [ub, cb, gb, dst]) in steps.iter_mut().enumerate() {
        let (u, c, g, y) = (ub.read()?, cb.read()?, gb.read()?, dst.read()?);
        for (i, p) in values.iter_mut().enumerate() {
            let j = i as f32;
            let guided = *p + 3.5 * j + 14.5;
            let [a, b, d] = prior[i];
            let noise = 2. * guided - 1.5 * a + 0.75 * b - 0.25 * d;
            let sample = if step == 1 { j - 7. } else { *p };
            assert_eq!((u[i], c[i], g[i]), (*p - 3., *p + j + 2., guided));
            *p = 1.25 * sample - 0.5 * noise;
            assert_eq!(y[i], *p);
            prior[i] = [guided, a, b];
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_upsample_conv(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Conv2d, Dim, Input, Outputs, Tensor};
    let batch = Dim::dynamic(1..=2)?;
    let slot = Input::new((batch, 2, 3, 5))?;
    let weights = Input::new([3, 2, 3, 3])?;
    let x = Tensor::input(&slot);
    let up = x
        .reshape((batch, 2, 3, 1, 5, 1))?
        .broadcast_to((batch, 2, 3, 2, 5, 2))?
        .reshape((batch, 2, 6, 10))?;
    let mut outs = Outputs::new();
    let resized = outs.request(&up);
    let repeated = outs.request(&x.repeat_interleave([1, 1, 2, 2])?);
    let out = outs.request(&up.conv2d(
        &Tensor::input(&weights),
        Conv2d {
            padding: [[1, 1], [1, 1]],
            ..Conv2d::default()
        },
    )?);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut src, mut filter) = (slot.reserve(device)?, weights.reserve(device)?);
    let (mut big, mut dst) = (resized.reserve(device)?, out.reserve(device)?);
    let mut pixels = repeated.reserve(device)?;
    let tap = |i: usize| (i % 13) as i32 - 6;
    filter.fill([3, 2, 3, 3], |i| tap(i) as f32)?;
    let before = ALLOCS.get();
    for n in [2, 1] {
        let pixel = |i: usize| ((i + n) % 23) as i32 - 11;
        let at = |plane: usize, y: usize, x: usize| pixel((plane * 3 + y / 2) * 5 + x / 2);
        src.fill([n, 2, 3, 5], |i| pixel(i) as f32)?;
        plan.run(
            &mut ws,
            [slot.bind(&src), weights.bind(&filter)],
            [
                resized.bind(&mut big),
                repeated.bind(&mut pixels),
                out.bind(&mut dst),
            ],
        )?;
        assert_eq!(big.shape(), Some([n, 2, 6, 10]));
        assert_eq!(pixels.shape(), big.shape());
        assert_eq!(pixels.read()?, big.read()?);
        for (i, &v) in big.read()?.iter().enumerate() {
            assert_eq!(v, at(i / 60, i / 10 % 6, i % 10) as f32);
        }
        assert_eq!(dst.shape(), Some([n, 3, 6, 10]));
        for (i, &v) in dst.read()?.iter().enumerate() {
            let (b, o, y, x) = (i / 180, i / 60 % 3, i / 10 % 6, i % 10);
            let mut sum = 0;
            for c in 0..2 {
                for ky in 0..3 {
                    for kx in 0..3 {
                        if (1..=6).contains(&(y + ky)) && (1..=10).contains(&(x + kx)) {
                            let w = tap(((o * 2 + c) * 3 + ky) * 3 + kx);
                            sum += w * at(b * 2 + c, y + ky - 1, x + kx - 1);
                        }
                    }
                }
            }
            assert_eq!(v, sum as f32);
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_conv2d_sides(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Conv2d, Dim, Input, Outputs, Tensor};
    let slot = Input::new((Dim::dynamic(1..=2)?, 2, 3, 4))?;
    let x = Tensor::input(&slot);
    let weights = Input::new([1, 2, 3, 3])?;
    let w = Tensor::input(&weights);
    let mut outs = Outputs::new();
    let after = outs.request(&x.conv2d(
        &w,
        Conv2d {
            stride: [2, 2],
            padding: [[0, 2], [0, 1]],
            ..Conv2d::default()
        },
    )?);
    let before = outs.request(&x.conv2d(
        &w,
        Conv2d {
            padding: [[1, 0], [2, 0]],
            ..Conv2d::default()
        },
    )?);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut src, mut filter) = (slot.reserve(device)?, weights.reserve(device)?);
    let (mut a, mut b) = (after.reserve(device)?, before.reserve(device)?);
    let pixel = |n: usize, c: usize, y: isize, x: isize| {
        if (0..3).contains(&y) && (0..4).contains(&x) {
            (((n * 2 + c) * 3 + y as usize) * 4 + x as usize) as i32 % 7 - 3
        } else {
            0
        }
    };
    let tap = |i: usize| i as i32 % 5 - 2;
    let conv = |n: usize, top: isize, left: isize| -> i32 {
        (0..18)
            .map(|t| {
                pixel(
                    n,
                    t / 9,
                    top + (t / 3 % 3) as isize,
                    left + (t % 3) as isize,
                ) * tap(t)
            })
            .sum()
    };
    filter.fill([1, 2, 3, 3], |i| tap(i) as f32)?;
    let allocs = ALLOCS.get();
    for n in [2, 1] {
        src.fill([n, 2, 3, 4], |i| {
            pixel(i / 24, i / 12 % 2, (i / 4 % 3) as isize, (i % 4) as isize) as f32
        })?;
        plan.run(
            &mut ws,
            [slot.bind(&src), weights.bind(&filter)],
            [after.bind(&mut a), before.bind(&mut b)],
        )?;
        assert_eq!(a.shape(), Some([n, 1, 2, 2]));
        for (i, &v) in a.read()?.iter().enumerate() {
            assert_eq!(
                v,
                conv(i / 4, (i / 2 % 2 * 2) as isize, (i % 2 * 2) as isize) as f32
            );
        }
        assert_eq!(b.shape(), Some([n, 1, 2, 4]));
        for (i, &v) in b.read()?.iter().enumerate() {
            assert_eq!(
                v,
                conv(i / 8, (i / 4 % 2) as isize - 1, (i % 4) as isize - 2) as f32
            );
        }
    }
    assert_eq!(ALLOCS.get(), allocs);
    Ok(())
}

fn shaped_layer_norm(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let slot = Input::new((Dim::dynamic(1..=3)?, 3))?;
    let t = Tensor::input(&slot);
    assert!(t.layer_norm(2, 0.0625).is_err());
    for eps in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(t.layer_norm(0, eps).is_err());
    }
    let mut outs = Outputs::new();
    let out = outs.request(&t.layer_norm(0, 0.0625)?);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut x, mut y) = (slot.reserve(device)?, out.reserve(device)?);
    let values = [[100000., -4., 7.], [100000.25, 3., 7.], [100001., -1., 7.]];
    let before = ALLOCS.get();
    for n in [3, 1, 2] {
        x.fill([n, 3], |i| values[i / 3][i % 3])?;
        plan.run(&mut ws, &x, [out.bind(&mut y)])?;
        assert_eq!(y.shape(), Some([n, 3]));
        let result = y.read()?;
        for j in 0..3 {
            let col = values[..n].iter().map(|row| f64::from(row[j]));
            let mean = col.clone().sum::<f64>() / n as f64;
            let var = col.clone().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
            for (i, v) in col.enumerate() {
                let expected = (v - mean) / (var + 0.0625).sqrt();
                assert!((f64::from(result[3 * i + j]) - expected).abs() < 2e-6);
            }
        }
    }
    assert!(plan.run(&mut ws, &y, [out.bind(&mut x)]).is_err());
    assert_eq!(x.read()?, values[..2].as_flattened());
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_group_norm(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let batch = Dim::dynamic(1..=2)?;
    let slot = Input::new((batch, 64, 2, 3))?;
    let gain: [f32; 64] = std::array::from_fn(|c| 0.75 + c as f32 / 128.);
    let bias: [f32; 64] = std::array::from_fn(|c| (c as f32 - 32.) / 64.);
    let channel = |v: &[f32]| Tensor::constant([64], v)?.reshape([64, 1, 1]);
    let norm = Tensor::input(&slot)
        .reshape((batch, 32, 12))?
        .layer_norm(2, 0.0625)?
        .reshape((batch, 64, 2, 3))?;
    let mut outs = Outputs::new();
    let raw = outs.request(&norm);
    let affine = outs.request(&norm.mul(&channel(&gain)?)?.add(&channel(&bias)?)?);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let mut x = slot.reserve(device)?;
    let (mut y, mut z) = (raw.reserve(device)?, affine.reserve(device)?);
    let before = ALLOCS.get();
    for n in [2, 1] {
        let value = |i: usize| match i / 12 {
            0 => 0.,
            1 => 3.,
            _ => ((i * 17 + n) % 79) as f64 / 16. - 2.,
        };
        let shape = [n, 64, 2, 3];
        x.fill(shape, |i| value(i) as f32)?;
        plan.run(&mut ws, &x, [raw.bind(&mut y), affine.bind(&mut z)])?;
        assert_eq!(y.shape(), Some(shape));
        assert_eq!(z.shape(), Some(shape));
        let (plain, scaled) = (y.read()?, z.read()?);
        for g in 0..n * 32 {
            let group = (g * 12..g * 12 + 12).map(value);
            let mean = group.clone().sum::<f64>() / 12.;
            let var = group.clone().map(|v| (v - mean).powi(2)).sum::<f64>() / 12.;
            for (j, v) in group.enumerate() {
                let i = g * 12 + j;
                let c = i / 6 % 64;
                let expected = (v - mean) / (var + 0.0625).sqrt();
                assert!((f64::from(plain[i]) - expected).abs() < 2e-6);
                let expected = expected * f64::from(gain[c]) + f64::from(bias[c]);
                assert!((f64::from(scaled[i]) - expected).abs() < 2e-6);
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_projected_geglu(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Linear, Outputs, Tensor};
    let slot = Input::new((Dim::dynamic(1..=2)?, 2, 3))?;
    let x = Tensor::input(&slot);
    let linear = |t: &Tensor<3>, n: usize, k: usize, s: usize, b: usize| {
        let w = (0..n * k)
            .map(|i| ((i * s % 31) as f32 - 15.) / 27.)
            .collect();
        let bias: Vec<_> = (0..n).map(|i| ((i * b % 17) as f32 - 8.) / 19.).collect();
        t.project(&Linear::dense([n, k], w)?)?
            .add(&Tensor::constant([n], &bias)?)
    };
    let projected = linear(&x, 24, 3, 7, 5)?;
    let value = projected.narrow(2, 0, 12)?;
    let gate = projected.narrow(2, 12, 12)?;
    let y = linear(&value.mul(&gate.gelu())?, 3, 12, 11, 3)?.add(&x)?;
    let mut outs = Outputs::new();
    let out = outs.request(&y);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut src, mut dst) = (slot.reserve(device)?, out.reserve(device)?);
    // Both projections and gate * erfc(-gate / sqrt(2)) / 2 evaluated in FP64 on the FP32 operands.
    let want = [
        -0.4702442026,
        0.7376629761,
        -0.3394442471,
        0.3929492473,
        -0.7963757080,
        0.2219911940,
        -1.3684016060,
        0.2939120836,
        -0.9645332187,
        -0.3799100335,
        0.7854586374,
        -0.2707973992,
        -1.1500045662,
        0.3956048814,
        -0.8265128955,
        -0.0159455596,
        -1.4146717069,
        -0.5082846778,
    ];
    let before = ALLOCS.get();
    for (n, expected) in [(2, &want[..12]), (1, &want[12..])] {
        let shape = [n, 2, 3];
        src.fill(shape, |i| (((i * 13 + n * 7) % 29) as f32 - 14.) / 13.)?;
        plan.run(&mut ws, &src, [out.bind(&mut dst)])?;
        assert_eq!(dst.shape(), Some(shape));
        let got = dst.read()?;
        assert_eq!(got.len(), expected.len());
        for (&a, &b) in got.iter().zip(expected) {
            assert!((f64::from(a) - b).abs() < 2e-6);
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_geglu(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let slot = Input::new((Dim::dynamic(1..=6)?, 4))?;
    let projected = Tensor::input(&slot);
    let value = projected.narrow(1, 0, 2)?;
    let gate = projected.narrow(1, 2, 2)?;
    let mut outputs = Outputs::new();
    let gated = outputs.request(&value.mul(&gate.gelu())?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut x, mut y) = (slot.reserve(device)?, gated.reserve(device)?);
    let input = [
        [1., -2., 2.7, -2.7],
        [3., -4., -0.75, 0.75],
        [1., 1., -6., -8.],
        [1., 1., -0., 0.],
        [1., 1., 20., f32::INFINITY],
        [1., 1., f32::NEG_INFINITY, f32::NAN],
    ];
    // value * gate * erfc(-gate / sqrt(2)) / 2, evaluated in FP64.
    let want = [
        2.69063921959,
        0.01872165618,
        -0.50991154285,
        -2.32011794287,
        -5.91952587023e-9,
        -4.97676845942e-15,
        -0.,
        0.,
        20.,
        f64::INFINITY,
        f64::NAN,
        f64::NAN,
    ];
    let before = ALLOCS.get();
    for n in [6, 1] {
        x.fill([n, 4], |i| input[i / 4][i % 4])?;
        plan.run(&mut ws, [slot.bind(&x)], [gated.bind(&mut y)])?;
        assert_eq!(y.shape(), Some([n, 2]));
        for (&got, expected) in y.read()?.iter().zip(want) {
            if expected.is_nan() {
                assert!(got.is_nan());
            } else if expected == 0. || expected.is_infinite() {
                assert_eq!(got.to_bits(), (expected as f32).to_bits());
            } else {
                let tolerance = if expected.abs() < 1e-8 {
                    0.012 * expected.abs()
                } else {
                    4e-7 + 4e-7 * expected.abs()
                };
                assert!(
                    (f64::from(got) - expected).abs() <= tolerance,
                    "{got} vs {expected}"
                );
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_gate(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let n = Dim::dynamic(1..=6)?;
    let slot = Input::new((n, 4))?;
    let pairs = Tensor::input(&slot).reshape((n, 2, 2))?;
    let gate = pairs.narrow(2, 0, 1)?.clamp(f32::NEG_INFINITY, 7.)?;
    let up = pairs.narrow(2, 1, 1)?.clamp(-7., 7.)?;
    let glu = (&gate * &(&gate * 1.702).sigmoid())?;
    let hidden = (&glu * &(&up + &Tensor::constant([], &[1.])?)?)?.reshape((n, 2))?;
    assert!(gate.clamp(2., 2.).is_ok());
    assert!(gate.clamp(1., -1.).is_err());
    assert!(gate.clamp(f32::NAN, 1.).is_err());
    assert!(gate.clamp(0., f32::NAN).is_err());
    let mut outputs = Outputs::new();
    let out = outputs.request(&hidden);
    let nonnegative = outputs.request(&gate.clamp(0., 6.)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut x, mut y) = (slot.reserve(device)?, out.reserve(device)?);
    let mut clipped = nonnegative.reserve(device)?;
    let values = [
        [9., -12.],
        [-14., -8.],
        [-0., 2.],
        [-2., -1.],
        [7., f32::INFINITY],
        [f32::from_bits(7f32.to_bits() + 1), f32::NEG_INFINITY],
        [f32::NAN, -0.25],
        [1., f32::NAN],
        [f32::NEG_INFINITY, 1.],
        [f32::INFINITY, 4.],
        [-60., 0.],
        [0.5, -0.25],
    ];
    let before = ALLOCS.get();
    for rows in [1, 6, 2] {
        x.fill([rows, 4], |i| values.as_flattened()[i])?;
        plan.run(
            &mut ws,
            &x,
            [out.bind(&mut y), nonnegative.bind(&mut clipped)],
        )?;
        assert_eq!(y.shape(), Some([rows, 2]));
        if rows >= 2 {
            assert_eq!(clipped.read()?[2].to_bits(), 0f32.to_bits());
        }
        for (&actual, [g, u]) in y.read()?.iter().zip(values) {
            let g = f64::from(g).clamp(f64::NEG_INFINITY, 7.);
            let sigmoid = (1. / (1. + (-1.702 * g).exp())) as f32;
            let expected = g * f64::from(sigmoid) * (f64::from(u).clamp(-7., 7.) + 1.);
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else if expected == 0. {
                assert_eq!(actual.to_bits(), (expected as f32).to_bits());
            } else {
                assert!((f64::from(actual) - expected).abs() < expected.abs() * 2e-6);
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_pointwise(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Binary, Dim, Input, Outputs, Tensor, Unary};
    let n = Dim::dynamic(1..=4)?;
    let slot = Input::new((n, 2))?;
    let pairs = Tensor::input(&slot);
    let (x, y) = (pairs.narrow(1, 0, 1)?, pairs.narrow(1, 1, 1)?);
    type Near = fn(f64, f64) -> f64;
    type Same = fn(f32, f32) -> f32;
    let approx: [(Tensor<2>, Near); 9] = [
        (x.tanh(), |x, _| x.tanh()),
        (x.log(), |x, _| x.ln()),
        (x.rsqrt(), |x, _| 1. / x.sqrt()),
        (x.unary(Unary::GeluTanh), |x, _| {
            0.5 * x * (1. + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh())
        }),
        (x.unary(Unary::GeluQuick), |x, _| {
            x / (1. + (-1.702 * x).exp())
        }),
        (x.pow(&y)?, |x, y| x.powf(y)),
        (x.binary(Binary::LogAddExp, &y)?, |x, y| {
            x.max(y) + (-(x - y).abs()).exp().ln_1p()
        }),
        (x.erf(), |x, _| {
            let erf: f64 = match x.abs() {
                0. => 0.,
                0.25 => 0.2763263901682369,
                0.5 => 0.5204998778130465,
                1. => 0.8427007929497149,
                2. => 0.9953222650189527,
                3. => 0.9999779095030014,
                _ => 1.,
            };
            erf.copysign(x)
        }),
        ((&x / &y)?.reciprocal(), |x, y| y / x),
    ];
    let exact: [(Tensor<2>, Same); 12] = [
        (x.relu(), |x, _| if x < 0. { 0. } else { x }),
        (x.neg(), |x, _| -x),
        (x.square(), |x, _| x * x),
        (x.div(&y)?, |x, y| x / y),
        (x.maximum(&y)?, |x, y| if x > y { x } else { y }),
        (x.minimum(&y)?, |x, y| if x < y { x } else { y }),
        (&x + 1.5, |x, _| x + 1.5),
        (1.5 + &x, |x, _| 1.5 + x),
        (&x - 0.25, |x, _| x - 0.25),
        (1. - &x, |x, _| 1. - x),
        (&x / 3., |x, _| x / 3.),
        (3. * &x, |x, _| 3. * x),
    ];
    let three = Tensor::constant([3], &[1.; 3])?;
    for (op, name) in [
        (Binary::Div, "div"),
        (Binary::Pow, "pow"),
        (Binary::Maximum, "maximum"),
        (Binary::Minimum, "minimum"),
    ] {
        assert!(matches!(
            pairs.binary(op, &three),
            Err(Error::Shape { op, axis: 1, .. }) if op == name
        ));
    }
    let mut outputs = Outputs::new();
    let approx = approx.map(|(t, f)| (outputs.request(&t), f));
    let exact = exact.map(|(t, f)| (outputs.request(&t), f));
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut input = slot.reserve(device)?;
    let mut near = approx
        .iter()
        .map(|(o, _)| o.reserve(device))
        .collect::<Result<Vec<_>, _>>()?;
    let mut same = exact
        .iter()
        .map(|(o, _)| o.reserve(device))
        .collect::<Result<Vec<_>, _>>()?;
    let values = [[0.5f32, 3.], [2., -1.5], [0.25, 0.5], [3., 2.]];
    let signed = [[-0f32, 2.], [-3., -3.], [f32::INFINITY, 1.], [1., 0.]];
    let before = ALLOCS.get();
    for (rows, table) in [(4, values), (2, values), (4, signed)] {
        input.fill([rows, 2], |i| table.as_flattened()[i])?;
        let bound = approx.iter().zip(&mut near).map(|((o, _), b)| o.bind(b));
        let bound = bound.chain(exact.iter().zip(&mut same).map(|((o, _), b)| o.bind(b)));
        let mut bound = bound;
        let bound: [_; 21] = std::array::from_fn(|_| bound.next().unwrap());
        plan.run(&mut ws, &input, bound)?;
        for ((_, f), out) in exact.iter().zip(&mut same) {
            assert_eq!(out.shape(), Some([rows, 1]));
            for (&got, [x, y]) in out.read()?.iter().zip(table) {
                assert_eq!(got.to_bits(), f(x, y).to_bits());
            }
        }
        for ((_, f), out) in approx.iter().zip(&mut near) {
            for (&got, [x, y]) in out.read()?.iter().zip(table) {
                let want = f(x.into(), y.into());
                if want.is_nan() {
                    assert!(got.is_nan());
                } else if want == 0. || want.is_infinite() {
                    assert_eq!(got.to_bits(), (want as f32).to_bits());
                } else {
                    assert!((f64::from(got) - want).abs() <= 1e-6 + 1e-5 * want.abs());
                }
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_masks(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Comparison, Dim, Input, Logical, Outputs, Tensor};
    let n = Dim::dynamic(1..=6)?;
    let (slot, marks) = (Input::new((n, 2))?, Input::<2, u8>::new((n, 1))?);
    let (pairs, marked) = (Tensor::input(&slot), Tensor::input(&marks));
    let (x, y) = (pairs.narrow(1, 0, 1)?, pairs.narrow(1, 1, 1)?);
    type Holds = fn(f32, f32) -> bool;
    let compared: [(Comparison, Holds); 6] = [
        (Comparison::Equal, |x, y| x == y),
        (Comparison::NotEqual, |x, y| x != y),
        (Comparison::Less, |x, y| x < y),
        (Comparison::LessEqual, |x, y| x <= y),
        (Comparison::Greater, |x, y| x > y),
        (Comparison::GreaterEqual, |x, y| x >= y),
    ];
    let three = Tensor::constant([3], &[1.; 3])?;
    assert!(matches!(
        pairs.compare(Comparison::Less, &three),
        Err(Error::Shape {
            op: "compare",
            axis: 1,
            ..
        })
    ));
    let less = x.compare(Comparison::Less, &y)?;
    assert!(matches!(
        less.select(&pairs, &y),
        Err(Error::Shape {
            op: "broadcast",
            axis: 1,
            ..
        })
    ));
    let differ = x.compare(Comparison::NotEqual, &y)?;
    type Joined = fn(bool, bool) -> bool;
    let logic: [(Tensor<2, u8>, Joined); 4] = [
        (marked.logical(Logical::And, &differ)?, |m, d| m && d),
        (marked.logical(Logical::Or, &differ)?, |m, d| m || d),
        (marked.logical(Logical::Xor, &differ)?, |m, d| m != d),
        (marked.logical_not(), |m, _| !m),
    ];
    let low = pairs.compare(Comparison::Less, &Tensor::constant([2], &[2.; 2])?)?;
    assert!(matches!(
        low.logical(Logical::And, &Tensor::constant([3], &[1; 3])?),
        Err(Error::Shape {
            op: "logical",
            axis: 1,
            ..
        })
    ));
    let second = low.logical(Logical::And, &Tensor::constant([2], &[0, 7])?)?;
    let floor = Tensor::constant([], &[f32::NEG_INFINITY])?;
    let (xi, yi) = (x.cast::<u32>(), y.cast::<u32>());
    type Chosen = fn(f32, f32) -> f32;
    let floats: [(Tensor<2>, Chosen); 5] = [
        (less.select(&x, &y)?, |x, y| if x < y { x } else { y }),
        (less.select(&x, &floor)?, |x, y| {
            if x < y {
                x
            } else {
                f32::NEG_INFINITY
            }
        }),
        (less.cast(), |x, y| f32::from(x < y)),
        (xi.cast(), |x, _| x as u32 as f32),
        (y.cast::<i32>().cast(), |_, y| y as i32 as f32),
    ];
    let mut outputs = Outputs::new();
    let masks = compared.map(|(op, f)| x.compare(op, &y).map(|m| (outputs.request(&m), f)));
    let masks = masks.into_iter().collect::<Result<Vec<_>, _>>()?;
    let floats = floats.map(|(t, f)| (outputs.request(&t), f));
    let ints = outputs.request(&less.select(&xi, &yi)?);
    let picked = outputs.request(&marked.select(&x, &y)?);
    let narrowed = outputs.request(&xi.cast::<u8>());
    let logic = logic.map(|(t, f)| (outputs.request(&t), f));
    let kept = outputs.request(&second);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut input = slot.reserve(device)?;
    let mut bytes = masks
        .iter()
        .map(|(o, _)| o.reserve(device))
        .collect::<Result<Vec<_>, _>>()?;
    let mut reals = floats
        .iter()
        .map(|(o, _)| o.reserve(device))
        .collect::<Result<Vec<_>, _>>()?;
    let mut whole = ints.reserve(device)?;
    let (mut flags, mut chosen) = (marks.reserve(device)?, picked.reserve(device)?);
    let mut wrapped = narrowed.reserve(device)?;
    let mut joined = logic
        .iter()
        .map(|(o, _)| o.reserve(device))
        .collect::<Result<Vec<_>, _>>()?;
    let mut columns = kept.reserve(device)?;
    let nan = f32::NAN;
    let table = [
        [1f32, 2.],
        [300.7, 1.],
        [3.7, 3.7],
        [nan, -5.9],
        [5e9, nan],
        [-0., 0.],
    ];
    let bytes_in = [0u8, 1, 2, 128, 255, 0];
    let before = ALLOCS.get();
    for rows in [6, 3] {
        input.fill([rows, 2], |i| table.as_flattened()[i])?;
        flags.fill([rows, 1], |i| bytes_in[i])?;
        let m = masks.iter().zip(&mut bytes).map(|((o, _), b)| o.bind(b));
        let r = floats.iter().zip(&mut reals).map(|((o, _), b)| o.bind(b));
        let bound: [_; 19] = {
            let mut bound = m
                .chain(r)
                .chain([ints.bind(&mut whole), picked.bind(&mut chosen)])
                .chain([narrowed.bind(&mut wrapped), kept.bind(&mut columns)])
                .chain(logic.iter().zip(&mut joined).map(|((o, _), b)| o.bind(b)));
            std::array::from_fn(|_| bound.next().unwrap())
        };
        plan.run(&mut ws, [slot.bind(&input), marks.bind(&flags)], bound)?;
        for ((_, f), out) in masks.iter().zip(&mut bytes) {
            assert_eq!(out.shape(), Some([rows, 1]));
            for (&got, [x, y]) in out.read()?.iter().zip(table) {
                assert_eq!(got, u8::from(f(x, y)));
            }
        }
        for ((_, f), out) in floats.iter().zip(&mut reals) {
            assert_eq!(out.shape(), Some([rows, 1]));
            for (&got, [x, y]) in out.read()?.iter().zip(table) {
                assert_eq!(got.to_bits(), f(x, y).to_bits());
            }
        }
        let shape = Some([rows, 1]);
        assert_eq!(
            (whole.shape(), chosen.shape(), wrapped.shape()),
            (shape, shape, shape)
        );
        for (&got, [x, y]) in whole.read()?.iter().zip(table) {
            assert_eq!(got, if x < y { x as u32 } else { y as u32 });
        }
        for ((&got, [x, y]), byte) in chosen.read()?.iter().zip(table).zip(bytes_in) {
            assert_eq!(got.to_bits(), if byte != 0 { x } else { y }.to_bits());
        }
        for (&got, [x, _]) in wrapped.read()?.iter().zip(table) {
            assert_eq!(got, x as u32 as u8);
        }
        for ((_, f), out) in logic.iter().zip(&mut joined) {
            assert_eq!(out.shape(), shape);
            for ((&got, [x, y]), byte) in out.read()?.iter().zip(table).zip(bytes_in) {
                assert_eq!(got, u8::from(f(byte != 0, x != y)));
            }
        }
        assert_eq!(columns.shape(), Some([rows, 2]));
        for (i, (&got, &v)) in columns.read()?.iter().zip(table.as_flattened()).enumerate() {
            assert_eq!(got, u8::from(i % 2 == 1 && v < 2.));
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_concat(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let inner = Dim::dynamic(1..=3)?;
    let a = Input::<3, u8>::new((2, 1, inner))?;
    let b = Input::<3, u8>::new((2, 2, inner))?;
    let other = Input::<3, u8>::new(a.dims())?;
    let (x, y, z) = (Tensor::input(&a), Tensor::input(&b), Tensor::input(&other));
    assert!(Tensor::<3, u8>::concat(&[], 1).is_err());
    assert!(Tensor::concat(&[&x], 3).is_err());
    assert_eq!(Tensor::concat(&[&x], 2)?.dims(), x.dims());
    assert!(Tensor::concat(&[&x, &z], 2).is_err());
    assert!(Tensor::concat(&[&x, &y], 0).is_err());
    let independent = Tensor::input(&Input::new((2, 1, Dim::dynamic(1..=3)?))?);
    assert!(Tensor::concat(&[&x, &independent], 1).is_err());
    let limit = (isize::MAX as usize / 4).min(u32::MAX as usize);
    let huge = Tensor::input(&Input::<1>::new([limit])?);
    assert!(Tensor::concat(&[&huge, &huge], 0).is_err());
    let mut outputs = Outputs::new();
    let long = outputs.request(&Tensor::concat(&[&x, &y, &z, &y, &x], 1)?);
    let bits = [0x7fc0_1234, 0x8000_0000, 0xffc0_0099];
    let f = Tensor::constant([1, 3], &bits.map(f32::from_bits))?;
    let dup = outputs.request(&Tensor::concat(&[&f, &f, &f], 0)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut first, mut second) = (a.reserve(device)?, b.reserve(device)?);
    let (mut result, mut raw) = (long.reserve(device)?, dup.reserve(device)?);
    let before = ALLOCS.get();
    for n in [3, 1, 2] {
        first.fill([2, 1, n], |i| 10 + i as u8)?;
        second.fill([2, 2, n], |i| 100 + i as u8)?;
        plan.run(
            &mut ws,
            [a.bind(&first), b.bind(&second), other.bind(&first)],
            [long.bind(&mut result), dup.bind(&mut raw)],
        )?;
        assert_eq!(raw.shape(), Some([3, 3]));
        assert!(raw
            .read()?
            .iter()
            .zip(bits.into_iter().cycle())
            .all(|(v, b)| v.to_bits() == b));
        assert_eq!(result.shape(), Some([2, 7, n]));
        for (row, chunk) in result.read()?.chunks_exact(7 * n).enumerate() {
            let a = &first.read()?[row * n..][..n];
            let b = &second.read()?[row * 2 * n..][..2 * n];
            assert!(chunk
                .iter()
                .copied()
                .eq([a, b, a, b, a].into_iter().flatten().copied()));
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_timestep_embedding(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let times = Input::new((Dim::dynamic(1..=3)?, 1))?;
    let indices: [f32; 16] = std::array::from_fn(|i| i as f32);
    let frequencies = (&Tensor::constant([16], &indices)? * (-10000_f32.ln() / 16.)).exp();
    let angles = Tensor::input(&times).mul(&frequencies)?;
    let (c_half, s_half) = (angles.cos(), angles.sin());
    let mut outputs = Outputs::new();
    let phase = outputs.request(&angles);
    let cos = outputs.request(&c_half);
    let sin = outputs.request(&s_half);
    let joined = outputs.request(&Tensor::concat(&[&c_half, &s_half], 1)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut time = times.reserve(device)?;
    let mut a = phase.reserve(device)?;
    let mut c = cos.reserve(device)?;
    let mut s = sin.reserve(device)?;
    let mut y = joined.reserve(device)?;
    let before = ALLOCS.get();
    for steps in [
        &[801., 0., -17.5][..],
        &[0., 801.],
        &[355., 710.],
        &[999.],
        &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
    ] {
        time.fill([steps.len(), 1], |i| steps[i])?;
        plan.run(
            &mut ws,
            [times.bind(&time)],
            [
                phase.bind(&mut a),
                cos.bind(&mut c),
                sin.bind(&mut s),
                joined.bind(&mut y),
            ],
        )?;
        assert_eq!(c.shape(), Some([steps.len(), 16]));
        assert_eq!(s.shape(), c.shape());
        assert_eq!(y.shape(), Some([steps.len(), 32]));
        for ((row, c), s) in y
            .read()?
            .as_chunks::<32>()
            .0
            .iter()
            .zip(c.read()?.as_chunks::<16>().0)
            .zip(s.read()?.as_chunks::<16>().0)
        {
            assert!(row
                .iter()
                .zip(c.iter().chain(s))
                .all(|(v, h)| v.to_bits() == h.to_bits()));
        }
        let angles = a.read()?;
        for (values, trig) in [
            (c.read()?, f64::cos as fn(f64) -> f64),
            (s.read()?, f64::sin),
        ] {
            for (i, &value) in values.iter().enumerate() {
                let step = f64::from(steps[i / 16]);
                if !step.is_finite() {
                    assert!(value.is_nan());
                    continue;
                }
                let want = trig(f64::from(angles[i]));
                assert!(
                    (f64::from(value) - want).abs() <= 5e-6 * want.abs(),
                    "angle {}: {value} vs {want}",
                    angles[i]
                );
                let angle = step * 10000_f64.powf(-((i % 16) as f64) / 16.);
                assert!((f64::from(angles[i]) - angle).abs() <= 5e-6 * angle.abs());
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_argmin(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let n = Dim::dynamic(1..=4)?;
    let slot = Input::new([n, n])?;
    let x = Tensor::input(&slot);
    let mut outputs = Outputs::new();
    let cols = outputs.request(&x.argmin(0)?);
    let rows = outputs.request(&x.argmin(1)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut input = slot.reserve(device)?;
    let mut c = cols.reserve(device)?;
    let mut r = rows.reserve(device)?;
    let data = [
        [8., 6., 0., -0.],
        [9., 7., 4., 3.],
        [1., f32::NAN, 9., f32::NAN],
        [2., 1., 0., 4.],
    ];
    let before = ALLOCS.get();
    for (n, ci, ri) in [
        (4, &[2, 2, 0, 2][..], &[2, 3, 1, 2][..]),
        (2, &[0, 0], &[1, 1]),
    ] {
        input.fill([n, n], |i| data[i / n][i % n])?;
        plan.run(&mut ws, &input, [cols.bind(&mut c), rows.bind(&mut r)])?;
        assert_eq!(c.shape(), Some([1, n]));
        assert_eq!(r.shape(), Some([n, 1]));
        assert_eq!(c.read()?, ci);
        assert_eq!(r.read()?, ri);
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_argmax(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let slot = Input::<2>::new((Dim::dynamic(1..=4)?, 5))?;
    let x = Tensor::input(&slot);
    assert!(matches!(
        x.argmax(2),
        Err(Error::Invalid("axis outside tensor rank"))
    ));
    let mut outputs = Outputs::new();
    let ids = outputs.request(&x.argmax(0)?);
    let best = outputs.request(&x.max(0)?);
    let row_ids = outputs.request(&x.argmax(1)?);
    let row_best = outputs.request(&x.max(1)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut logits = slot.reserve(device)?;
    let mut out = ids.reserve(device)?;
    let mut top = best.reserve(device)?;
    let mut row_out = row_ids.reserve(device)?;
    let mut row_top = row_best.reserve(device)?;
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let data = [
        [2., 2., -0., inf, -inf],
        [7., nan, 0., inf, -inf],
        [7., 7., -1., 0., -inf],
        [1., nan, -1., 0., -inf],
    ];
    let before = ALLOCS.get();
    for (n, indices, maxima) in [
        (4, [1, 1, 0, 0, 0], [7., nan, 0., inf, -inf]),
        (1, [0; 5], [2., 2., 0., inf, -inf]),
    ] {
        logits.fill([n, 5], |i| data[i / 5][i % 5])?;
        plan.run(
            &mut ws,
            [slot.bind(&logits)],
            [
                ids.bind(&mut out),
                best.bind(&mut top),
                row_ids.bind(&mut row_out),
                row_best.bind(&mut row_top),
            ],
        )?;
        assert_eq!(out.shape(), Some([1, 5]));
        assert_eq!(top.shape(), Some([1, 5]));
        assert_eq!(row_out.shape(), Some([n, 1]));
        assert_eq!(row_top.shape(), Some([n, 1]));
        assert_eq!(out.read()?, &indices);
        assert_eq!(row_out.read()?, &[3, 1, 0, 1][..n]);
        for (&actual, expected) in top
            .read()?
            .iter()
            .zip(maxima)
            .chain(row_top.read()?.iter().zip([inf, nan, 7., nan]))
        {
            assert!(actual == expected || (actual.is_nan() && expected.is_nan()));
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_argmax_where(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor, NO_INDEX};
    let n = Dim::dynamic(1..=4)?;
    let slot = Input::new((n, 4))?;
    let allowed = Input::new((n, 4))?;
    let x = Tensor::input(&slot);
    let mask = Tensor::input(&allowed);
    let shared = Tensor::constant([4], &[0, 1, 0, 255u8])?;
    assert!(x.argmax_where(2, &mask).is_err());
    assert!(x.argmax_where(1, &Tensor::constant([3], &[1; 3])?).is_err());
    let mut outputs = Outputs::new();
    let rows = outputs.request(&x.argmax_where(1, &mask)?);
    let cols = outputs.request(&x.argmax_where(0, &mask)?);
    let broadcast = outputs.request(&x.argmax_where(1, &shared)?);
    let all = outputs.request(&x.argmax_where(1, &Tensor::constant([], &[2u8])?)?);
    let plain = outputs.request(&x.argmax(1)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut scores = slot.reserve(device)?;
    let mut bytes = allowed.reserve(device)?;
    let [mut r, mut c, mut b, mut a, mut p] = [
        rows.reserve(device)?,
        cols.reserve(device)?,
        broadcast.reserve(device)?,
        all.reserve(device)?,
        plain.reserve(device)?,
    ];
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let data = [
        [9., nan, 3., 4.],
        [7., -inf, nan, 3.],
        [nan, inf, nan, nan],
        [nan, -0., 0., -1.],
    ];
    let masks = [[0, 0, 0, 0], [0, 2, 0, 0], [0, 1, 3, 1], [0, 255, 1, 0]];
    let before = ALLOCS.get();
    for (count, expected_cols) in [
        (4, [NO_INDEX, 2, 2, 2]),
        (2, [NO_INDEX, 1, NO_INDEX, NO_INDEX]),
    ] {
        scores.fill([count, 4], |i| data[i / 4][i % 4])?;
        bytes.fill([count, 4], |i| masks[i / 4][i % 4])?;
        plan.run(
            &mut ws,
            (&bytes, &scores),
            [
                rows.bind(&mut r),
                cols.bind(&mut c),
                broadcast.bind(&mut b),
                all.bind(&mut a),
                plain.bind(&mut p),
            ],
        )?;
        assert_eq!(r.shape(), Some([count, 1]));
        assert_eq!(c.shape(), Some([1, 4]));
        assert_eq!(r.read()?, &[NO_INDEX, 1, 2, 1][..count]);
        assert_eq!(c.read()?, &expected_cols);
        assert_eq!(b.read()?, &[1, 3, 3, 1][..count]);
        assert_eq!(a.read()?, p.read()?);
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_windows(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let slot = Input::<3, u16>::new((Dim::dynamic(1..=3)?, Dim::dynamic(1..=5)?, 4))?;
    let x = Tensor::input(&slot);
    for (axis, start, len) in [
        (1, 0, 2),
        (0, 1, 1),
        (2, usize::MAX, 1),
        (3, 0, 1),
        (2, 1, 0),
    ] {
        assert!(x.narrow(axis, start, len).is_err());
    }
    assert!(x.tail(1, 2).is_err());
    assert!(Tensor::constant([], &[1.])?.swap_axes(0, 0).is_err());
    let vector = Tensor::constant([2], &[1., 2.])?;
    assert!(vector.swap_axes(1, 1).is_err());
    assert_eq!(vector.swap_axes(0, 0)?.dims(), vector.dims());
    for (a, b) in [(3, 0), (1, usize::MAX), (3, 3)] {
        assert!(x.swap_axes(a, b).is_err());
    }
    let mut outputs = Outputs::new();
    let window = x.tail(1, 1)?.narrow(2, 1, 2)?;
    let mid = outputs.request(&window.swap_axes(0, 2)?.swap_axes(2, 0)?);
    let swapped = outputs.request(&x.swap_axes(2, 0)?.swap_axes(1, 1)?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut input = slot.reserve(device)?;
    let mut out = mid.reserve(device)?;
    let mut transposed = swapped.reserve(device)?;
    let before = ALLOCS.get();
    for (b, t) in [(2, 3), (1, 5), (1, 2), (3, 1)] {
        input.fill([b, t, 4], |i| (100 * t + i) as u16)?;
        plan.run(
            &mut ws,
            [slot.bind(&input)],
            [mid.bind(&mut out), swapped.bind(&mut transposed)],
        )?;
        assert_eq!(transposed.shape(), Some([4, t, b]));
        for (i, &v) in transposed.read()?.iter().enumerate() {
            let source = (i % b * t + i / b % t) * 4 + i / (b * t);
            assert_eq!(v, (100 * t + source) as u16);
        }
        assert_eq!(out.shape(), Some([b, 1, 2]));
        for (j, row) in out.read()?.as_chunks::<2>().0.iter().enumerate() {
            let base = (100 * t + (j * t + t - 1) * 4) as u16;
            assert_eq!(*row, [base + 1, base + 2]);
        }
    }
    assert_eq!(ALLOCS.get(), before);

    let len = Dim::dynamic(1..=3)?;
    let slot = Input::<2>::new((len, Dim::dynamic(4..=6)?))?;
    let x = Tensor::input(&slot);
    assert!(x.narrow(1, 2, len).is_err());
    let mut unbound = Outputs::new();
    let _ = unbound.request(&x.narrow(1, 1, Dim::dynamic(1..=3)?)?);
    assert!(unbound.prepare(&mut ws).is_err());
    let mut outputs = Outputs::new();
    let window = outputs.request(&x.narrow(1, 1, len)?);
    let plan = outputs.prepare(&mut ws)?;
    let mut input = slot.reserve(device)?;
    let mut out = window.reserve(device)?;
    for (n, width) in [(2, 6), (3, 4), (1, 5)] {
        input.fill([n, width], |i| i as f32)?;
        plan.run(&mut ws, [slot.bind(&input)], [window.bind(&mut out)])?;
        assert_eq!(out.shape(), Some([n, n]));
        for (i, &v) in out.read()?.iter().enumerate() {
            assert_eq!(v, (i / n * width + 1 + i % n) as f32);
        }
    }
    Ok(())
}

#[test]
fn flatten_keeps_outer_axes_and_logical_order() -> Result<(), Error> {
    use tensil::{Device, Dim, Input, Outputs, Tensor};
    let rows = Dim::dynamic(1..=3)?;
    let slot = Input::<4, u16>::new((rows, 2, 3, 5))?;
    let x = Tensor::input(&slot).swap_axes(1, 2)?;
    let flat = x.flatten::<3>(1..=2)?;
    assert_eq!(flat.dims(), [rows, 6.into(), 5.into()]);
    assert_eq!(x.flatten::<2>(1..=3)?.dims(), [rows, 30.into()]);
    assert_eq!(x.flatten::<4>(0..=0)?.dims(), x.dims());
    assert!(x.flatten::<3>(0..=1).is_err());
    assert!(x.flatten::<2>(1..=2).is_err());
    assert!(x.flatten::<3>(3..=4).is_err());
    assert!(x.flatten::<3>(std::ops::RangeInclusive::new(2, 1)).is_err());

    let restored = flat.unflatten::<4>(1, [3, 2])?.swap_axes(1, 2)?;
    assert_eq!(restored.dims(), slot.dims());
    let expanded = flat.swap_axes(0, 1)?.unflatten::<5>(0, [3, 1, 2])?;
    assert_eq!(
        expanded.dims(),
        [3.into(), 1.into(), 2.into(), rows, 5.into()]
    );
    assert!(expanded.unflatten::<4>(1, []).is_err());
    assert!(flat.unflatten::<4>(0, [1, 3]).is_err());
    assert!(flat.unflatten::<4>(1, [2, 4]).is_err());
    assert!(flat.unflatten::<4>(1, [0, 6]).is_err());
    assert!(flat.unflatten::<4>(1, [usize::MAX, 2]).is_err());
    assert!(flat.unflatten::<4>(3, [1, 5]).is_err());
    assert!(flat.unflatten::<3>(1, [3, 2]).is_err());

    let mut outputs = Outputs::new();
    let result = outputs.request(&flat);
    let original = outputs.request(&restored);
    let device = Device::Scalar;
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut input = slot.reserve(device)?;
    let mut out = result.reserve(device)?;
    let mut back = original.reserve(device)?;
    for n in [3, 1] {
        input.fill([n, 2, 3, 5], |i| i as u16)?;
        plan.run(
            &mut ws,
            &input,
            [result.bind(&mut out), original.bind(&mut back)],
        )?;
        assert_eq!(back.shape(), Some([n, 2, 3, 5]));
        assert_eq!(back.read()?, input.read()?);
        assert_eq!(out.shape(), Some([n, 6, 5]));
        for (i, &v) in out.read()?.iter().enumerate() {
            let source = i / 30 * 30 + i / 5 % 2 * 15 + i / 10 % 3 * 5 + i % 5;
            assert_eq!(v, source as u16);
        }
    }
    Ok(())
}

#[test]
fn squeeze_removes_only_the_named_fixed_one() -> Result<(), Error> {
    use tensil::{Dim, Input, Tensor};
    let scalar = Tensor::constant([], &[7.])?;
    let one = scalar.unsqueeze::<1>(0)?;
    assert_eq!(one.dims(), [1.into()]);
    assert_eq!(one.squeeze::<0>(0)?.dims(), scalar.dims());
    assert!(scalar.squeeze::<0>(0).is_err());

    let x = Tensor::constant([1, 3, 1, 2], &[0.; 6])?;
    assert_eq!(x.squeeze::<3>(0)?.dims(), [3.into(), 1.into(), 2.into()]);
    assert_eq!(x.squeeze::<3>(2)?.dims(), [1.into(), 3.into(), 2.into()]);
    assert!(x.squeeze::<3>(1).is_err());
    assert!(x.squeeze::<3>(4).is_err());
    assert!(x.squeeze::<4>(0).is_err());
    assert!(x.unsqueeze::<5>(5).is_err());
    assert!(x.unsqueeze::<4>(0).is_err());
    let named = Input::<1>::new([Dim::dynamic(1..=1)?])?;
    assert!(Tensor::input(&named).squeeze::<0>(0).is_err());
    Ok(())
}

#[test]
fn singleton_axes_preserve_dynamic_shapes_and_view_order() -> Result<(), Error> {
    use tensil::{Device, Dim, Input, Outputs, Tensor};
    let rows = Dim::dynamic(1..=3)?;
    let slot = Input::<3, u16>::new((rows, 2, 3))?;
    let [a, b] = Tensor::input(&slot).split_axis(1)?;
    assert!(a.squeeze::<2>(0).is_err());
    let left = a.squeeze::<2>(1)?.unsqueeze::<3>(0)?;
    let right = b.swap_axes(0, 2)?.squeeze::<2>(1)?.unsqueeze::<3>(2)?;
    assert_eq!(left.dims(), [1.into(), rows, 3.into()]);
    assert_eq!(right.dims(), [3.into(), rows, 1.into()]);
    assert_eq!(left.squeeze::<2>(0)?.unsqueeze::<3>(1)?.dims(), a.dims());

    let mut outputs = Outputs::new();
    let first = outputs.request(&left);
    let second = outputs.request(&right);
    let device = Device::Scalar;
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut input = slot.reserve(device)?;
    let mut x = first.reserve(device)?;
    let mut y = second.reserve(device)?;
    for (n, expected) in [(2, &[3, 9, 4, 10, 5, 11][..]), (1, &[3, 4, 5])] {
        input.fill([n, 2, 3], |i| i as u16)?;
        plan.run(&mut ws, &input, [first.bind(&mut x), second.bind(&mut y)])?;
        assert_eq!(x.shape(), Some([1, n, 3]));
        assert_eq!(y.shape(), Some([3, n, 1]));
        assert_eq!(x.read()?, &[0, 1, 2, 6, 7, 8][..3 * n]);
        assert_eq!(y.read()?, expected);
    }
    Ok(())
}

#[test]
fn repeat_interleave_repeats_neighbors_without_tiling() -> Result<(), Error> {
    use tensil::{Device, Dim, Input, Outputs, Tensor};
    let rows = Dim::dynamic(1..=2)?;
    let slot = Input::<3, u16>::new((2, rows, 2))?;
    let x = Tensor::input(&slot);
    let repeated = x.repeat_interleave([2, 1, 3])?;
    assert_eq!(repeated.dims(), [4.into(), rows, 6.into()]);
    let mut outputs = Outputs::new();
    let result = outputs.request(&repeated);
    let device = Device::Scalar;
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut input = slot.reserve(device)?;
    let mut out = result.reserve(device)?;
    for n in [2, 1] {
        input.fill([2, n, 2], |i| (7 * i + 1) as u16)?;
        plan.run(&mut ws, &input, [result.bind(&mut out)])?;
        assert_eq!(out.shape(), Some([4, n, 6]));
        for (i, &v) in out.read()?.iter().enumerate() {
            let source = (i / (12 * n) * n + i / 6 % n) * 2 + i % 6 / 3;
            assert_eq!(v, (7 * source + 1) as u16);
        }
    }
    assert!(x.repeat_interleave([1, 2, 1]).is_err());
    assert!(x.repeat_interleave([0, 1, 1]).is_err());
    assert!(x.repeat_interleave([1, 1, usize::MAX / 2 + 2]).is_err());
    assert!(x.repeat_interleave([1 << 30, 1, 1]).is_err());
    let high = Tensor::constant([1; 17], &[3.])?;
    assert_eq!(high.repeat_interleave([1; 17])?.dims(), high.dims());
    let mut factors = [1; 16];
    factors[0] = 2;
    assert!(matches!(
        Tensor::constant([1; 16], &[3.])?.repeat_interleave(factors),
        Err(Error::Unsupported(_))
    ));
    Ok(())
}

#[test]
fn split_axis_keeps_equal_parts_in_order() -> Result<(), Error> {
    use tensil::{Device, Dim, Input, Outputs, Tensor};
    let rows = Dim::dynamic(2..=3)?;
    let slot = Input::<2, u16>::new((rows, 6))?;
    let x = Tensor::input(&slot);
    let [whole] = x.split_axis(1)?;
    assert_eq!(whole.dims(), x.dims());
    let [a, b, c] = x.split_axis(1)?;
    for part in [&a, &b, &c] {
        assert_eq!(part.dims(), [rows, 2.into()]);
    }
    let mut outputs = Outputs::new();
    let [all, first, middle, last] = [&whole, &a, &b, &c].map(|t| outputs.request(t));
    let device = Device::Scalar;
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut input = slot.reserve(device)?;
    let mut original = all.reserve(device)?;
    let mut left = first.reserve(device)?;
    let mut mid = middle.reserve(device)?;
    let mut right = last.reserve(device)?;
    let values = [
        1, 7, 3, 5, 9, 2, 8, 4, 6, 12, 14, 11, 17, 15, 13, 16, 10, 18,
    ];
    for n in [3, 2] {
        input.fill([n, 6], |i| values[i])?;
        plan.run(
            &mut ws,
            &input,
            [
                all.bind(&mut original),
                first.bind(&mut left),
                middle.bind(&mut mid),
                last.bind(&mut right),
            ],
        )?;
        assert_eq!(original.read()?, &values[..6 * n]);
        assert_eq!(left.read()?, &[1, 7, 8, 4, 17, 15][..2 * n]);
        assert_eq!(mid.read()?, &[3, 5, 6, 12, 13, 16][..2 * n]);
        assert_eq!(right.read()?, &[9, 2, 14, 11, 10, 18][..2 * n]);
    }
    Ok(())
}

#[test]
fn split_axis_requires_a_fixed_axis_and_exact_division() -> Result<(), Error> {
    use tensil::{Dim, Input, Tensor};
    let slot = Input::<2>::new((Dim::dynamic(2..=4)?, 6))?;
    let x = Tensor::input(&slot);
    assert!(x.split_axis::<0>(1).is_err());
    assert!(x.split_axis::<4>(1).is_err());
    assert!(x.split_axis::<7>(1).is_err());
    assert!(x.split_axis::<2>(0).is_err());
    assert!(x.split_axis::<1>(0).is_err());
    assert!(x.split_axis::<1>(2).is_err());
    assert!(Tensor::constant([], &[1.])?.split_axis::<1>(0).is_err());
    let mut shape = [1; 17];
    shape[16] = 2;
    let high = Tensor::constant(shape, &[1., 2.])?;
    assert_eq!(high.split_axis::<1>(16)?[0].dims(), high.dims());
    assert!(matches!(
        high.split_axis::<2>(16),
        Err(Error::Unsupported(_))
    ));
    Ok(())
}

#[test]
fn move_axis_uses_the_destination_in_the_result() -> Result<(), Error> {
    use tensil::{Device, Outputs, Tensor};
    let values: [u16; 120] = std::array::from_fn(|i| i as u16);
    let x = Tensor::constant([2, 3, 4, 5], &values)?;
    for (from, to, axes) in [
        (0, 2, [1, 2, 0, 3]),
        (0, 3, [1, 2, 3, 0]),
        (2, 0, [2, 0, 1, 3]),
        (1, 3, [0, 2, 3, 1]),
        (3, 1, [0, 3, 1, 2]),
        (2, 1, [0, 2, 1, 3]),
        (2, 2, [0, 1, 2, 3]),
    ] {
        assert_eq!(x.move_axis(from, to)?.dims(), axes.map(|i| x.dims()[i]));
    }
    for (from, to) in [(4, 0), (0, usize::MAX), (4, 4)] {
        assert!(x.move_axis(from, to).is_err());
    }
    assert!(Tensor::constant([], &[1.])?.move_axis(0, 0).is_err());

    let mut outputs = Outputs::new();
    let moved = outputs.request(&x.move_axis(0, 2)?);
    let mut ws = Device::Scalar.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut out = moved.reserve(Device::Scalar)?;
    plan.run(&mut ws, [], [moved.bind(&mut out)])?;
    assert_eq!(out.shape(), Some([3, 4, 2, 5]));
    for (i, row) in out.read()?.as_chunks::<5>().0.iter().enumerate() {
        let start = (i % 2 * 12 + i / 2) * 5;
        assert_eq!(row, &values[start..start + 5]);
    }
    Ok(())
}

#[test]
fn requested_reshapes_are_distinct_by_producer_and_shape() -> Result<(), Error> {
    use tensil::{Device, Input, Outputs, Tensor};
    let x = Input::<2>::new([2, 3])?;
    let mut ws = Device::Scalar.workspace()?;
    for original in [Tensor::input(&x), Tensor::input(&x).silu()] {
        let reshaped = original.reshape([3, 2])?;
        for (a, b) in [(&original, &reshaped), (&reshaped, &original)] {
            for order in [[a, b, b], [b, b, a]] {
                let mut outputs = Outputs::new();
                let _ = order.map(|v| outputs.request(v));
                assert!(matches!(
                    outputs.prepare(&mut ws),
                    Err(Error::Invalid("duplicate row output"))
                ));
            }
            let mut outputs = Outputs::new();
            let _ = [a, b].map(|v| outputs.request(v));
            outputs.prepare(&mut ws)?;
        }
    }
    Ok(())
}

#[test]
fn prepared_shaped_values() -> Result<(), Error> {
    shaped_values(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    shaped_values(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_shaped_values() -> Result<(), Error> {
    shaped_values(tensil::Device::Cuda)
}

fn computed_matmul(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let q = Dim::dynamic(1..=6)?;
    let k = Dim::dynamic(1..=6)?;
    let query = Input::new((q, 2, 6, 2))?;
    let key = Input::new((k, 2, 1, 2))?;
    let value = Input::new((k, 2, 1, 1))?;
    let qt = Tensor::input(&query).permute([1, 2, 0, 3])?;
    let kt = Tensor::input(&key).move_axis(0, 2)?.swap_axes(2, 3)?;
    let vt = Tensor::input(&value).permute([1, 2, 0, 3])?;
    let dots = qt.matmul(&kt)?;
    let mut ws = device.workspace()?;
    let mut outputs = Outputs::new();
    let raw = outputs.request(&dots);
    let weighted = outputs.request(&dots.matmul(&vt)?);
    let plan = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    let (mut x, mut y, mut z) = (
        query.reserve(device)?,
        key.reserve(device)?,
        value.reserve(device)?,
    );
    let (mut scores, mut applied) = (raw.reserve(device)?, weighted.reserve(device)?);
    let before = ALLOCS.get();
    for (m, n) in [(5, 6), (2, 6), (3, 4), (1, 3), (2, 1)] {
        x.fill([m, 2, 6, 2], |i| {
            if i % 2 == 0 {
                (i / 24 + 1) as f32
            } else {
                (1 + i / 2 % 12) as f32
            }
        })?;
        y.fill([n, 2, 1, 2], |i| {
            if i % 2 == 0 {
                (1 + i / 4) as f32
            } else {
                (i / 2 % 2) as f32
            }
        })?;
        z.fill([n, 2, 1, 1], |i| (2 + i) as f32)?;
        plan.run(
            &mut ws,
            [key.bind(&y), value.bind(&z), query.bind(&x)],
            [weighted.bind(&mut applied), raw.bind(&mut scores)],
        )?;
        assert_eq!(scores.shape(), Some([2, 6, m, n]));
        assert_eq!(applied.shape(), Some([2, 6, m, 1]));
        for head in 0..12 {
            for row in 0..m {
                let mut sum = 0;
                for col in 0..n {
                    let dot = (row + 1) * (col + 1) + (head + 1) * (head / 6);
                    assert_eq!(scores.read()?[(head * m + row) * n + col], dot as f32);
                    sum += dot * (2 + col * 2 + head / 6);
                }
                assert_eq!(applied.read()?[head * m + row], sum as f32);
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    let a = Tensor::input(&Input::new([2, 3, 1, 1])?);
    let b = Tensor::input(&Input::new([3, 2, 1, 1])?);
    assert!(matches!(a.matmul(&b), Err(Error::Shape { axis: 0, .. })));
    assert!(Tensor::input(&Input::new((1, q))?)
        .matmul(&Tensor::input(&Input::new((k, 1))?))
        .is_err());
    assert!(a.matmul(&Tensor::input(&Input::new([1])?)).is_err());

    let matrix = Input::new([3, 2])?;
    let transposed = Tensor::input(&matrix).swap_axes(0, 1)?;
    let weights = Tensor::constant([3, 1], &[1., 10., 100.])?;
    let mut outputs = Outputs::new();
    let lhs = transposed.reshape([3, 2])?.swap_axes(0, 1)?;
    let dst = outputs.request(&lhs.matmul(&weights)?);
    let batch = outputs.request(&transposed.broadcast_to([4, 2, 3])?.matmul(&weights)?);
    let plan = outputs.prepare(&mut ws)?;
    let (mut backing, mut result) = (matrix.reserve(device)?, dst.reserve(device)?);
    let mut repeated = batch.reserve(device)?;
    backing.fill([3, 2], |i| (i + 1) as f32)?;
    plan.run(
        &mut ws,
        &backing,
        [dst.bind(&mut result), batch.bind(&mut repeated)],
    )?;
    assert_eq!(result.read()?, [451., 623.]);
    assert_eq!(
        repeated.read()?,
        [531., 642., 531., 642., 531., 642., 531., 642.]
    );

    let input = Input::new([2, 3, 4])?;
    let shared = Tensor::input(&input).swap_axes(0, 1)?;
    let lhs = shared.swap_axes(1, 2)?.move_axis(0, 2)?;
    let rhs = Tensor::constant([4, 1], &[99., 2., -1., 3.])?
        .tail(0, 3)?
        .swap_axes(0, 1)?
        .swap_axes(0, 1)?;
    let mut outputs = Outputs::new();
    let mid = outputs.request(&shared);
    let dst = outputs.request(&lhs.matmul(&rhs)?);
    let plan = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    let mut x = input.reserve(device)?;
    let (mut y, mut z) = (mid.reserve(device)?, dst.reserve(device)?);
    x.fill([2, 3, 4], |i| i as f32)?;
    plan.run(&mut ws, &x, [mid.bind(&mut y), dst.bind(&mut z)])?;
    for i in 0..24 {
        assert_eq!(y.read()?[i], (i / 8 * 4 + i / 4 % 2 * 12 + i % 4) as f32);
    }
    assert_eq!(z.read()?, [20., 68., 24., 72., 28., 76., 32., 80.]);

    let cache = Input::new((Dim::dynamic(2..=5)?, 3))?;
    let weights = Tensor::constant([1, 2], &[2., -1.])?;
    let mut outputs = Outputs::new();
    let dst = outputs.request(&weights.matmul(&Tensor::input(&cache).tail(0, 2)?)?);
    let plan = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    let (mut backing, mut result) = (cache.reserve(device)?, dst.reserve(device)?);
    for (n, want) in [(2, [-3., -2., -1.]), (5, [6., 7., 8.]), (3, [0., 1., 2.])] {
        backing.fill([n, 3], |i| i as f32)?;
        plan.run(&mut ws, &backing, [dst.bind(&mut result)])?;
        assert_eq!(result.read()?, want);
    }

    let cache = Input::new((Dim::dynamic(3..=5)?, 3))?;
    let mut outputs = Outputs::new();
    let dst = outputs.request(&weights.matmul(&Tensor::input(&cache).narrow(0, 1, 2)?)?);
    let plan = outputs.prepare(&mut ws)?;
    let (mut backing, mut result) = (cache.reserve(device)?, dst.reserve(device)?);
    for n in [5, 4, 3] {
        backing.fill([n, 3], |i| i as f32)?;
        plan.run(&mut ws, &backing, [dst.bind(&mut result)])?;
        assert_eq!(result.read()?, [0., 1., 2.]);
    }

    let wide = Input::new((2, Dim::dynamic(3..=5)?))?;
    let sum = Tensor::constant([1, 2], &[1., 1.])?;
    let mut outputs = Outputs::new();
    let dst = outputs.request(&sum.matmul(&Tensor::input(&wide).tail(1, 2)?)?);
    let plan = outputs.prepare(&mut ws)?;
    let (mut backing, mut result) = (wide.reserve(device)?, dst.reserve(device)?);
    for (n, want) in [(5, [11., 13.]), (3, [5., 7.]), (4, [8., 10.])] {
        backing.fill([2, n], |i| i as f32)?;
        plan.run(&mut ws, &backing, [dst.bind(&mut result)])?;
        assert_eq!(result.read()?, want);
    }

    let query = Input::new((q, 2))?;
    let key = Input::new((q, 2))?;
    let x = Tensor::input(&query);
    let scores = x.matmul(&Tensor::input(&key).permute([1, 0])?)?;
    let p = scores.softmax(1)?;
    let mut outputs = Outputs::new();
    let raw = outputs.request(&scores);
    let prob = outputs.request(&p);
    let y = outputs.request(&p.matmul(&x)?);
    let plan = outputs.prepare(&mut ws)?;
    let mut outputs = Outputs::new();
    let scaled = outputs.request(&x.mul(&Tensor::constant([2], &[-2., 3.])?)?);
    let scale = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    let (mut a, mut b) = (query.reserve(device)?, key.reserve(device)?);
    let (mut dots, mut probs) = (raw.reserve(device)?, prob.reserve(device)?);
    let (mut result, mut product) = (y.reserve(device)?, scaled.reserve(device)?);
    let values = [[1., 0.], [0., 1.], [1., 1.]];
    let expected = [[0., 2., -1.], [1., 0., 2.], [1., 2., 1.]];
    for n in [3, 2] {
        a.fill([n, 2], |i| values[i / 2][i % 2])?;
        b.fill([n, 2], |i| [0., 1., 2., 0., -1., 2.][i])?;
        scale.run(&mut ws, [query.bind(&a)], [scaled.bind(&mut product)])?;
        plan.run(
            &mut ws,
            [query.bind(&a), key.bind(&b)],
            [
                raw.bind(&mut dots),
                prob.bind(&mut probs),
                y.bind(&mut result),
            ],
        )?;
        assert_eq!(probs.shape(), Some([n, n]));
        for (row, weights) in expected[..n].iter().enumerate() {
            assert_eq!(&dots.read()?[row * n..][..n], &weights[..n]);
            let denom: f64 = weights[..n].iter().map(|&v| f64::from(v).exp()).sum();
            for d in 0..2 {
                let want: f64 = (0..n)
                    .map(|j| f64::from(weights[j]).exp() / denom * f64::from(values[j][d]))
                    .sum();
                assert!((f64::from(result.read()?[row * 2 + d]) - want).abs() < 1e-6);
                assert_eq!(product.read()?[row * 2 + d], values[row][d] * [-2., 3.][d]);
            }
        }
    }
    Ok(())
}

fn shaped_window_mask(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let slot = Input::new((2, Dim::dynamic(1..=3)?, Dim::dynamic(1..=4)?))?;
    let x = Tensor::input(&slot);
    assert!(x.mask_window(0).is_err());
    let mut outs = Outputs::new();
    let masks = [
        (outs.request(&x.mask_window(1)?), 1),
        (outs.request(&x.mask_window(2)?), 2),
        (outs.request(&x.mask_window(4)?), 4),
    ];
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let mut src = slot.reserve(device)?;
    let mut dst = [
        masks[0].0.reserve(device)?,
        masks[1].0.reserve(device)?,
        masks[2].0.reserve(device)?,
    ];
    for (q, k) in [(3, 4), (3, 3), (2, 2), (1, 4)] {
        src.fill([2, q, k], |i| i as f32 + 1.)?;
        let [a, b, c] = &mut dst;
        plan.run(
            &mut ws,
            [slot.bind(&src)],
            [masks[0].0.bind(a), masks[1].0.bind(b), masks[2].0.bind(c)],
        )?;
        for (out, (_, width)) in dst.iter_mut().zip(&masks) {
            assert_eq!(out.shape(), Some([2, q, k]));
            for (i, &v) in out.read()?.iter().enumerate() {
                let (row, key) = (i / k % q, i % k);
                let seen = (k - q + row)
                    .checked_sub(key)
                    .is_some_and(|back| back < *width);
                let want = if seen {
                    i as f32 + 1.
                } else {
                    f32::NEG_INFINITY
                };
                assert_eq!(v, want, "width {width}, {q} queries, {k} keys, element {i}");
            }
        }
    }
    Ok(())
}

fn shaped_image_tokens(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Conv2d, Dim, Input, Outputs, Tensor};
    let batch = Dim::dynamic(1..=2)?;
    let image = Input::new((batch, 3, 4, 5))?;
    let x = Tensor::input(&image);
    let up = Tensor::constant([3, 3, 1, 1], &[1., 2., 0., 0., -1., 3., 2., 0., -1.])?;
    let down = Tensor::constant([3, 3, 1, 1], &[0., 1., -2., 3., 0., 1., -1., 2., 1.])?;
    let offsets: [f32; 60] = std::array::from_fn(|i| i as f32 - 30.);
    let tokens = x
        .conv2d(&up, Conv2d::default())?
        .permute([0, 2, 3, 1])?
        .reshape((batch, 20, 3))?;
    let result = tokens
        .add(&Tensor::constant([20, 3], &offsets)?)?
        .reshape((batch, 4, 5, 3))?
        .permute([0, 3, 1, 2])?
        .conv2d(&down, Conv2d::default())?
        .add(&x)?;
    let mut outs = Outputs::new();
    let seq = outs.request(&tokens);
    let out = outs.request(&result);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let mut src = image.reserve(device)?;
    let (mut a, mut b) = (seq.reserve(device)?, out.reserve(device)?);
    let before = ALLOCS.get();
    for n in [2, 1] {
        let value = |i: usize| ((i * 13 + n * 7) % 47) as f32 - 23.;
        src.fill([n, 3, 4, 5], value)?;
        plan.run(&mut ws, &src, [seq.bind(&mut a), out.bind(&mut b)])?;
        assert_eq!(a.shape(), Some([n, 20, 3]));
        assert_eq!(b.shape(), Some([n, 3, 4, 5]));
        let (seq, out) = (a.read()?, b.read()?);
        assert_eq!((seq.len(), out.len()), (n * 60, n * 60));
        for batch in 0..n {
            for p in 0..20 {
                let i = batch * 60 + p;
                let [r, g, b] = [value(i), value(i + 20), value(i + 40)];
                let token = [r + 2. * g, 3. * b - g, 2. * r - b];
                let j = batch * 60 + 3 * p;
                assert_eq!(seq[j..j + 3], token);
                let [u, v, w] = std::array::from_fn(|c| token[c] + offsets[3 * p + c]);
                assert_eq!(out[i], r + v - 2. * w);
                assert_eq!(out[i + 20], g + 3. * u + w);
                assert_eq!(out[i + 40], b - u + 2. * v + w);
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_cross_attention(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Linear, Outputs, Tensor};
    let batch = Dim::dynamic(1..=2)?;
    let image = Input::new((batch, 3, 32))?;
    let context = Input::new((batch, 5, 6))?;
    let weights = |width: usize, step: usize, scale: f32| {
        (0..32 * width)
            .map(|i| ((i * step % 37) as f32 - 18.) / scale)
            .collect::<Vec<_>>()
    };
    let (wq, wk) = (weights(32, 7, 32.), weights(6, 11, 16.));
    let (wv, wo) = (weights(6, 13, 64.), weights(32, 17, 128.));
    let bias: [f32; 32] = std::array::from_fn(|i| (i as f32 - 16.) / 64.);
    let q = Tensor::input(&image)
        .project(&Linear::dense([32, 32], wq.clone())?)?
        .reshape((batch, 3, 8, 4))?
        .swap_axes(1, 2)?;
    let ctx = Tensor::input(&context);
    let k = ctx
        .project(&Linear::dense([32, 6], wk.clone())?)?
        .reshape((batch, 5, 8, 4))?
        .permute([0, 2, 3, 1])?;
    let v = ctx
        .project(&Linear::dense([32, 6], wv.clone())?)?
        .reshape((batch, 5, 8, 4))?
        .swap_axes(2, 1)?;
    let p = (&q.matmul(&k)? * 0.5).softmax(3)?;
    let y = p.matmul(&v)?.swap_axes(1, 2)?.reshape((batch, 3, 32))?;
    let result = y
        .project(&Linear::dense([32, 32], wo.clone())?)?
        .add(&Tensor::constant([32], &bias)?)?;
    let mut outs = Outputs::new();
    let prob = outs.request(&p);
    let heads = outs.request(&y);
    let out = outs.request(&result);
    let mut ws = device.workspace()?;
    let plan = outs.prepare(&mut ws)?;
    let (mut x, mut text) = (image.reserve(device)?, context.reserve(device)?);
    let (mut a, mut b, mut c) = (
        prob.reserve(device)?,
        heads.reserve(device)?,
        out.reserve(device)?,
    );
    let before = ALLOCS.get();
    for n in [2, 1] {
        let data = |i: usize| (((i * 48 + n * 13) % 67) as f32 - 33.) / 32.;
        x.fill([n, 3, 32], data)?;
        text.fill([n, 5, 6], data)?;
        plan.run(
            &mut ws,
            [image.bind(&x), context.bind(&text)],
            [prob.bind(&mut a), heads.bind(&mut b), out.bind(&mut c)],
        )?;
        assert_eq!(a.shape(), Some([n, 8, 3, 5]));
        assert_eq!(b.shape(), Some([n, 3, 32]));
        assert_eq!(c.shape(), Some([n, 3, 32]));
        let (p, y, z) = (a.read()?, b.read()?, c.read()?);
        assert_eq!(p.len(), n * 8 * 3 * 5);
        assert_eq!(y.len(), n * 3 * 32);
        assert_eq!(z.len(), n * 3 * 32);
        let project = |w: &[f32], row: usize, ch: usize| {
            let width = w.len() / 32;
            (0..width)
                .map(|i| f64::from(data(row * width + i)) * f64::from(w[ch * width + i]))
                .sum::<f64>()
        };
        for row in 0..n * 3 {
            let first = row / 3 * 5;
            let mut expected_heads = [[0.; 4]; 8];
            for (h, head) in expected_heads.iter_mut().enumerate() {
                let scores: [f64; 5] = std::array::from_fn(|j| {
                    (4 * h..4 * h + 4)
                        .map(|d| project(&wq, row, d) * project(&wk, first + j, d))
                        .sum::<f64>()
                        / 2.
                });
                let max = scores.into_iter().fold(f64::NEG_INFINITY, f64::max);
                let exp = scores.map(|s| (s - max).exp());
                let sum = exp.iter().sum::<f64>();
                for (j, e) in exp.into_iter().enumerate() {
                    let weight = e / sum;
                    let i = ((row / 3 * 8 + h) * 3 + row % 3) * 5 + j;
                    assert!((f64::from(p[i]) - weight).abs() < 2e-6);
                    for (d, value) in head.iter_mut().enumerate() {
                        *value += weight * project(&wv, first + j, 4 * h + d);
                    }
                }
            }
            let merged = expected_heads.as_flattened();
            for (d, &value) in merged.iter().enumerate() {
                assert!((f64::from(y[row * 32 + d]) - value).abs() < 2e-6);
                let expected = merged
                    .iter()
                    .zip(&wo[d * 32..])
                    .map(|(x, w)| x * f64::from(*w))
                    .sum::<f64>()
                    + f64::from(bias[d]);
                assert!((f64::from(z[row * 32 + d]) - expected).abs() < 2e-6);
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn shaped_decoder_attention(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let batch = Dim::dynamic(1..=2)?;
    let shape = (batch, 60, 64);
    let query = Input::new(shape)?;
    let key = Input::new(shape)?;
    let value = Input::new(shape)?;
    let scores = Tensor::input(&query).matmul(&Tensor::input(&key).swap_axes(1, 2)?)?;
    let context = (&scores * 0.125)
        .softmax(2)?
        .matmul(&Tensor::input(&value))?;
    let mut outputs = Outputs::new();
    let raw = outputs.request(&scores);
    let out = outputs.request(&context);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let mut q = query.reserve(device)?;
    let mut k = key.reserve(device)?;
    let mut v = value.reserve(device)?;
    let mut a = raw.reserve(device)?;
    let mut y = out.reserve(device)?;
    let before = ALLOCS.get();
    for n in [2, 1] {
        // Multiples of 1/64 below one keep all 64 products and their sum exact in f32.
        let data = |i: usize, step: usize| (((i * step + n * 13) % 127) as f32 - 63.) / 64.;
        q.fill([n, 60, 64], |i| data(i, 17))?;
        k.fill([n, 60, 64], |i| data(i, 31))?;
        v.fill([n, 60, 64], |i| data(i, 47))?;
        plan.run(&mut ws, (&q, &k, &v), [raw.bind(&mut a), out.bind(&mut y)])?;
        assert_eq!(a.shape(), Some([n, 60, 60]));
        assert_eq!(y.shape(), Some([n, 60, 64]));
        let (a, y) = (a.read()?, y.read()?);
        for row in 0..n * 60 {
            let first = row / 60 * 60;
            let exp: [f64; 60] = std::array::from_fn(|j| {
                let dot: f64 = (0..64)
                    .map(|d| {
                        f64::from(data(row * 64 + d, 17))
                            * f64::from(data((first + j) * 64 + d, 31))
                    })
                    .sum();
                assert_eq!(f64::from(a[row * 60 + j]), dot);
                (dot / 8.).exp()
            });
            let sum = exp.iter().sum::<f64>();
            for d in 0..64 {
                let weighted: f64 = exp
                    .iter()
                    .enumerate()
                    .map(|(j, e)| e * f64::from(data((first + j) * 64 + d, 47)))
                    .sum();
                assert!((f64::from(y[row * 64 + d]) - weighted / sum).abs() < 2e-6);
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

fn causal_attention(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let q = Dim::dynamic(1..=3)?;
    let k = Dim::dynamic(1..=3)?;
    let query = Input::new((q, 1, 2, 128))?;
    let key = Input::new((k, 1, 1, 128))?;
    let value = Input::new((k, 1, 1, 128))?;
    let qt = Tensor::input(&query).permute([1, 2, 0, 3])?;
    let kt = Tensor::input(&key).permute([1, 2, 3, 0])?;
    let vt = Tensor::input(&value).permute([1, 2, 0, 3])?;
    let scores = &qt.matmul(&kt)? * 0.25;
    let p = scores.mask_causal()?.softmax(3)?;
    let y = p.matmul(&vt)?;
    let mut ws = device.workspace()?;
    let mut qb = query.reserve(device)?;
    let mut kb = key.reserve(device)?;
    let mut vb = value.reserve(device)?;
    for request_p in [true, false] {
        let mut outputs = Outputs::new();
        let y = outputs.request(&y);
        let prob = request_p.then(|| outputs.request(&p));
        if device == tensil::Device::Scalar {
            // Two score tensors and one row reduction are live at the softmax subtraction.
            outputs = outputs.with_scratch_limit((2 * 18 + 6) * 4);
        }
        let plan = outputs.prepare(&mut ws)?;
        let mut result = y.reserve(device)?;
        let mut probs = prob.as_ref().map(|p| p.reserve(device)).transpose()?;
        let before = ALLOCS.get();
        for (rows, keys, last_key) in [
            (2, 3, 0.),
            (2, 2, 0.),
            (1, 3, 0.),
            (2, 3, f32::NAN),
            (2, 3, f32::INFINITY),
        ] {
            qb.fill([rows, 1, 2, 128], |i| if i % 128 == 0 { 1. } else { 0. })?;
            kb.fill([keys, 1, 1, 128], |i| if i == 256 { last_key } else { 0. })?;
            vb.fill([keys, 1, 1, 128], |i| match i / 128 {
                0 => 3.,
                1 => 9.,
                _ => [24., f32::NAN, f32::INFINITY, f32::NEG_INFINITY][i % 4],
            })?;
            let args = [query.bind(&qb), key.bind(&kb), value.bind(&vb)];
            if let (Some(prob), Some(buf)) = (&prob, &mut probs) {
                plan.run(&mut ws, args, [y.bind(&mut result), prob.bind(buf)])?;
                if keys == 2 {
                    assert_eq!(buf.read()?, &[1., 0., 0.5, 0.5, 1., 0., 0.5, 0.5]);
                } else if rows == 2 {
                    for head in buf.read()?.as_chunks::<6>().0 {
                        assert_eq!(&head[..3], &[0.5, 0.5, 0.]);
                    }
                }
            } else {
                plan.run(&mut ws, args, [y.bind(&mut result)])?;
            }
            assert_eq!(result.shape(), Some([1, 2, rows, 128]));
            for head in result.read()?.chunks_exact(rows * 128) {
                if keys == 2 {
                    assert!(head[..128].iter().all(|&v| v == 3.));
                    assert!(head[128..].iter().all(|&v| v == 6.));
                    continue;
                }
                if rows == 2 {
                    assert_eq!(head[0], 6.);
                    assert!(head[1..4].iter().all(|v| v.is_nan()));
                }
                let last = &head[(rows - 1) * 128..];
                if last_key.is_finite() {
                    assert!((last[0] - 12.).abs() < 2e-6);
                    assert!(last[1].is_nan());
                    assert_eq!(&last[2..4], &[f32::INFINITY, f32::NEG_INFINITY]);
                } else {
                    assert!(last.iter().all(|v| v.is_nan()));
                }
            }
        }
        qb.fill([3, 1, 2, 128], |_| 1.)?;
        kb.fill([2, 1, 1, 128], |_| 0.)?;
        vb.fill([2, 1, 1, 128], |_| 2.)?;
        if let (Some(prob), Some(buf)) = (&prob, &mut probs) {
            let err = plan.run(
                &mut ws,
                [query.bind(&qb), key.bind(&kb), value.bind(&vb)],
                [y.bind(&mut result), prob.bind(buf)],
            );
            assert!(matches!(
                err,
                Err(Error::Invalid(
                    "causal mask needs at least as many keys as queries"
                ))
            ));
            assert_eq!(buf.shape(), Some([1, 2, 2, 3]));
            assert_eq!(&buf.read()?[..3], &[0.5, 0.5, 0.]);
            assert_eq!(result.shape(), Some([1, 2, 2, 128]));
            assert_eq!(result.read()?[0], 6.);
        }
        assert_eq!(ALLOCS.get(), before);
    }
    assert!(Tensor::input(&Input::new([2])?).mask_causal().is_err());
    assert!(Tensor::input(&Input::new([3, 2])?).mask_causal().is_err());
    Ok(())
}

#[test]
fn causal_mask_preserves_dense_value_product() -> Result<(), Error> {
    causal_attention(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    causal_attention(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_causal_mask_preserves_dense_value_product() -> Result<(), Error> {
    causal_attention(tensil::Device::Cuda)
}

// The sink sits on a non-final axis of a dynamic key extent, so it cannot be concatenated
// in. Each column has its own sink; column 2 is fully masked and must give zeros.
fn sink_softmax(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let logits = Input::new((Dim::dynamic(1..=6)?, 3))?;
    let sink = Input::new((1, 3))?;
    assert!(Tensor::input(&logits)
        .softmax_sink(0, &Tensor::input(&logits))
        .is_err());
    assert!(Tensor::input(&Input::new((Dim::dynamic(1..=6)?, 1))?)
        .softmax_sink(0, &Tensor::input(&sink))
        .is_err());
    let mut outputs = Outputs::new();
    let p = outputs.request(&Tensor::input(&logits).softmax_sink(0, &Tensor::input(&sink))?);
    let mut ws = device.workspace()?;
    let plan = outputs.prepare(&mut ws)?;
    let (mut lb, mut sb, mut out) = (
        logits.reserve(device)?,
        sink.reserve(device)?,
        p.reserve(device)?,
    );
    let sinks = [-100f32, 3., -2.];
    sb.fill([1, 3], |i| sinks[i])?;
    for keys in [4, 1, 6] {
        let value = |i: usize| match i % 3 {
            2 => f32::NEG_INFINITY,
            c => (i / 3) as f32 * 0.75 - c as f32,
        };
        let before = ALLOCS.get();
        lb.fill([keys, 3], value)?;
        plan.run(
            &mut ws,
            [logits.bind(&lb), sink.bind(&sb)],
            [p.bind(&mut out)],
        )?;
        assert_eq!(ALLOCS.get(), before);
        assert_eq!(out.shape(), Some([keys, 3]));
        let got = out.read()?;
        for c in 0..3 {
            let xs: Vec<f64> = (0..keys).map(|r| f64::from(value(r * 3 + c))).collect();
            let s = f64::from(sinks[c]);
            let m = xs.iter().copied().fold(s, f64::max);
            let total = xs.iter().map(|x| (x - m).exp()).sum::<f64>() + (s - m).exp();
            for (r, x) in xs.iter().enumerate() {
                let want = (x - m).exp() / total;
                let v = f64::from(got[r * 3 + c]);
                assert!(
                    (v - want).abs() <= 1e-6,
                    "{keys} keys, row {r}, column {c}: {v} vs {want}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn softmax_sink_on_dynamic_keys() -> Result<(), Error> {
    sink_softmax(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    sink_softmax(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_softmax_sink_on_dynamic_keys() -> Result<(), Error> {
    sink_softmax(tensil::Device::Cuda)
}

fn append_rows(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, RowInput, RowProgram, Tensor};
    let prefix = Dim::dynamic(1..=4)?;
    let chunk = Input::new((Dim::dynamic(1..=2)?, 2))?;
    let rows = Tensor::input(&chunk);
    let mut outputs = Outputs::new();
    let (k, key) = rows.append_rows(prefix, &mut outputs)?;
    let source = RowInput::matrix(1..=2, 2)?;
    let indices = RowInput::matrix(1..=1, 1)?;
    let check = outputs.request(&RowProgram::new(&source)?.take_along(&indices)?);
    let (v, value) = (&rows * 2.).append_rows(prefix, &mut outputs)?;
    let observed = outputs.request(&(&k + &v)?);
    let positions =
        outputs.request(&Tensor::constant([4], &[0., 1., 2., 3.])?.narrow(0, 0, prefix)?);
    let mut ws = device.workspace()?;
    let mut other = Outputs::new();
    let _ = other.request(&k);
    assert!(other.prepare(&mut ws).is_err());
    let plan = outputs.prepare(&mut ws)?;
    let mut worker = device.workspace()?;
    plan.reserve_workspace(&mut worker)?;
    let mut direct = Outputs::new();
    let (_, dest) = rows.append_rows(prefix, &mut direct)?;
    let append = direct.with_scratch_limit(0).prepare(&mut ws)?;
    let mut x = chunk.reserve(device)?;
    let mut j = device.reserve_io::<u32>(1)?;
    let mut selected = device.reserve_io::<f32>(2)?;
    let mut y = observed.reserve(device)?;
    let mut pos = positions.reserve(device)?;
    let mut a = (key.reserve(device)?, value.reserve(device)?);
    let mut b = (key.reserve(device)?, value.reserve(device)?);
    let mut short = Input::<2>::new([2, 2])?.reserve(device)?;
    b.0.fill([1, 2], |i| 31. + i as f32)?;
    b.1.fill([1, 2], |i| -1. - i as f32)?;
    let before = ALLOCS.get();
    macro_rules! step {
        ($seq:ident, $n:expr, $start:expr, $index:expr) => {{
            x.fill([$n, 2], |i| $start + i as f32)?;
            j.fill(1, |_| $index)?;
            plan.run(
                &mut ws,
                [chunk.bind(&x), source.bind_arg(&x), indices.bind_arg(&j)],
                [
                    observed.bind(&mut y),
                    positions.bind(&mut pos),
                    check.bind(&mut selected),
                    value.bind(&mut $seq.1),
                    key.bind(&mut $seq.0),
                ],
            )
        }};
    }
    step!(a, 2, 1., 0)?;
    assert_eq!(pos.read()?, &[0., 1.]);
    assert_eq!(y.read()?, &[3., 6., 9., 12.]);
    std::mem::swap(&mut ws, &mut worker);
    step!(b, 1, -4., 0)?;
    assert_eq!(y.read()?, &[30., 30., -12., -9.]);
    assert_eq!(
        step!(a, 1, 99., 2),
        Err(Error::Invalid("row index out of bounds"))
    );
    assert_eq!(a.0.shape(), Some([2, 2]));
    assert_eq!(a.0.read()?, &[1., 2., 3., 4.]);
    assert_eq!(a.1.read()?, &[2., 4., 6., 8.]);
    assert_eq!(selected.shape(), None);
    assert_eq!(
        append.run(&mut ws, [chunk.bind(&x)], [dest.bind(&mut y)]),
        Err(Error::Invalid(
            "clear or refill invalidated append destination"
        ))
    );
    y.clear();
    append.run(&mut ws, [chunk.bind(&x)], [dest.bind(&mut y)])?;
    assert_eq!(y.read()?, &[99., 100.]);
    step!(a, 1, 5., 1)?;
    assert_eq!(pos.read()?, &[0., 1., 2.]);
    assert_eq!(y.read()?, &[3., 6., 9., 12., 15., 18.]);
    assert!(step!(a, 2, 50., 0).is_err());
    assert_eq!(y.shape(), Some([3, 2]));
    assert_eq!(a.0.read()?, &[1., 2., 3., 4., 5., 6.]);
    short.fill([2, 2], |_| -7.)?;
    std::mem::swap(&mut short, &mut b.1);
    assert_eq!(
        step!(b, 1, 10., 0),
        Err(Error::Capacity {
            needed: 6,
            available: 4
        })
    );
    assert_eq!(b.1.read()?, &[-7.; 4]);
    assert_eq!(y.read()?, &[3., 6., 9., 12., 15., 18.]);
    b.1.clear();
    assert!(step!(b, 1, 10., 0).is_err());
    assert_eq!(b.0.read()?, &[31., 32., -4., -3.]);
    assert_eq!(b.1.shape(), None);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn prepared_append_rows() -> Result<(), Error> {
    append_rows(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    append_rows(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_prepared_append_rows() -> Result<(), Error> {
    append_rows(tensil::Device::Cuda)
}

fn cache_rows(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    let slot = Input::new((Dim::dynamic(1..=4)?, 2))?;
    let mut cache = slot.reserve(device)?;
    let mut ws = device.workspace()?;
    let mut outputs = Outputs::new();
    let copy = outputs.request(&Tensor::input(&slot));
    let plan = outputs.prepare(&mut ws)?;
    let mut dst = copy.reserve(device)?;
    cache.write_rows(0, &TensorView::view(&[1., 2., 3., 4., 5., 6.], [3, 2])?)?;
    plan.run(&mut ws, [slot.bind(&cache)], [copy.bind(&mut dst)])?;
    // Patch a device result before its first host read.
    dst.write_rows(3, &TensorView::view_rows(&[[7., 8.]]))?;
    dst.write_rows(1, &TensorView::view_rows(&[[30., 40.]]))?;
    let invalid = TensorView::view_rows(&[[99., 99.]]);
    assert!(dst.write_rows(4, &invalid).is_err());
    assert!(dst.write_rows(5, &invalid).is_err());
    assert!(dst.write_rows(0, &TensorView::view_rows(&[[0.]])).is_err());
    plan.run(&mut ws, [slot.bind(&dst)], [copy.bind(&mut cache)])?;
    assert_eq!(cache.view()?.shape(), [4, 2]);
    assert_eq!(cache.read()?, &[1., 2., 30., 40., 5., 6., 7., 8.]);
    Ok(())
}

#[cfg(tensil_metal)]
#[test]
fn metal_matmul_terminal_product() -> Result<(), Error> {
    use tensil::{Device, Input, Outputs, Tensor};
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    // The M5 validation failure affected only a few of the 98,304 SIMD groups.
    for width in [128, 129] {
        let qi = Input::new((512, 2, 6, width))?;
        let ki = Input::new((512, 2, 1, width))?;
        let q = Tensor::input(&qi).permute([1, 2, 0, 3])?;
        let k = Tensor::input(&ki).permute([1, 2, 3, 0])?;
        let mut outputs = Outputs::new();
        let dots = outputs.request(&q.matmul(&k)?);
        let plan = outputs.with_scratch_limit(0).prepare(&mut ws)?;
        let (mut qb, mut kb, mut out) = (
            qi.reserve(device)?,
            ki.reserve(device)?,
            dots.reserve(device)?,
        );
        kb.fill([512, 2, 1, width], |i| (i + 1) as f32)?;
        for feature in [width - 2, width - 1] {
            qb.fill([512, 2, 6, width], |i| f32::from(i % width == feature))?;
            plan.run(&mut ws, [qi.bind(&qb), ki.bind(&kb)], [dots.bind(&mut out)])?;
            assert_eq!(out.shape(), Some([2, 6, 512, 512]));
            for (i, &score) in out.read()?.iter().enumerate() {
                let head = i / (512 * 512);
                let key = i % 512;
                let tag = (key * 2 + head / 6) * width + feature + 1;
                assert_eq!(
                    score, tag as f32,
                    "width {width}, feature {feature}, score {i}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn prepared_computed_matmul() -> Result<(), Error> {
    computed_matmul(tensil::Device::Scalar)?;
    cache_rows(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    {
        computed_matmul(tensil::Device::Metal)?;
        cache_rows(tensil::Device::Metal)?;
    }
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_computed_matmul() -> Result<(), Error> {
    computed_matmul(tensil::Device::Cuda)?;
    cache_rows(tensil::Device::Cuda)
}

#[test]
fn tensor_constant_checks_shape_and_exact_length() {
    use tensil::Tensor;
    assert!(Tensor::constant([2, 3], &[1u8; 5]).is_err());
    assert!(Tensor::constant([2, 3], &[1u8; 7]).is_err());
    assert!(Tensor::constant_owned([2, 3], vec![1u8; 5]).is_err());
    assert!(Tensor::<0>::constant([], &[]).is_err());
    assert!(Tensor::<1>::constant([0], &[]).is_err());
    assert!(Tensor::<2>::constant([usize::MAX, 2], &[]).is_err());
}

fn tensor_constants(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Dim, Input, Outputs, Tensor};
    fn shareable<T: Send + Sync>(_: &T) {}
    let (scale, bias) = {
        let mut source = vec![2., -3., 4.];
        let scale = Tensor::constant([3], &source)?;
        source.copy_from_slice(&[1., 5., -2.]);
        let bias = Tensor::constant_owned([3], source)?;
        (scale, bias)
    };
    shareable(&scale);
    let mut ws = device.workspace()?;
    let mut outputs = Outputs::new();
    let product = scale.mul(&bias)?;
    let p = outputs.request(&product);
    let y = outputs.request(&scale.add(&product)?);
    let tag = outputs.request(&Tensor::constant([], &[0xfedcu16])?);
    let fixed = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    shareable(&fixed);
    drop(product);

    let x = Input::new((Dim::dynamic(1..=3)?, 3))?;
    let mut outputs = Outputs::new();
    let affine = outputs.request(&Tensor::input(&x).mul(&scale)?.add(&bias)?);
    drop((scale, bias));
    let mixed = outputs.prepare(&mut ws)?;
    let (mut a, mut b, mut t) = (p.reserve(device)?, y.reserve(device)?, tag.reserve(device)?);
    let (mut input, mut out) = (x.reserve(device)?, affine.reserve(device)?);

    let before = ALLOCS.get();
    for n in [3, 1, 2] {
        fixed.run(
            &mut ws,
            [],
            [tag.bind(&mut t), y.bind(&mut b), p.bind(&mut a)],
        )?;
        assert_eq!(a.read()?, &[2., -15., -8.]);
        assert_eq!(b.read()?, &[4., -18., -4.]);
        assert_eq!(t.shape(), Some([]));
        assert_eq!(t.read()?, &[0xfedc]);
        input.fill([n, 3], |i| (i + n) as f32)?;
        mixed.run(&mut ws, [x.bind(&input)], [affine.bind(&mut out)])?;
        assert_eq!(out.shape(), Some([n, 3]));
        for (i, &v) in out.read()?.iter().enumerate() {
            assert_eq!(
                v,
                (i + n) as f32 * [2., -3., 4.][i % 3] + [1., 5., -2.][i % 3]
            );
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn scalar_tensor_constants() -> Result<(), Error> {
    tensor_constants(tensil::Device::Scalar)
}

#[cfg(tensil_metal)]
#[test]
fn metal_tensor_constants() -> Result<(), Error> {
    tensor_constants(tensil::Device::Metal)
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_tensor_constants() -> Result<(), Error> {
    tensor_constants(tensil::Device::Cuda)
}

fn independent_row_extents(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Reduce, RowInput, RowOutputs, RowProgram, Unary};
    let mut ws = device.workspace()?;
    let q = RowInput::matrix(1..=2, 2)?;
    let k = RowInput::matrix(1..=5, 3)?;
    let qs = RowProgram::new(&q)?.reduce(Reduce::Sum);
    let ks = RowProgram::new(&k)?.unary(Unary::Abs).reduce(Reduce::Sum);
    let mut requests = RowOutputs::new();
    let q_sum = requests.request(&qs);
    let k_sum = requests.request(&ks);
    let plan = requests.with_scratch_limit(60).prepare(&mut ws)?;
    let mut query = device.reserve_io(4)?;
    let mut key = device.reserve_io(15)?;
    let mut a = device.reserve_io(2)?;
    let mut b = device.reserve_io(5)?;
    let before = ALLOCS.get();
    for (m, n) in [(1, 5), (2, 2), (1, 3)] {
        query.fill(m * 2, |i| (i + 1) as f32)?;
        key.fill(n * 3, |i| -(i as f32) - 1.)?;
        plan.run_bound_into(
            &mut ws,
            [k.bind_arg(&key), q.bind_arg(&query)],
            [k_sum.bind(&mut b), q_sum.bind(&mut a)],
        )?;
        assert_eq!(a.read()?, &[3., 7.][..m]);
        assert_eq!(b.read()?, &[6., 15., 24., 33., 42.][..n]);
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn prepared_row_outputs() -> Result<(), Error> {
    independent_row_extents(tensil::Device::Scalar)?;
    row_outputs(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    {
        independent_row_extents(tensil::Device::Metal)?;
        row_outputs(tensil::Device::Metal)?;
    }
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_row_outputs() -> Result<(), Error> {
    independent_row_extents(tensil::Device::Cuda)?;
    row_outputs(tensil::Device::Cuda)
}

fn row_bank(device: tensil::Device) -> Result<(), Error> {
    use tensil::{
        Dim, IndexedLinear, Input, Linear, MxFp4, Outputs, RowInput, RowOutputs, RowProgram, Tensor,
    };
    let mut ws = device.workspace()?;
    let dense = IndexedLinear::prepare(vec![
        Linear::from_rows(vec![[2., 1.], [1., -1.]])?,
        Linear::from_rows(vec![[1., -2.], [3., 1.]])?,
        Linear::from_rows(vec![[1., 0.], [0., 1.]])?,
    ])?;
    let tokens = Dim::dynamic(1..=2)?;
    let slot = Input::new((tokens, 2))?;
    let x = Tensor::input(&slot);
    let router = Linear::from_rows(vec![[1., 0.], [0., 1.], [-1., 0.]])?;
    let scores = (&x.project(&router)? + &Tensor::constant([3], &[0., 0., -0.5])?)?;
    let ids = scores.topk_indices(1, 2)?;
    let shared = x.reshape((tokens, 1, 2))?;
    for bad in [(tokens, 1, 1), (tokens, 3, 2), (Dim::dynamic(1..=2)?, 1, 2)] {
        let input = Tensor::input(&Input::new(bad)?);
        assert!(input.indexed_project(&dense, &ids).is_err());
    }
    let dynamic_routes = Input::new((tokens, Dim::dynamic(1..=2)?))?;
    assert!(shared
        .indexed_project(&dense, &Tensor::input(&dynamic_routes))
        .is_err());
    let up = shared.indexed_project(&dense, &ids)?;
    let bias = Linear::from_rows(vec![[3., 8.], [11., -4.], [5., -6.]])?;
    let parts = (&up.indexed_project(&dense, &ids)? + &ids.embedding(&bias)?)?;
    let weights = scores
        .take_along(1, &ids)?
        .softmax(1)?
        .reshape((tokens, 1, 2))?;
    let mut outputs = Outputs::new();
    let down = outputs.request(&parts);
    let sum = outputs.request(&weights.matmul(&parts)?.reshape((tokens, 2))?);
    let plan = outputs.prepare(&mut ws)?;
    let (mut src, mut dst) = (slot.reserve(device)?, down.reserve(device)?);
    let mut combined = sum.reserve(device)?;
    let before = ALLOCS.get();
    for n in [1, 2, 1] {
        src.fill([n, 2], |i| [2., -1., -3., 4.][i])?;
        plan.run(
            &mut ws,
            [slot.bind(&src)],
            [down.bind(&mut dst), sum.bind(&mut combined)],
        )?;
        assert_eq!(dst.shape(), Some([n, 2, 2]));
        let parts = [[12., 8., 5., 13.], [10., -42., 2., -2.]];
        assert_eq!(dst.read()?, &parts.as_flattened()[..4 * n]);
        assert_eq!(combined.shape(), Some([n, 2]));
        let values = combined.read()?;
        assert_eq!(values.len(), 2 * n);
        for row in 0..n {
            let odds = [3.0_f64, 1.5][row].exp();
            for j in 0..2 {
                let [a, b] = [parts[row][j], parts[row][2 + j]].map(f64::from);
                let expected = (odds * a + b) / (odds + 1.);
                assert!((f64::from(values[2 * row + j]) - expected).abs() < 5e-6);
            }
        }
    }
    assert_eq!(ALLOCS.get(), before);

    let xslot = RowInput::matrix(1..=2, 2)?;
    let ids = RowInput::matrix(1..=1, 3)?;
    let xrow = RowProgram::new(&xslot)?;
    let up = xrow.indexed_project(&dense, &ids)?;
    let down = up.indexed_project(&dense, &ids)?;
    let mut outputs = RowOutputs::new();
    let up = outputs.request(&up);
    let down = outputs.request(&down);
    let plan = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    let mut x = device.reserve_io(4)?;
    let mut j = device.reserve_io(3)?;
    let mut a = device.reserve_io(12)?;
    let mut b = device.reserve_io(12)?;
    x.fill(4, |i| [2., -1., -3., 4.][i])?;
    let before = ALLOCS.get();
    for bad in [false, true, false] {
        j.fill(3, |i| [1u32, 0, if bad { 3 } else { 1 }][i])?;
        let result = plan.run_bound_into(
            &mut ws,
            [ids.bind_arg(&j), xslot.bind_arg(&x)],
            [up.bind(&mut a), down.bind(&mut b)],
        );
        if bad {
            assert_eq!(result, Err(Error::Invalid("row index out of bounds")));
            assert!(a.read()?.is_empty() && b.read()?.is_empty());
        } else {
            result?;
            assert_eq!(
                a.read()?,
                &[4., 5., 3., 3., 4., 5., -11., -5., -2., -7., -11., -5.]
            );
            assert_eq!(
                b.read()?,
                &[-6., 17., 9., 0., -6., 17., -1., -38., -11., 5., -1., -38.]
            );
        }
    }
    assert_eq!(ALLOCS.get(), before);

    let packed = |byte, scale| {
        let mut codes = vec![0; 32];
        codes[0] = 0x02;
        codes[31] = byte;
        MxFp4::from_parts([1, 64], codes, vec![127, scale]).map(Linear::from)
    };
    let mx = IndexedLinear::prepare(vec![packed(0x21, 128)?, packed(0x4a, 126)?])?;
    let hslot = RowInput::matrix(1..=2, 128)?;
    let routes = xrow.argsort(true);
    let h = RowProgram::new(&hslot)?.indexed_project(&mx, &routes)?;
    let mut outputs = RowOutputs::new();
    let routes = outputs.request(&routes);
    let h = outputs.request(&h);
    let pair = outputs.with_scratch_limit(0).prepare(&mut ws)?;
    let mut hidden = device.reserve_io(256)?;
    let mut order = device.reserve_io(4)?;
    hidden.fill(256, |i| match i % 64 {
        0 => (i / 64 + 1) as f32,
        62 => 4.,
        63 => 3.,
        _ => 0.,
    })?;
    let before = ALLOCS.get();
    pair.run_bound_into(
        &mut ws,
        [hslot.bind_arg(&hidden), xslot.bind_arg(&x)],
        [routes.bind(&mut order), h.bind(&mut b)],
    )?;
    assert_eq!(order.read()?, &[0, 1, 1, 0]);
    assert_eq!(b.read()?, &[11., 3., 4., 14.]);
    assert_eq!(ALLOCS.get(), before);

    let columns = RowInput::matrix(1..=1, 2)?;
    let routes = xrow.take_along(&columns)?.argsort(true);
    let h = RowProgram::new(&hslot)?.indexed_project(&mx, &routes)?;
    let mut outputs = RowOutputs::new();
    let routes = outputs.request(&routes);
    let h = outputs.request(&h);
    let pair = outputs.prepare(&mut ws)?;
    let before = ALLOCS.get();
    for first in [2, 1] {
        j.fill(2, |i| [first, 0][i])?;
        let result = pair.run_bound_into(
            &mut ws,
            [
                columns.bind_arg(&j),
                xslot.bind_arg(&x),
                hslot.bind_arg(&hidden),
            ],
            [routes.bind(&mut order), h.bind(&mut b)],
        );
        if first == 2 {
            assert_eq!(result, Err(Error::Invalid("row index out of bounds")));
            assert!(order.read()?.is_empty() && b.read()?.is_empty());
        } else {
            result?;
            assert_eq!(order.read()?, &[1, 0, 0, 1]);
            assert_eq!(b.read()?, &[2., 12., 13., 5.]);
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn prepared_row_bank() -> Result<(), Error> {
    row_bank(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    row_bank(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_row_bank() -> Result<(), Error> {
    row_bank(tensil::Device::Cuda)
}

fn row_selection(device: tensil::Device) -> Result<(), Error> {
    use tensil::{RowInput, RowProgram, Scatter};
    let mut ws = device.workspace()?;
    let slot = RowInput::matrix(1..=3, 6)?;
    let row = RowProgram::new(&slot)?;
    let mut x = device.reserve_io(18)?;
    let mut y = device.reserve_io(18)?;
    let mut ids = device.reserve_io(18)?;
    let tiny = f32::from_bits(1);
    let nan = f32::from_bits(0xffc01234);
    let data = [nan, -0., 2., tiny, 0., f32::NAN, 0., -0., 4., 4., -0., 4.];
    x.fill(12, |i| data[i])?;
    let (values, counts) = row.unique(4, -9.)?;
    let values = values.prepare(&mut ws, usize::MAX)?;
    let counts = counts.prepare(&mut ws, usize::MAX)?;
    let before = ALLOCS.get();
    values.run_into(&mut ws, &x, &mut y)?;
    counts.run_into(&mut ws, &x, &mut ids)?;
    assert_eq!(ids.read()?, &[5, 2]);
    assert!(y
        .read()?
        .iter()
        .map(|v| v.to_bits())
        .eq([-0., tiny, 2., nan, 0., 4., -9., -9.].map(f32::to_bits)));
    assert_eq!(ALLOCS.get(), before);
    let queries = RowInput::matrix(1..=1, 5)?;
    let mut q = device.reserve_io(5)?;
    q.fill(5, |i| [-tiny, 0., tiny, 1., nan][i])?;
    for (right, expect) in [
        (false, [0, 0, 2, 3, 4, 0, 0, 3, 3, 6]),
        (true, [0, 2, 3, 3, 6, 0, 3, 3, 3, 6]),
    ] {
        row.sort(false)?
            .searchsorted(&queries, right)?
            .prepare(&mut ws, usize::MAX)?
            .run_bound_into(&mut ws, [slot.bind_arg(&x), queries.bind_arg(&q)], &mut ids)?;
        assert_eq!(ids.read()?, &expect);
    }
    row.partition(3)?
        .prepare(&mut ws, usize::MAX)?
        .run_into(&mut ws, &x, &mut y)?;
    assert_eq!((y.read()?[3], y.read()?[9]), (2., 4.));
    assert!(row.argpartition(6).is_err());
    x.fill(12, |i| i as f32)?;
    let mask = RowInput::matrix(1..=3, 6)?;
    let updates = RowInput::matrix(1..=3, 2)?;
    let mut m = device.reserve_io(18)?;
    let mut u = device.reserve_io(6)?;
    m.fill(12, |i| [0u8, 255, 3, 0, 1, 0, 0, 0, 0, 128, 0, 0][i])?;
    u.fill(4, |i| [10., 20., 30., 40.][i])?;
    let p = row.masked_scatter(&mask, &updates)?.prepare(&mut ws, 0)?;
    let before = ALLOCS.get();
    p.run_bound_into(
        &mut ws,
        [mask.bind_arg(&m), updates.bind_arg(&u), slot.bind_arg(&x)],
        &mut y,
    )?;
    assert_eq!(
        y.read()?,
        &[0., 10., 20., 3., 4., 5., 6., 7., 8., 30., 10., 11.]
    );
    assert_eq!(ALLOCS.get(), before);
    for (op, expected) in [
        (Scatter::Replace, [20., 10., 40., 30.]),
        (Scatter::Add, [23., 15., 49., 41.]),
        (Scatter::Product, [60., 50., 360., 330.]),
        (Scatter::Minimum, [3., 5., 9., 11.]),
        (Scatter::Maximum, [20., 10., 40., 30.]),
    ] {
        row.slice_update(op, 5, -2, &updates)?
            .prepare(&mut ws, 0)?
            .run_bound_into(&mut ws, [updates.bind_arg(&u), slot.bind_arg(&x)], &mut y)?;
        let result = y.read()?;
        assert_eq!([result[3], result[5], result[9], result[11]], expected);
        for i in [0, 1, 2, 4, 6, 7, 8, 10] {
            assert_eq!(result[i], i as f32);
        }
    }
    assert!(row.slice_update(Scatter::Add, 0, -1, &updates).is_err());
    assert!(row.masked_scatter(&updates, &updates).is_err());
    Ok(())
}

#[test]
fn prepared_row_selection() -> Result<(), Error> {
    row_selection(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    row_selection(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_row_selection() -> Result<(), Error> {
    row_selection(tensil::Device::Cuda)
}

fn row_norms(device: tensil::Device) -> Result<(), Error> {
    use tensil::{Norm, RowInput, RowProgram};
    let mut ws = device.workspace()?;
    let row = RowProgram::new(&RowInput::matrix(1..=2, 6)?)?;
    let mut x = device.reserve_io(12)?;
    let mut y = device.reserve_io(12)?;
    let big = 2f32.powi(100);
    let ulp = 2f32.powi(77);
    let vals = [
        0.,
        -0.,
        0.,
        big,
        big + ulp,
        big + 4. * ulp,
        f32::MAX,
        -f32::MAX,
        f32::MAX,
        0.125,
        -0.25,
        0.375,
    ];
    x.fill(12, |i| vals[i])?;
    for group in [3, 6] {
        for op in [Norm::Centered, Norm::Rms, Norm::L2] {
            let p = row.normalize(op, group, 0.5)?.prepare(&mut ws, 0)?;
            let before = ALLOCS.get();
            p.run_into(&mut ws, &x, &mut y)?;
            for (v, got) in vals.chunks_exact(group).zip(y.read()?.chunks_exact(group)) {
                let mean = if op == Norm::Centered {
                    v.iter().map(|&z| f64::from(z)).sum::<f64>() / group as f64
                } else {
                    0.
                };
                let ss = v
                    .iter()
                    .map(|&z| (f64::from(z) - mean).powi(2))
                    .sum::<f64>();
                let denom = if op == Norm::L2 {
                    ss.sqrt().max(0.5)
                } else {
                    (ss / group as f64 + 0.5).sqrt()
                };
                for (&value, &g) in v.iter().zip(got) {
                    let want = ((f64::from(value) - mean) / denom) as f32;
                    if want == 0. {
                        assert_eq!(g.to_bits(), want.to_bits(), "{op:?} group {group}");
                    } else {
                        assert!(
                            (g - want).abs() <= 3e-6 * want.abs().max(1e-30),
                            "{op:?} group {group}: {g} vs {want}"
                        );
                    }
                }
            }
            assert_eq!(ALLOCS.get(), before);
        }
    }
    let a = 2f32.powi(28);
    let b = 2f32.powi(60);
    x.fill(6, |i| [a, -a, 1., b, 1., -b][i])?;
    row.normalize(Norm::Centered, 3, 0.5)?
        .prepare(&mut ws, 0)?
        .run_into(&mut ws, &x, &mut y)?;
    for (at, scale) in [(2, a), (4, b)] {
        // Each group sums to one, even when the unit is between cancelling large terms.
        let want = (2. / 3.) / ((2. * f64::from(scale).powi(2) + 2. / 3.) / 3. + 0.5).sqrt();
        let got = f64::from(y.read()?[at]);
        assert!(
            (got / want - 1.).abs() < 3e-6,
            "centered coordinate: {got} vs {want}"
        );
    }
    for (group, eps) in [(0, 1.), (4, 1.), (3, 0.), (3, -1.), (3, f32::NAN)] {
        assert!(row.normalize(Norm::Rms, group, eps).is_err());
    }
    let width = 1536;
    let wide = RowProgram::new(&RowInput::matrix(1..=2, width)?)?
        .normalize(Norm::Rms, width, 0.25)?
        .prepare(&mut ws, 0)?;
    let mut x = device.reserve_io(2 * width)?;
    let mut y = device.reserve_io(2 * width)?;
    for (pass, rows) in [1, 2, 1, 1, 1, 1].into_iter().enumerate() {
        let value = |i: usize| {
            let sign = if (i / 32).is_multiple_of(2) { 1. } else { -1. };
            let magnitude = match i % 32 {
                24..=31 => 1.,
                0..=7 => 0.5,
                _ => 0.,
            };
            match (pass, i) {
                (3, _) => sign * 0.,
                (4, 1535) => f32::NAN,
                (5, 0) => f32::NEG_INFINITY,
                (5, 1535) => f32::INFINITY,
                _ if i >= width || pass == 2 => -2. * sign * magnitude,
                _ => sign * magnitude,
            }
        };
        x.fill(rows * width, value)?;
        wide.run_into(&mut ws, &x, &mut y)?;
        assert_eq!(y.read()?.len(), rows * width);
        for (r, got) in y.read()?.chunks_exact(width).enumerate() {
            let input = (r * width..(r + 1) * width).map(|i| f64::from(value(i)));
            let rms = (input.clone().map(|v| v * v).sum::<f64>() / width as f64 + 0.25).sqrt();
            for (v, &actual) in input.zip(got) {
                let want = (v / rms) as f32;
                if want.is_nan() {
                    assert!(actual.is_nan());
                } else if want == 0. || rms == 0.75 {
                    assert_eq!(actual.to_bits(), want.to_bits());
                } else {
                    assert!((actual - want).abs() <= 3e-6 * want.abs());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn prepared_row_norms() -> Result<(), Error> {
    row_norms(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    row_norms(tensil::Device::Metal)?;
    Ok(())
}

#[test]
#[cfg(any(tensil_cuda, tensil_metal))]
#[cfg_attr(tensil_cuda, ignore = "requires a physical CUDA device")]
fn multirow_rms_matches_independent_groups() -> Result<(), Error> {
    use tensil::{Device, Norm, RowInput, RowProgram};
    #[cfg(tensil_cuda)]
    let device = Device::Cuda;
    #[cfg(tensil_metal)]
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    let width = 1536;
    let eps = f32::from_bits(1);
    let plan = |rows, cols, ws: &mut _| {
        RowProgram::new(&RowInput::matrix(rows..=rows, cols)?)?
            .normalize(Norm::Rms, width, eps)?
            .prepare(ws, 0)
    };
    let two = plan(2, width, &mut ws)?;
    let grouped = plan(1, 2 * width, &mut ws)?;
    let mut x = device.reserve_io(2 * width)?;
    let mut y = device.reserve_io(2 * width)?;
    let mut reference = device.reserve_io(2 * width)?;
    for special in [0., f32::INFINITY, f32::NAN, f32::MAX] {
        x.fill(2 * width, |i| match i {
            _ if i >= width => {
                if i % 2 == 0 {
                    1e-22
                } else {
                    -2e-22
                }
            }
            1535 => special,
            1 if special == f32::MAX => -1.,
            _ if i % 2 == 0 => 0.,
            _ => -0.,
        })?;
        two.run_into(&mut ws, &x, &mut y)?;
        grouped.run_into(&mut ws, &x, &mut reference)?;
        for (&actual, &expected) in y.read()?.iter().zip(reference.read()?) {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_row_norms() -> Result<(), Error> {
    row_norms(tensil::Device::Cuda)
}

fn row_scans(device: tensil::Device) -> Result<(), Error> {
    use tensil::{RowInput, RowProgram, Scan::*, Unary};

    let mut ws = device.workspace()?;
    let slot = RowInput::matrix(1..=1, 4)?;
    let mut x = device.reserve_io(4)?;
    let mut y = device.reserve_io::<f32>(4)?;
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let tiny = f32::from_bits(1);
    for (op, reverse, inclusive, values, expected) in [
        (
            Sum,
            false,
            true,
            [16777216., 1., -16777216., 1.],
            [16777216., 16777216., 0., 1.],
        ),
        (
            Product,
            true,
            false,
            [2., -3., 4., -0.5],
            [6., -2., -0.5, 1.],
        ),
        (Minimum, false, true, [0., -0., nan, 2.], [0., 0., nan, nan]),
        (
            Maximum,
            false,
            true,
            [-0., 0., tiny, -tiny],
            [-0., 0., tiny, tiny],
        ),
        (
            Minimum,
            true,
            false,
            [nan, -tiny, 0., -0.],
            [-tiny, -0., -0., inf],
        ),
        (Maximum, true, false, [0., nan, 2., 1.], [nan, 2., 1., -inf]),
        (
            LogAddExp,
            false,
            false,
            [1000., 1000., -inf, nan],
            [
                -inf,
                1000.,
                (1000. + 2f64.ln()) as f32,
                (1000. + 2f64.ln()) as f32,
            ],
        ),
        (
            LogAddExp,
            true,
            true,
            [nan, inf, -inf, -inf],
            [nan, inf, -inf, -inf],
        ),
        (
            LogAddExp,
            false,
            false,
            [-0., -inf, -100., 1.],
            [-inf, -0., -0., f32::from_bits(27)],
        ),
    ] {
        let plan = RowProgram::new(&slot)?
            .scan(op, reverse, inclusive)
            .prepare(&mut ws, 0)?;
        let before = ALLOCS.get();
        x.fill(4, |i| values[i])?;
        plan.run_into(&mut ws, &x, &mut y)?;
        for (&got, want) in y.read()?.iter().zip(expected) {
            if want.is_nan() {
                assert!(got.is_nan(), "{op:?}: {got}");
            } else if op == LogAddExp && want.is_normal() {
                assert!((got - want).abs() <= 0.000062, "{op:?}: {got} vs {want}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "{op:?}");
            }
        }
        assert_eq!(ALLOCS.get(), before);
    }

    const W: usize = 257;
    let slot = RowInput::matrix(1..=5, W)?;
    let plan = RowProgram::new(&slot)?
        .unary(Unary::Neg)
        .scan(Sum, true, false)
        .unary(Unary::Neg)
        .prepare(&mut ws, 2 * 5 * W * 4)?;
    let mut x = device.reserve_io(5 * W)?;
    let mut y = device.reserve_io(5 * W)?;
    let before = ALLOCS.get();
    for rows in [3, 1, 5, 2] {
        x.fill(rows * W, |i| (i / W + rows) as f32)?;
        plan.run_into(&mut ws, &x, &mut y)?;
        let data = y.read()?;
        assert_eq!(data.len(), rows * W);
        for (i, &v) in data.iter().enumerate() {
            assert_eq!(v, ((W - 1 - i % W) * (i / W + rows)) as f32);
        }
    }
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn prepared_row_scans() -> Result<(), Error> {
    row_scans(tensil::Device::Scalar)?;
    #[cfg(tensil_metal)]
    row_scans(tensil::Device::Metal)?;
    Ok(())
}

#[cfg(tensil_cuda)]
#[test]
#[ignore = "requires a physical CUDA device"]
fn cuda_row_scans() -> Result<(), Error> {
    row_scans(tensil::Device::Cuda)
}

#[test]
fn compare_and_select_strided_rows() -> Result<(), Error> {
    use tensil::Comparison::*;
    let before = ALLOCS.get();
    let x = TensorView::view_rows(&[[-0., f32::NAN], [-2., 3.]]).transpose();
    let zero = TensorView::view(&[0.], [])?.broadcast_to([2, 2])?;
    let mut mask = [true; 5];
    for (op, bits) in [
        (Equal, [true, false, false, false]),
        (NotEqual, [false, true, true, true]),
        (Less, [false, true, false, false]),
        (LessEqual, [true, true, false, false]),
        (Greater, [false, false, false, true]),
        (GreaterEqual, [true, false, false, true]),
    ] {
        x.compare_into(&zero, op, &mut mask)?;
        assert_eq!(mask[..4], bits);
    }
    let yes = TensorView::from_slice(&[7u32, 11], [2, 1])?.broadcast_to([2, 2])?;
    let no = TensorView::from_slice(&[3u32, 5], [2])?.broadcast_to([2, 2])?;
    let pick = TensorView::from_slice(&mask[..4], [2, 2])?;
    let mut out = [99; 5];
    pick.select_into(&yes, &no, &mut out)?;
    assert_eq!(out, [7, 5, 3, 11, 99]);
    assert!(pick
        .select_into(&yes, &no.narrow(1, 0, 1)?, &mut out)
        .is_err());
    assert!(pick.select_into(&yes, &no, &mut out[..3]).is_err());
    assert_eq!(out, [7, 5, 3, 11, 99]);
    assert!(mask[4]);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn swiglu_preserves_the_negative_tail() -> Result<(), Error> {
    let gates = [-95., -2., -0., 3., 98.];
    let up = [-3., 7., 0.25, -2., 1.5];
    let mut out = [42.; 6];
    TensorView::view(&gates, [5])?.swiglu_into(&TensorView::view(&up, [5])?, &mut out)?;
    for ((&y, gate), u) in out.iter().zip(gates).zip(up) {
        let x = f64::from(gate);
        let expected = (x / (1.0 + (-x).exp()) * f64::from(u)) as f32;
        assert_eq!(y.is_sign_negative(), expected.is_sign_negative());
        assert!((y - expected).abs() <= 2e-6 * expected.abs() + 3e-43);
    }
    assert_eq!(out[5], 42.);
    Ok(())
}

#[test]
fn channel_groups_normalize_each_strided_sample_separately() -> Result<(), Error> {
    use tensil::group_norm_into;
    let x = TensorView::view(
        &[
            1., 5., 90., 90., 3., 7., 90., 90., 31., 27., 5., 1., 29., 25., 3., -1.,
        ],
        [2, 2, 4],
    )?
    .permute([0, 2, 1])?;
    let (weights, bias) = ([3., 6., -3., 0.], [1., -2., 7., 3.]);
    let mut out = [-99.; 17];
    let before = ALLOCS.get();
    assert!(group_norm_into(&x, 3, &weights, &bias, 4., &mut out).is_err());
    assert_eq!(out, [-99.; 17]);
    group_norm_into(&x, 2, &weights, &bias, 4., &mut out)?;
    assert_eq!(
        out,
        [-2., 0., 0., 4., 7., 7., 3., 3., 4., 2., -4., -8., 4., 6., 3., 3., -99.]
    );
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn concat_joins_inner_axes_without_assuming_contiguity() -> Result<(), Error> {
    let x = TensorView::from_slice(&[11u32, 21, 12, 22, 13, 23], [3, 2])?.transpose();
    let y = TensorView::from_slice(&[7u32, 9], [2, 1])?;
    let empty = x.narrow(1, 3, 0)?;
    let mut out = [99; 11];
    let before = ALLOCS.get();
    assert!(TensorView::concat_into(&[x, x.transpose()], 1, &mut out).is_err());
    assert_eq!(out, [99; 11]);
    let result = TensorView::concat_into(&[empty, y, x, y], 1, &mut out)?;
    assert_eq!(result.shape(), [2, 5]);
    assert_eq!(out, [7, 11, 12, 13, 7, 9, 21, 22, 23, 9, 99]);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn resize_samples_floor_coordinates_in_each_strided_plane() -> Result<(), Error> {
    let x = TensorView::from_slice(&[1u32, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16], [1, 2, 3, 2])?
        .permute([0, 1, 3, 2])?;
    let mut out = [99; 13];
    let before = ALLOCS.get();
    x.resize_nearest2d_into([3, 2], &mut out)?;
    assert_eq!(out, [1, 3, 1, 3, 2, 4, 11, 13, 11, 13, 12, 14, 99]);
    assert!(x
        .narrow(3, 0, 0)?
        .resize_nearest2d_into([1, 1], &mut out)
        .is_err());
    assert_eq!(out[0], 1);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn gelu_tracks_the_gaussian_cdf() -> Result<(), Error> {
    let x = TensorView::view(&[-8., -4., -2., -0.5, -0., 0.75, 1.5, 3.2], [8])?;
    let mut out = [9.; 9];
    x.unary_into(tensil::Unary::Gelu, &mut out)?;
    let expected = [
        -4.9767685e-15,
        -0.000126685,
        -0.045500264,
        -0.15426877,
        -0.,
        0.5800295,
        1.3997892,
        3.1978012,
    ];
    for (&got, want) in out.iter().zip(expected) {
        assert!((f64::from(got) - want).abs() < 4e-7);
    }
    assert!(out[0] < 0. && out[0] > -5.1e-15);
    assert!(out[4].is_sign_negative());
    assert_eq!(out[8], 9.);
    Ok(())
}

#[test]
fn cross_attention_uses_visible_keys_and_grouped_heads() -> Result<(), Error> {
    use tensil::scaled_dot_product_attention_into as attend;
    let q = TensorView::view(&[1., 2., -2., 0.5], [1, 4, 1, 1])?.broadcast_to([1, 4, 2, 1])?;
    let k = TensorView::view(&[1000., f32::NAN, 1002., -4., f32::NAN, -8.], [1, 2, 3, 1])?;
    let v = TensorView::view(
        &[
            1.,
            f32::NAN,
            8.,
            -2.,
            f32::NAN,
            4.,
            7.,
            f32::NAN,
            2.,
            5.,
            f32::NAN,
            11.,
        ],
        [1, 2, 2, 3],
    )?
    .permute([0, 1, 3, 2])?;
    let mask = TensorView::from_slice(&[true, false, true, false, false, false], [2, 3])?
        .broadcast_to([1, 4, 2, 3])?;
    let mut out = [88.; 17];
    let mut scratch = [-99.; 4];
    let before = ALLOCS.get();
    let result = attend(&q, &k, &v, 0.5, Some(&mask), &mut scratch, &mut out)?;
    assert_eq!(result.shape(), [1, 4, 2, 2]);
    for (h, log_odds) in [1f64, 2., 4., -1.].into_iter().enumerate() {
        let p = 1. / (1. + (-log_odds).exp());
        let (a, b) = if h < 2 {
            ([1., -2.], [8., 4.])
        } else {
            ([7., 5.], [2., 11.])
        };
        for j in 0..2 {
            let expected = (1. - p) * a[j] + p * b[j];
            assert!((f64::from(result[[0, h, 0, j]]) - expected).abs() < 2e-6);
            assert_eq!(result[[0, h, 1, j]].to_bits(), 0);
        }
    }
    assert_eq!(out[16], 88.);
    assert_eq!(scratch[3], -99.);
    let saved = out;
    assert!(attend(&q, &k, &v, 0.5, None, &mut scratch[..2], &mut out).is_err());
    assert!(attend(
        &q,
        &k,
        &v,
        0.5,
        Some(&mask.narrow(3, 0, 2)?),
        &mut scratch,
        &mut out
    )
    .is_err());
    assert_eq!(out, saved);
    attend(
        &q,
        &k.narrow(2, 2, 1)?,
        &v.narrow(2, 2, 1)?,
        0.5,
        None,
        &mut scratch,
        &mut out,
    )?;
    assert_eq!(
        out,
        [8., 4., 8., 4., 8., 4., 8., 4., 2., 11., 2., 11., 2., 11., 2., 11., 88.]
    );
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn take_preserves_index_order_on_strided_axes() -> Result<(), Error> {
    let x = TensorView::view_rows(&[[1., 2., 3.], [4., 5., 6.]]).transpose();
    let mut out = [-9.; 7];
    let before = ALLOCS.get();
    assert_eq!(x.take_into(0, &[2, 0, 2], &mut out)?.shape(), [3, 2]);
    assert_eq!(out, [3., 6., 1., 4., 3., 6., -9.]);
    x.take_into(1, &[1], &mut out)?;
    let expected = [4., 5., 6., 4., 3., 6., -9.];
    assert_eq!(out, expected);
    assert!(x.take_into(1, &[0, 2], &mut out).is_err());
    assert!(x.take_into(2, &[], &mut out).is_err());
    assert!(x.take_into(0, &[0, 1], &mut out[..3]).is_err());
    assert_eq!(x.take_into(1, &[], &mut out)?.shape(), [3, 0]);
    assert_eq!(out, expected);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn sums_in_axis_order_and_handles_scalars() -> Result<(), Error> {
    let values = [1e8, 1., -1e8, 3.];
    let x = TensorView::view(&values, [4, 1])?.broadcast_to([4, 2])?;
    let mut out = [-99.; 3];
    x.sum_axis_into(0, &mut out)?;
    assert_eq!(out, [3., 3., -99.]);

    let scalar = TensorView::view(&values[3..], [])?;
    let repeated = scalar
        .broadcast_to([usize::MAX])?
        .reshape([usize::MAX, 1])?;
    assert!(ptr::eq(&repeated[[usize::MAX - 1, 0]], &scalar[[]]));
    let s = scalar.add_into(&scalar, &mut out)?;
    assert_eq!(s[[]], 6.);
    assert_eq!(out, [6., 3., -99.]);
    assert!(scalar.sum_axis_into(0, &mut out).is_err());
    assert_eq!(out, [6., 3., -99.]);
    Ok(())
}

#[test]
fn scans_follow_each_strided_line_in_order() -> Result<(), Error> {
    use tensil::Scan::*;
    let x = TensorView::view_rows(&[[-0., 2., 5.], [4., -3., 1.]])
        .transpose()
        .slice(1, 1, 2, -1)?;
    let mut out = [88.; 7];
    let before = ALLOCS.get();
    let differences = x.diff_axis_into(0, &mut out)?;
    assert_eq!(differences.as_slice(), Some(&[-7., 2., 4., 3.][..]));
    assert_eq!(
        x.narrow(1, 0, 0)?.diff_axis_into(1, &mut [])?.shape(),
        [3, 0]
    );
    for (reverse, inclusive, expected) in [
        (false, true, [4., -0., 1., 2., 2., 7.]),
        (false, false, [0., 0., 4., 0., 1., 2.]),
        (true, true, [2., 7., -2., 7., 1., 5.]),
        (true, false, [-2., 7., 1., 5., 0., 0.]),
    ] {
        let y = x.scan_axis_into(0, Sum, reverse, inclusive, &mut out)?;
        assert_eq!(y.shape(), [3, 2]);
        assert!(out[..6]
            .iter()
            .map(|x| x.to_bits())
            .eq(expected.map(f32::to_bits)));
        assert_eq!(out[6], 88.);
    }
    x.scan_axis_into(1, Sum, false, true, &mut out)?;
    assert_eq!(out, [4., 4., -3., -1., 1., 6., 88.]);
    x.scan_axis_into(0, Product, true, false, &mut out)?;
    assert_eq!(out, [-3., 10., 1., 5., 1., 1., 88.]);
    let prior = out;
    assert!(x.scan_axis_into(2, Sum, false, true, &mut out).is_err());
    assert!(x
        .scan_axis_into(0, Sum, false, true, &mut out[..5])
        .is_err());
    let empty = TensorView::view(&[], [0, usize::MAX, 2])?;
    assert_eq!(
        empty.scan_axis_into(0, Sum, true, true, &mut out)?.shape(),
        empty.shape()
    );
    assert_eq!(out.map(f32::to_bits), prior.map(f32::to_bits));
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn empty_dimensions() -> Result<(), Error> {
    let mut out = [-99.; 7];
    let x = TensorView::view(&[], [0, usize::MAX, 2])?.reshape([2, 0, 3])?;
    assert_eq!(x.add_into(&x, &mut out)?.shape(), [2, 0, 3]);
    assert_eq!(x.sum_axis_into(2, &mut out)?.shape(), [2, 0, 1]);
    assert_eq!(out, [-99.; 7]);
    assert_eq!(x.sum_axis_into(1, &mut out)?.shape(), [2, 1, 3]);
    assert_eq!(
        out.map(f32::to_bits),
        [0, 0, 0, 0, 0, 0, (-99f32).to_bits()]
    );

    let matrix = TensorView::view_rows(&[[1., 2.], [3., 4.]]);
    let empty = matrix.transpose().narrow(1, 2, 0)?.narrow(0, 1, 1)?;
    assert_eq!(empty.shape(), [1, 0]);
    assert_eq!(empty.broadcast_to([5, 0])?.shape(), [5, 0]);
    let no_cols = TensorView::view_rows(&[[1.], [2.]]).broadcast_to([2, 0])?;
    assert_eq!(matrix.matmul_into(&no_cols, &mut out)?.shape(), [2, 0]);
    assert_eq!(out, [0., 0., 0., 0., 0., 0., -99.]);
    Ok(())
}

#[test]
fn invalid_inputs_leave_outputs_unchanged() -> Result<(), Error> {
    let before = ALLOCS.get();
    let x = TensorView::view_rows(&[[1., 2., 3.], [4., 5., 6.]]);
    assert!(TensorView::view(&[], []).is_err());
    assert!(TensorView::view(&[0.; 5], [2, 3, 1]).is_err());
    assert!(TensorView::view(&[], [usize::MAX, 2, 1]).is_err());
    assert!(x.reshape([3]).is_err());
    assert!(x.reshape([usize::MAX, 2]).is_err());
    assert!(x.permute([1, 1]).is_err());
    assert!(x.permute([2, 0]).is_err());
    for (axis, start, len) in [(2, 0, 1), (0, 3, 0), (1, 1, usize::MAX)] {
        assert!(x.narrow(axis, start, len).is_err());
    }
    assert!(x.broadcast_to([6]).is_err());
    assert!(x.broadcast_to([2, 0]).is_err());
    assert!(TensorView::view(&[], [0])?.broadcast_to([1]).is_err());
    assert!(x.broadcast_to([usize::MAX, 2, 3]).is_err());
    let mut out = [-99.; 3];
    assert!(matches!(
        x.add_into(&x.transpose(), &mut out),
        Err(Error::Invalid(_))
    ));
    assert_eq!(
        x.mul_into(&x, &mut out).err(),
        Some(Error::Capacity {
            needed: 6,
            available: 3
        })
    );
    assert!(x.sum_axis_into(2, &mut out).is_err());
    assert_eq!(
        x.sum_axis_into(0, &mut out[..2]).err(),
        Some(Error::Capacity {
            needed: 3,
            available: 2
        })
    );
    let huge = TensorView::view(&[], [usize::MAX, 2, 0])?;
    assert!(matches!(
        huge.sum_axis_into(2, &mut out),
        Err(Error::Invalid(_))
    ));
    assert_eq!(out, [-99.; 3]);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
#[should_panic(expected = "tensor index out of bounds")]
fn indexing_cannot_read_past_a_subview() {
    let x = TensorView::view_rows(&[[1., 2., 3.]])
        .narrow(1, 0, 2)
        .unwrap();
    let _ = x[[0, 2]];
}

#[test]
fn matmul_dense_subviews_and_broadcast_fallback() -> Result<(), Error> {
    let weights: [[f32; 5]; 20] = std::array::from_fn(|j| [1e8, 1., -1e8, j as f32, 3.]);
    let inputs = [[-12.; 5], [1.; 5], [-2.; 5], [41.; 5]];
    let mut out = [-99.; 21];
    let before = ALLOCS.get();
    let rhs = TensorView::view_rows(&weights)
        .narrow(0, 2, 10)?
        .transpose();
    let lhs = TensorView::view_rows(&inputs).narrow(0, 1, 2)?;
    let y = lhs.matmul_into(&rhs, &mut out)?;
    for i in 0..2 {
        for j in 0..10 {
            let want = inputs[i + 1][0] * (j + 5) as f32;
            assert_eq!(y[[i, j]].to_bits(), want.to_bits());
        }
    }
    assert_eq!(out[20], -99.);
    let lhs = TensorView::view(&[1., -2.], [2, 1])?.broadcast_to([2, 5])?;
    let short = rhs.narrow(1, 4, 1)?.broadcast_to([5, 2])?;
    lhs.matmul_into(&short, &mut out)?;
    assert_eq!(out[..5], [9., 9., -18., -18., 9.]);

    let lhs = TensorView::view(inputs.as_flattened(), [2, 2, 5])?.narrow(1, 1, 1)?;
    let rhs = TensorView::view(weights.as_flattened(), [2, 10, 5])?.permute([0, 2, 1])?;
    let y = lhs.matmul_into(&rhs, &mut out)?;
    assert_eq!(y.shape(), [2, 1, 10]);
    for b in 0..2 {
        for j in 0..10 {
            let want = inputs[2 * b + 1][0] * (10 * b + j + 3) as f32;
            assert_eq!(y[[b, 0, j]].to_bits(), want.to_bits());
        }
    }
    assert_eq!(out[20], -99.);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn matmul_broadcasts_strided_batches_in_axis_order() -> Result<(), Error> {
    let left: [f32; 45] = std::array::from_fn(|i| (i % 17) as f32 - 6.);
    let right: [f32; 75] = std::array::from_fn(|i| 7. - (i % 23) as f32);
    let mut out = [-99.; 49];
    let before = ALLOCS.get();
    let lhs = TensorView::view(&left, [3, 1, 3, 5])?
        .narrow(2, 1, 2)?
        .narrow(3, 1, 3)?
        .permute([1, 0, 2, 3])?;
    let rhs = TensorView::view(&right, [3, 1, 5, 5])?
        .narrow(0, 1, 2)?
        .narrow(2, 1, 3)?
        .narrow(3, 1, 4)?;
    let y = lhs.matmul_into(&rhs, &mut out)?;
    assert_eq!(y.shape(), [2, 3, 2, 4]);
    let expected: [f32; 48] = std::array::from_fn(|i| {
        let (a, b, m, n) = (i / 24, i / 8 % 3, i / 4 % 2, i % 4);
        (0..3).fold(0., |sum, k| {
            sum + left[b * 15 + (m + 1) * 5 + k + 1] * right[(a + 1) * 25 + (k + 1) * 5 + n + 1]
        })
    });
    assert_eq!(out[..48], expected);
    assert_eq!(out[48], -99.);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn matmul_batched_empty_axes_and_errors() -> Result<(), Error> {
    let mut out = [-99.; 9];
    let before = ALLOCS.get();
    let one = TensorView::view(&[2.], [1, 1, 1, 1])?;
    let empty = TensorView::view(&[], [0, 1, 1, 1])?;
    for (lhs, rhs) in [(empty, one), (one, empty), (empty, empty)] {
        assert_eq!(lhs.matmul_into(&rhs, &mut out)?.shape(), [0, 1, 1, 1]);
    }
    let wide = one.broadcast_to([1, 2, 1, 1])?;
    let huge = one.broadcast_to([usize::MAX, 1, 1, 1])?;
    let no_rows = TensorView::view(&[], [usize::MAX, 1, 0, 1])?;
    assert_eq!(
        no_rows.matmul_into(&wide, &mut out)?.shape(),
        [usize::MAX, 2, 0, 1]
    );
    assert!(matches!(
        huge.matmul_into(&wide, &mut out),
        Err(Error::Invalid(_))
    ));
    let two = one.broadcast_to([2, 1, 1, 1])?;
    assert!(matches!(
        empty.matmul_into(&two, &mut out),
        Err(Error::Invalid(_))
    ));
    let vector = TensorView::view(&[1., 2.], [2])?;
    assert!(matches!(
        vector.matmul_into(&vector, &mut out),
        Err(Error::Invalid(_))
    ));
    let wrong_inner = one.broadcast_to([2, 1, 2, 1])?;
    assert!(matches!(
        one.matmul_into(&wrong_inner, &mut out),
        Err(Error::Invalid(_))
    ));
    assert_eq!(
        two.matmul_into(&wide, &mut out[..3]).err(),
        Some(Error::Capacity {
            needed: 4,
            available: 3
        })
    );
    assert_eq!(out, [-99.; 9]);

    let lhs = TensorView::view(&[1.; 4], [2, 2, 1])?.narrow(2, 0, 0)?;
    let rhs = TensorView::view(&[3.; 2], [1, 1, 2])?.narrow(1, 0, 0)?;
    assert_eq!(lhs.matmul_into(&rhs, &mut out)?.shape(), [2, 2, 2]);
    assert_eq!(
        out.map(f32::to_bits),
        [0, 0, 0, 0, 0, 0, 0, 0, (-99f32).to_bits()]
    );
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}
