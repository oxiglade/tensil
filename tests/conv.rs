use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tensil::{conv2d_into, Conv2d, Error, TensorView};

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
fn grouped_correlation_matches_scatter_reference() -> Result<(), Error> {
    let x: [f32; 240] = std::array::from_fn(|i| (i % 19) as f32 - 8.);
    let w: [f32; 108] = std::array::from_fn(|i| (i % 13) as f32 - 7.);
    let input = TensorView::view(&x, [2, 5, 4, 6])?
        .permute([0, 2, 1, 3])?
        .narrow(2, 1, 4)?
        .narrow(3, 1, 5)?;
    let weights = TensorView::view(&w, [6, 3, 2, 3])?
        .narrow(3, 1, 2)?
        .permute([0, 3, 2, 1])?;
    let params = Conv2d {
        stride: [2, 3],
        padding: [[1, 1], [2, 2]],
        dilation: [2, 1],
        groups: 2,
    };
    let bias = [1., -2., 3., -4., 5., -6.];
    let mut storage = [-999.; 75];
    let mut biased = [-999.; 73];
    let before = ALLOCS.get();
    let y = conv2d_into(&input, &weights, params, &mut storage[1..])?;
    assert_eq!(y.shape(), [2, 6, 2, 3]);
    let channel_bias = TensorView::view(&bias, [1, 6, 1, 1])?.broadcast_to(y.shape())?;
    y.add_into(&channel_bias, &mut biased)?;
    assert_eq!(ALLOCS.get(), before);

    // Scatter real input pixels into the windows that contain them.
    let mut expected = [0.; 72];
    for n in 0..2 {
        for c in 0..4 {
            for iy in 0..4 {
                for ix in 0..5 {
                    let pixel = x[((n * 5 + iy + 1) * 4 + c) * 6 + ix + 1];
                    for ky in 0..2 {
                        for kx in 0..3 {
                            let row = iy as i32 + 1 - 2 * ky as i32;
                            let col = ix + 2 - kx;
                            if !(0..4).contains(&row) || row % 2 != 0 || col % 3 != 0 {
                                continue;
                            }
                            let o0 = c / 2 * 3;
                            for o in o0..o0 + 3 {
                                let tap = w[((o * 3 + kx) * 2 + ky) * 3 + c % 2 + 1];
                                expected[(n * 6 + o) * 6 + row as usize / 2 * 3 + col / 3] +=
                                    pixel * tap;
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(storage[1..73], expected);
    assert_eq!(
        [storage[0], storage[73], storage[74], biased[72]],
        [-999.; 4]
    );
    for (i, &v) in expected.iter().enumerate() {
        assert_eq!(biased[i], v + bias[i / 6 % 6]);
    }
    Ok(())
}

#[test]
fn convolution_validates_before_touching_output() -> Result<(), Error> {
    let x = TensorView::view(&[1.; 16], [1, 2, 2, 4])?;
    let w = TensorView::view(&[2.; 8], [2, 1, 2, 2])?;
    let mut out = [-999.; 5];
    let params = Conv2d {
        groups: 2,
        ..Conv2d::default()
    };
    let before = ALLOCS.get();
    assert_eq!(
        conv2d_into(&x, &w, params, &mut out).err(),
        Some(Error::Capacity {
            needed: 6,
            available: 5
        })
    );
    for invalid in [
        Conv2d {
            groups: 0,
            ..params
        },
        Conv2d {
            groups: 1,
            ..params
        },
        Conv2d {
            stride: [0, 1],
            ..params
        },
        Conv2d {
            dilation: [1, 0],
            ..params
        },
        Conv2d {
            dilation: [2, 1],
            ..params
        },
        Conv2d {
            dilation: [usize::MAX, 1],
            ..params
        },
        Conv2d {
            padding: [[0, 0], [usize::MAX, usize::MAX]],
            ..params
        },
        Conv2d {
            padding: [[1, usize::MAX], [0, 0]],
            ..params
        },
    ] {
        assert!(matches!(
            conv2d_into(&x, &w, invalid, &mut out),
            Err(Error::Invalid(_))
        ));
    }
    let odd_outputs = w.narrow(0, 0, 1)?;
    let empty_kernel = w.narrow(3, 0, 0)?;
    let huge = TensorView::view(&[1.], [1, 1, 1, 1])?.broadcast_to([usize::MAX / 2, 2, 1, 1])?;
    let pointwise = TensorView::view(&[1.], [1, 1, 1, 1])?.broadcast_to([4, 1, 1, 1])?;
    for (input, weights) in [(x, odd_outputs), (x, empty_kernel), (huge, pointwise)] {
        assert!(matches!(
            conv2d_into(&input, &weights, params, &mut out),
            Err(Error::Invalid(_))
        ));
    }
    let empty = x.narrow(0, 0, 0)?;
    assert_eq!(
        conv2d_into(&empty, &w, params, &mut out)?.shape(),
        [0, 2, 1, 3]
    );
    assert_eq!(out, [-999.; 5]);
    assert_eq!(ALLOCS.get(), before);
    Ok(())
}

#[test]
fn one_sided_padding_matches_an_explicitly_padded_input() -> Result<(), Error> {
    let x: [f32; 24] = std::array::from_fn(|i| (i * 7 % 11) as f32 - 5.);
    let w: [f32; 16] = std::array::from_fn(|i| (i * 5 % 7) as f32 - 3.);
    let weights = TensorView::view(&w, [2, 2, 2, 2])?;
    // Rows gain two zeros below; columns gain one zero on the left.
    let mut padded = [0f32; 50];
    for (i, &v) in x.iter().enumerate() {
        padded[(i / 12 * 5 + i / 4 % 3) * 5 + 1 + i % 4] = v;
    }
    let params = Conv2d {
        stride: [2, 1],
        ..Conv2d::default()
    };
    let sides = Conv2d {
        padding: [[0, 2], [1, 0]],
        ..params
    };
    let (mut got, mut want) = ([-9f32; 16], [-9f32; 16]);
    let got = conv2d_into(
        &TensorView::view(&x, [1, 2, 3, 4])?,
        &weights,
        sides,
        &mut got,
    )?;
    let want = conv2d_into(
        &TensorView::view(&padded, [1, 2, 5, 5])?,
        &weights,
        params,
        &mut want,
    )?;
    assert_eq!(got.shape(), [1, 2, 2, 4]);
    assert_eq!(got.shape(), want.shape());
    let mut bits = [[0u32; 16]; 2];
    for (dst, view) in bits.iter_mut().zip([got, want]) {
        let mut flat = [0f32; 16];
        view.copy_into(&mut flat)?;
        *dst = flat.map(f32::to_bits);
    }
    assert_eq!(bits[0], bits[1]);
    Ok(())
}
