#![cfg(all(feature = "metal", target_os = "macos"))]

use tensil::{Device, Dim, Input, Linear, Outputs, Tensor};

fn sample(i: usize, salt: u32) -> f32 {
    let x = (i as u32 ^ salt).wrapping_mul(0x9e3779b1);
    let x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    ((x >> 20) & 4095) as f32 / 1024. - 2.
}

fn banded_runs() -> usize {
    let route = Device::Metal.bf16_route(true).unwrap_or_default();
    assert!(route.contains("\"tile_bands\":3,"), "{route}");
    let name = "\"tile_bands_dispatches\":";
    let at = route.find(name).expect(name) + name.len();
    let digits = route[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
    route[at..at + digits].parse().unwrap()
}

// TENSIL_TILE_BANDS is read once per process, so this binary holds only this test, which sets it to 3,
// and the m1 route when no route is set, whose Apple7 families keep project_tile on GPUs that report none.
// Five, two and seven column tiles leave a short last band or only one, and 33 and 100 rows a short last
// row tile. A run of more than 32 rows must match, bit for bit, the stock project_tile on its 32-row slices.
#[test]
fn banded_tile_matches_stock_slices() -> Result<(), tensil::Error> {
    std::env::set_var("TENSIL_TILE_BANDS", "3");
    if std::env::var_os("TENSIL_METAL_ROUTE").is_none() {
        std::env::set_var("TENSIL_METAL_ROUTE", "m1");
    }
    let device = Device::Metal;
    let mut ws = device.workspace()?;
    for (k, width) in [(160, 320), (96, 128), (1536, 448)] {
        let bits = (0..k * width)
            .map(|i| ((sample(i, 7) / 8.).to_bits() >> 16) as u16)
            .collect();
        let layer = Linear::dense_bf16([width, k], bits)?;
        let x = Input::new((Dim::dynamic(1..=512)?, k))?;
        let mut outputs = Outputs::new();
        let y = outputs.request(&Tensor::input(&x).project(&layer)?);
        let plan = outputs.prepare(&mut ws)?;
        let (mut xb, mut yb) = (x.reserve(device)?, y.reserve(device)?);
        banded_runs();
        for rows in [33, 100, 512] {
            xb.fill([rows, k], |i| sample(i, rows as u32))?;
            plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
            let banded = yb.read()?.to_vec();
            assert_eq!(banded_runs(), 1, "{rows} rows, {width} wide");
            for first in (0..rows).step_by(32) {
                let n = 32.min(rows - first);
                xb.fill([n, k], |i| sample(first * k + i, rows as u32))?;
                plan.run(&mut ws, [x.bind(&xb)], [y.bind(&mut yb)])?;
                let stock = yb.read()?;
                for (i, (a, b)) in stock.iter().zip(&banded[first * width..]).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{rows} rows, {width} wide: row {}, column {}",
                        first + i / width,
                        i % width
                    );
                }
            }
            assert_eq!(banded_runs(), 0, "{rows} rows, {width} wide: 32-row slices");
        }
    }
    Ok(())
}
