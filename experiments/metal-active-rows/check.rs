use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::slice;

struct Counter;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { ALLOCS.fetch_add(1, Relaxed); System.alloc(l) }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { System.dealloc(p,l) }
}
#[global_allocator] static ALLOCATOR: Counter = Counter;
extern "C" {
    fn setup(cap: u32, int4: bool);
    fn ptr(i: u32) -> *mut f32;
    fn count(i: u32) -> u32;
    fn dispatch(n: u32, writes: u32, reads: u32) -> i32;
}
const CAP: usize = 512;
type Row = [f32; 3];
struct Plan;
impl Plan {
    fn run(&mut self, x: &[Row], r: &[Row], fault: u32) -> Result<&[Row], &'static str> {
        let n = x.len();
        if !(1..=CAP).contains(&n) || r.len() != n { return Err("shape"); }
        unsafe {
            if x.as_ptr().cast::<f32>() != ptr(0) || r.as_ptr().cast::<f32>() != ptr(1) { return Err("binding"); }
            let reads = if fault == 1 { CAP } else { n };
            if dispatch(n as u32, n as u32 + u32::from(fault == 2), reads as u32) != 0 { return Err("Metal"); }
            Ok(slice::from_raw_parts(ptr(3).cast::<Row>(), n))
        }
    }
}
fn resources() -> [u32; 4] { unsafe { [count(0), count(1), count(2), count(3)] } }
fn output() -> [Row; CAP] { unsafe { *(ptr(3).cast::<[Row; CAP]>()) } }
const PACKED: [[u8; 2]; 3] = [[0x78, 0xdf], [0xa0, 0xb3], [0xf5, 0xc8]];
const SCALES: Row = [0.5, 2., 0.25];

fn decoded_row(c: usize) -> Row {
    let [ab, tail] = PACKED[c];
    [ab << 4, ab, tail << 4].map(|v| ((v as i8) >> 4) as f32 * SCALES[c])
}

fn main() {
    let int4 = match std::env::args().nth(1).as_deref() {
        None => false, Some("int4") => true, _ => panic!("expected no argument or int4"),
    };
    println!("weights={}", if int4 { "int4" } else { "fp32" });
    let mut p = Plan;
    unsafe { setup(CAP as u32, int4); }
    let [x, r] = [0, 1].map(|slot| unsafe { slice::from_raw_parts_mut(ptr(slot).cast::<Row>(), CAP) });
    x.fill([71., -83., 97.]); r.fill([41., 43., 47.]);
    unsafe {
        if int4 {
            ptr(2).cast::<[[u8;2];3]>().write(PACKED);
            ptr(5).cast::<Row>().write(SCALES);
            assert_eq!([0,1,2].map(decoded_row), [[-4.,3.5,-0.5],[0.,-12.,6.],[1.25,-0.25,-2.]]);
        } else {
            ptr(2).cast::<[f32;9]>().write([2.,-1.,0., 0.,1.,3., -2.,0.,1.]);
        }
        ptr(3).cast::<[Row;CAP]>().write([[65536., 65537., 65538.]; CAP]);
    }
    println!("setup buffers,pipelines,commands,encoders={:?}", resources());
    for (step, &(n, fault)) in [(7usize,0u32),(8,0),(7,0),(1,0),(512,0),(7,1),(7,2)].iter().enumerate() {
        let mut expected = [[0.;3];CAP];
        for i in 0..n {
            let t = step as f32 + 1.; let j = i as f32;
            let [a,b,c] = [j-4.*t, 2.*j+t, 3.*t-j];
            let [d,e,f] = [11.*t+j, -7.*t-2.*j, j-2.*t];
            x[i] = [a,b,c]; r[i] = [d,e,f];
            expected[i] = if int4 {
                if i < 3 {
                    x[i] = [0.;3]; x[i][i] = 1.; r[i] = [32.;3];
                }
                [0,1,2].map(|c| {
                    let dot: f32 = decoded_row(c).iter().zip(x[i]).map(|(w,v)| w*v).sum();
                    (r[i][c] + dot).max(0.)
                })
            } else {
                [(2.*a-b+d).max(0.), (b+3.*c+e).max(0.), (-2.*a+c+f).max(0.)]
            };
        }
        if n < CAP { unsafe { ptr(3).cast::<Row>().add(n).write([-12345.;3]); } }
        let before = output(); let res = resources(); let a = ALLOCS.load(Relaxed);
        let active = p.run(&x[..n], &r[..n], fault).unwrap();
        let na = ALLOCS.load(Relaxed)-a;
        assert_eq!(active, &expected[..n]); assert_eq!(na,0);
        let after = output();
        let changed = after[n..].iter().zip(&before[n..]).filter(|(a,b)| a != b).count();
        let sums = unsafe { *ptr(4).cast::<Row>() };
        let ref_sums: Row = std::array::from_fn(|k| expected[..n].iter().map(|r|r[k]).sum());
        let delta: [u32;4] = std::array::from_fn(|k| resources()[k]-res[k]);
        assert_eq!(delta,[0,0,1,2]);
        println!("n={n} fault={fault} sum={sums:?} oracle={ref_sums:?} tail_rows_changed={changed} rust_allocs={na} buffer/pso/cmd/enc={delta:?}");
        match fault { 0 => { assert_eq!(sums,ref_sums); assert_eq!(changed,0); }, 1 => { assert_ne!(sums,ref_sums); assert_eq!(changed,0); }, 2 => assert_eq!(changed,1), _=>unreachable!() }
    }
    let too_many = [[0.;3]; CAP+1];
    for (a,b) in [(&x[..7],&r[..8]),(&x[..0],&r[..0]),(&too_many[..],&too_many[..])] {
        let before = output(); let res = resources(); let nalloc = ALLOCS.load(Relaxed);
        assert_eq!(p.run(a,b,0),Err("shape")); assert_eq!(ALLOCS.load(Relaxed),nalloc);
        assert_eq!(resources(),res); assert_eq!(output(),before);
        println!("reject={}/{} before submit, no output change", a.len(), b.len());
    }
    println!("PASS: active residuals, row sums, tail, rejection and both injected faults");
}
