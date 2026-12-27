use super::*;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Card {
    Gtx,
    Rtx,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Entry {
    Prefill16,
    Prefill32x64,
    Gated32,
    Actmul,
    Widen,
    Tiles,
    Matmul,
    View,
    Embedding,
    Softmax,
    AddMul,
    Concat,
}

const GTX: &[Entry] = &[];
const RTX: &[Entry] = &[];

// The process-wide kernel caches and this decision require a fixed device ordinal (0).
static CARD: OnceLock<Card> = OnceLock::new();

pub(super) fn latched_card() -> Option<Card> {
    CARD.get().copied()
}

pub(super) fn init(context: &Context) {
    if !EXPERIMENT {
        CARD.get_or_init(|| detect(context).unwrap_or(Card::Unknown));
    }
}

fn detect(context: &Context) -> Option<Card> {
    type Name = unsafe extern "C" fn(*mut c_char, c_int, Device) -> Status;
    type Memory = unsafe extern "C" fn(*mut usize, Device) -> Status;
    let lib = Api::library().ok()?;
    let name = unsafe { dlsym(lib, c"cuDeviceGetName".as_ptr()) };
    let memory = unsafe { dlsym(lib, c"cuDeviceTotalMem_v2".as_ptr()) };
    if name.is_null() || memory.is_null() {
        return None;
    }
    let name = unsafe { std::mem::transmute::<Handle, Name>(name) };
    let memory = unsafe { std::mem::transmute::<Handle, Memory>(memory) };
    let mut buf = [0xffu8; 256];
    let mut bytes = 0;
    if unsafe { name(buf.as_mut_ptr().cast(), buf.len() as c_int, context.device) } != 0
        || unsafe { memory(&mut bytes, context.device) } != 0
    {
        return None;
    }
    Some(classify(&buf, context.capability().ok()?, bytes))
}

fn classify(buf: &[u8], cc: (i32, i32), bytes: usize) -> Card {
    const GIB: usize = 1 << 30;
    let Ok(name) = CStr::from_bytes_until_nul(buf) else {
        return Card::Unknown;
    };
    match (name.to_bytes(), cc) {
        (b"NVIDIA GeForce GTX 1060", (6, 1)) if bytes > 5 * GIB && bytes <= 6 * GIB => Card::Gtx,
        (b"NVIDIA GeForce RTX 2070 with Max-Q Design", (7, 5))
            if bytes > 7 * GIB && bytes <= 8 * GIB =>
        {
            Card::Rtx
        }
        _ => Card::Unknown,
    }
}

pub(super) fn card() -> Card {
    if CARD.get().is_none() {
        let _ = Context::retain();
    }
    *CARD.get_or_init(|| Card::Unknown)
}

// Parity tests and the explicit split/fast experiments exercise the full generated arm.
pub(super) const EXPERIMENT: bool = cfg!(any(test, tensil_p32_down));

// Outside the qualified entries, generated kernels still need the explicit opt-in.
pub(super) const OPT_IN: bool = cfg!(any(test, feature = "cubecl"));

impl Entry {
    pub(super) fn enabled(self) -> bool {
        EXPERIMENT
            || (self.selected(card(), GTX, RTX) && (OPT_IN || cuda_compiler_status().is_ok()))
    }

    fn selected(self, card: Card, gtx: &[Self], rtx: &[Self]) -> bool {
        match card {
            Card::Gtx => self != Self::Prefill32x64 && gtx.contains(&self),
            Card::Rtx => {
                !matches!(self, Self::Widen | Self::Tiles)
                    && (self != Self::Actmul || rtx.contains(&Self::Prefill32x64))
                    && rtx.contains(&self)
            }
            Card::Unknown => false,
        }
    }
}

#[test]
fn defaults_follow_the_card_and_joined_producers() {
    use Card::*;
    use Entry::*;
    let gtx = &[Widen, Actmul, AddMul];
    let rtx = &[Actmul, Gated32];
    assert!(AddMul.selected(Gtx, gtx, rtx));
    assert!(!AddMul.selected(Rtx, gtx, rtx));
    assert!(!AddMul.selected(Unknown, gtx, rtx));
    assert!(Gated32.selected(Rtx, gtx, rtx));
    assert!(Actmul.selected(Gtx, gtx, rtx));
    assert!(!Actmul.selected(Rtx, gtx, rtx));
    assert!(Actmul.selected(Rtx, gtx, &[Actmul, Prefill32x64]));
    assert!(!Prefill32x64.selected(Gtx, &[Prefill32x64], rtx));
    assert!(!Widen.selected(Rtx, gtx, &[Widen]));
}

#[test]
fn cuda_model_requires_all_three_fields() {
    for (name, cc, gib, measured, card) in [
        (c"NVIDIA GeForce GTX 1060", (6, 1), 6, 6357975040, Card::Gtx),
        (
            c"NVIDIA GeForce RTX 2070 with Max-Q Design",
            (7, 5),
            8,
            8164474880,
            Card::Rtx,
        ),
    ] {
        let valid = name.to_bytes_with_nul();
        for bytes in [((gib - 1) << 30) + 1, measured, gib << 30] {
            assert_eq!(classify(valid, cc, bytes), card);
        }
        for bytes in [0, (gib - 1) << 30, (gib << 30) + 1] {
            assert_eq!(classify(valid, cc, bytes), Card::Unknown);
        }
        assert_eq!(classify(valid, (7, 0), measured), Card::Unknown);
        assert_eq!(classify(name.to_bytes(), cc, measured), Card::Unknown);
        assert_eq!(classify(b"another GPU\0", cc, measured), Card::Unknown);
    }
}
