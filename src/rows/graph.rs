use super::{
    shape::{Dim, Geometry},
    Error, Input, Result, Stage,
};
#[cfg(any(tensil_cubecl, tensil_metal))]
use super::{Binary, Op, Point};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

pub(super) trait ConstantData: Send + Sync {
    fn bytes(&self) -> &[u8];
}

impl<T: crate::Element> ConstantData for Vec<T> {
    fn bytes(&self) -> &[u8] {
        super::bytes(self)
    }
}

pub(super) enum Node {
    Input(u64),
    Constant(Arc<dyn ConstantData>),
    Apply(Stage, [Option<Arc<Node>>; 3], Option<Arc<Geometry>>),
}

impl Node {
    fn take_parents(&mut self, pending: &mut Vec<Arc<Node>>) {
        if let Self::Apply(_, deps, _) = self {
            pending.extend(deps.iter_mut().filter_map(Option::take));
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        // Dropping a long chain of last Arc references recursively exhausts the stack.
        let mut pending = Vec::new();
        self.take_parents(&mut pending);
        while let Some(parent) = pending.pop() {
            if let Some(mut node) = Arc::into_inner(parent) {
                node.take_parents(&mut pending);
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct Value {
    pub node: Arc<Node>,
    pub inputs: Arc<Vec<(Input, u32)>>,
    pub width: usize,
    pub dims: Option<Arc<[Dim]>>,
    pub index_bound: Option<usize>,
}

pub(super) type Step = (Stage, u32, u32);

pub(super) enum Extent<S> {
    InputRows(u32),
    Shaped(S),
}

impl Extent<Arc<Geometry>> {
    #[cfg(any(tensil_cubecl, tensil_metal))]
    pub(super) fn specializes_binary(&self, point: &Point) -> bool {
        matches!(
            point.op,
            Op::Binary(
                Binary::Add
                    | Binary::Sub
                    | Binary::Mul
                    | Binary::Div
                    | Binary::Maximum
                    | Binary::Minimum
            )
        ) && !matches!(self, Self::Shaped(g) if g.width.iter().any(|d| d.is_dynamic()))
    }

    pub(super) fn rows(&self, inputs: &[(Input, u32)]) -> std::ops::RangeInclusive<usize> {
        match self {
            Self::InputRows(i) => inputs[*i as usize].0.rows.clone(),
            Self::Shaped(g) => 1..=g.rows.iter().map(|d| d.max()).product(),
        }
    }

    /// Whether a run can bind exactly `n` rows.
    #[cfg(tensil_metal)]
    pub(super) fn binds(
        &self,
        inputs: &[(Input, u32)],
        appends: &[super::shape::Append],
        n: usize,
    ) -> bool {
        match self {
            Self::InputRows(i) => inputs[*i as usize].0.rows.contains(&n),
            Self::Shaped(g) => g.binds_rows(n, appends),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Leaf(usize), // Inputs, then constants.
    Stage(usize),
}

fn repack(
    intervals: &mut [(usize, usize, usize)],
    base: usize,
    locations: &mut [u32],
    scratch: &mut Vec<usize>,
) {
    intervals.sort_unstable_by_key(|&(start, _, words)| (Reverse(words), start));
    let mut slots: Vec<BTreeMap<usize, usize>> = Vec::new();
    let mut sizes = Vec::new();
    for &(start, end, words) in intervals.iter() {
        // Intervals in a slot are disjoint, so only the last one starting by `end` can conflict.
        let slot = slots.iter_mut().find(|busy| {
            busy.range(..=end)
                .next_back()
                .is_none_or(|(_, &last)| last < start)
        });
        if let Some(busy) = slot {
            busy.insert(start, end);
        } else {
            slots.push(BTreeMap::from([(start, end)]));
            sizes.push(words);
        }
    }
    let total = |sizes: &[usize]| sizes.iter().map(|&n| n as u128).sum::<u128>();
    if total(&sizes) < total(scratch) {
        for (slot, busy) in slots.iter().enumerate() {
            for &i in busy.keys() {
                locations[i] = (base + slot) as u32;
            }
        }
        *scratch = sizes;
    }
}

pub(super) struct Schedule {
    pub steps: Vec<Step>,
    #[cfg(tensil_cuda)]
    pub gated: Vec<usize>,
    #[cfg(tensil_cuda)]
    pub softmax: Vec<(usize, f32)>,
    #[cfg(tensil_metal)]
    pub prefill: Vec<crate::metal::Prefill>,
    #[cfg(tensil_metal)]
    pub post_bias: Vec<(usize, u32)>,
    #[cfg(tensil_metal)]
    pub rms_gain: Vec<usize>,
    #[cfg(tensil_metal)]
    pub residual: Vec<(usize, u32)>,
    #[cfg(tensil_metal)]
    pub gate_up: Option<(usize, usize)>,
    /// Groups of three BF16-input projections of one input, and the scratch words they share.
    #[cfg(tensil_metal)]
    pub joined: (Vec<[usize; 3]>, usize),
    /// BF16-input projections whose following residual add runs in their epilogue.
    #[cfg(tensil_metal)]
    pub bf16_residual: Vec<usize>,
    /// Stages whose output only BF16 GEMMs read, so it is stored as BF16, and those readers.
    #[cfg(tensil_metal)]
    pub bf16_scratch: (Vec<usize>, Vec<usize>),
    #[cfg(tensil_metal)]
    pub p512_swiglu: crate::metal::SwiGlu,
    pub constants: Vec<Arc<dyn ConstantData>>,
    pub geometry: Vec<Extent<Arc<Geometry>>>,
    pub scratch: Vec<usize>,
    pub outputs: Vec<(usize, Extent<Arc<[Dim]>>)>,
    pub equal_rows: Vec<(u32, u32)>,
}

impl Value {
    pub fn input(input: &Input, dtype: u32) -> Self {
        Self {
            node: Arc::new(Node::Input(input.id)),
            inputs: Arc::new(vec![(input.clone(), dtype)]),
            width: input.width,
            dims: input.dims.clone(),
            index_bound: None,
        }
    }

    pub fn apply(
        stage: Stage,
        deps: [Option<Arc<Node>>; 3],
        inputs: Arc<Vec<(Input, u32)>>,
    ) -> Self {
        Self {
            width: stage.output_spec().0,
            index_bound: match stage {
                Stage::Argsort(width, _) => Some(width),
                _ => None,
            },
            node: Arc::new(Node::Apply(stage, deps, None)),
            dims: None,
            inputs,
        }
    }

    pub fn shaped(
        stage: Stage,
        deps: [Option<Arc<Node>>; 3],
        inputs: Arc<Vec<(Input, u32)>>,
        size: Geometry,
    ) -> Self {
        Self {
            width: stage.output_spec().0,
            dims: Some(size.out.clone()),
            index_bound: None,
            node: Arc::new(Node::Apply(stage, deps, Some(Arc::new(size)))),
            inputs,
        }
    }

    pub fn schedule(
        outputs: &[Self],
        inputs: &[(Input, u32)],
        limit: Option<usize>,
        queue: &super::Queue,
        bf16: bool,
    ) -> Result<Schedule> {
        // Metal retries with a Scalar queue, but its fusions depend on the original placement.
        let repack_scalar = matches!(queue, super::Queue::Scalar);
        Self::schedule_fp32(outputs, inputs, limit, queue, bf16, true, repack_scalar)
    }

    // With `_fp32` false, FP32 plans keep the joined, residual and RoPE GEMMs off, so their results
    // may reuse x's slot as before and a tight budget still fits.
    fn schedule_fp32(
        outputs: &[Self],
        inputs: &[(Input, u32)],
        limit: Option<usize>,
        _queue: &super::Queue,
        _bf16: bool,
        _fp32: bool,
        repack_scalar: bool,
    ) -> Result<Schedule> {
        let n = inputs.len();
        let mut constants = Vec::new();
        let mut stages = Vec::new();
        let mut ids = HashMap::new();
        let mut pending: Vec<_> = outputs
            .iter()
            .rev()
            .map(|v| (v.node.as_ref(), false))
            .collect();
        let mut last = Vec::new();
        while let Some((node, visited)) = pending.pop() {
            let key = std::ptr::from_ref(node);
            if ids.contains_key(&key) {
                continue;
            }
            let id = match node {
                Node::Input(id) => Source::Leaf(
                    inputs
                        .iter()
                        .position(|(input, _)| input.id == *id)
                        .unwrap(),
                ),
                Node::Constant(data) => {
                    let slot = n + constants.len();
                    constants.push(data.clone());
                    Source::Leaf(slot)
                }
                Node::Apply(_, deps, _) if !visited => {
                    pending.push((node, true));
                    pending.extend(deps.iter().rev().flatten().map(|d| (d.as_ref(), false)));
                    continue;
                }
                Node::Apply(stage, deps, geometry) => {
                    let i = stages.len();
                    let reads = deps
                        .each_ref()
                        .map(|d| d.as_ref().map(|d| ids[&Arc::as_ptr(d)]));
                    for &src in reads.iter().flatten() {
                        if let Source::Stage(j) = src {
                            last[j] = i;
                        }
                    }
                    stages.push((stage, reads, geometry));
                    last.push(i);
                    Source::Stage(i)
                }
            };
            ids.insert(key, id);
        }
        let roots = outputs
            .iter()
            .map(|v| match ids[&Arc::as_ptr(&v.node)] {
                Source::Stage(i) => Ok(i),
                Source::Leaf(_) => Err(Error::Invalid("empty row program")),
            })
            .collect::<Result<Vec<_>>>()?;
        #[cfg(tensil_metal)]
        let mut prefill = Vec::new();
        #[cfg(tensil_metal)]
        for end in 9..stages.len() {
            if !matches!(_queue, super::Queue::Metal(_)) {
                break;
            }
            use super::{shape::Layouts, Reduction};
            use crate::{pointwise::Op, Binary, Reduce, Unary};
            use Source::Stage as S;
            let first = end - 9;
            let group = &stages[first..=end];
            let [(Stage::Matmul(_), [Some(q), Some(k), None], Some(qk)), (Stage::Point(scale), [Some(S(a)), None, None], _), (Stage::Point(mask), [Some(S(b)), None, None], Some(causal)), (
                Stage::Reduce(_, Reduction::Float(Reduce::Maximum)),
                [Some(S(c)), None, None],
                Some(maximum),
            ), (Stage::Point(sub), [Some(S(d)), Some(S(e)), None], Some(subtract)), (Stage::Point(exp), [Some(S(f)), None, None], _), (
                Stage::Reduce(_, Reduction::Float(Reduce::Sum)),
                [Some(S(g)), None, None],
                Some(sum),
            ), (Stage::Point(div), [Some(S(h)), Some(S(j)), None], Some(divide)), (Stage::Matmul(_), [Some(S(l)), Some(v), None], Some(pv)), (Stage::View(4), [Some(S(m)), None, None], Some(y))] =
                group
            else {
                continue;
            };
            let Op::Scale(scale) = scale.op else { continue };
            if !scale.is_normal()
                || scale <= 0.
                || !matches!(mask.op, Op::MaskCausal)
                || !matches!(sub.op, Op::Binary(Binary::Sub))
                || !matches!(exp.op, Op::Unary(Unary::Exp))
                || !matches!(div.op, Op::Binary(Binary::Div))
                || [*a, *b, *c, *d, *e, *f, *g, *h, *j, *l, *m]
                    != [0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8].map(|i| first + i)
                || (first..end).any(|i| last[i] > end || roots.contains(&i))
            {
                continue;
            }
            let (S(q), S(k), S(v)) = (*q, *k, *v) else {
                continue;
            };
            if [q, k, v].into_iter().any(|i| i >= first) {
                continue;
            }
            let (Stage::Append(ka, _), _, _) = stages[k] else {
                continue;
            };
            let (Stage::Append(va, _), _, _) = stages[v] else {
                continue;
            };
            let [heads, groups, queries, keys] = &*qk.out else {
                continue;
            };
            let w = Dim::from(128);
            let one = Dim::from(1);
            let (
                Some(Layouts::Matmul((qs, qa), (ks, ka_axes), None)),
                Some(Layouts::Matmul((ps, pa), (vs, va_axes), None)),
                Some(Layouts::View((ys, ya))),
            ) = (&qk.layouts, &pv.layouts, &y.layouts)
            else {
                continue;
            };
            let heads_count = heads.max();
            let groups_count = groups.max();
            let broadcast_group = if *groups == one { 2 } else { usize::MAX };
            if heads.is_dynamic()
                || groups.is_dynamic()
                || heads_count > 32
                || groups_count > 32
                || queries.min().div_ceil(8) > queries.max() / 8
                || (!_bf16 && keys.max() > 513)
                || qk.width.as_ref() != [w]
                || pv.width.as_ref() != [*keys]
                || causal.causal_queries != Some(*queries)
                || causal.width.as_ref() != [*keys]
                || [maximum, subtract, sum, divide].into_iter().any(|g| {
                    g.rows.as_ref() != [*heads, *groups, *queries] || g.width.as_ref() != [*keys]
                })
                || [sub, div].into_iter().any(|p| (p.b.row, p.b.col) != (1, 0))
                || [ka, va].into_iter().any(|a| {
                    a.chunk != *queries || a.prefix != *keys || a.columns != heads_count * 128
                })
                || qs.as_ref() != [*queries, *heads, *groups, w]
                || qa.as_ref() != [1, 2, 0, 3]
                || ks.as_ref() != [*keys, *heads, one, w]
                || ka_axes.as_ref() != [1, broadcast_group, 3, 0]
                || ps.as_ref() != qk.out.as_ref()
                || pa.as_ref() != [0, 1, 2, 3]
                || vs.as_ref() != [*keys, *heads, one, w]
                || va_axes.as_ref() != [1, broadcast_group, 0, 3]
                || ys.as_ref() != [*heads, *groups, *queries, w]
                || ya.as_ref() != [2, 0, 1, 3]
            {
                continue;
            }
            for i in [q, k, v] {
                last[i] = last[i].max(end);
            }
            prefill.push((first, end, q, k, v, heads_count, groups_count, scale));
        }
        #[cfg(tensil_metal)]
        let mut gate_up = None;
        #[cfg(tensil_metal)]
        let mut joined = (Vec::new(), 0);
        #[cfg(tensil_metal)]
        let mut bf16_residual = Vec::new();
        #[cfg(tensil_metal)]
        let mut bf16_values: Vec<(usize, Vec<usize>)> = Vec::new();
        #[cfg(tensil_metal)]
        let mut gate_input = None;
        #[cfg(tensil_metal)]
        let mut post_bias = Vec::new();
        #[cfg(tensil_metal)]
        let mut rms_gain = Vec::new();
        #[cfg(tensil_metal)]
        let mut residual = Vec::new();
        #[cfg(tensil_metal)]
        let mut p512_swiglu = crate::metal::SwiGlu::default();
        #[cfg(tensil_metal)]
        let mut fp32_planned = false;
        #[cfg(tensil_metal)]
        if matches!(_queue, super::Queue::Metal(_)) {
            use crate::{pointwise::Op, Binary, Unary, Weights};
            use Source::Stage as S;
            // A one-row projection whose only reader is the next stage, a same-shape add, writes the
            // sum itself: param 1 when the projection is the add's second operand, 2 when first.
            let fuse_residual = crate::metal::tensil_metal_fuse_residual();
            for (p, pair) in stages.windows(2).enumerate().filter(|_| fuse_residual) {
                let [(Stage::Project(w), [Some(x), None, None], Some(_)), (Stage::Point(add), [Some(a), Some(b), None], Some(sum))] =
                    pair
                else {
                    continue;
                };
                let width = w.widths().1;
                let side = match (a, b) {
                    (_, S(j)) if *j == p && *a != S(p) => 1,
                    (S(j), _) if *j == p && *b != S(p) => 2,
                    _ => continue,
                };
                if matches!(add.op, Op::Binary(Binary::Add))
                    && ((add.width, add.b.row, add.b.col) == (1, 1, 0)
                        || (add.width == width && (add.b.row, add.b.col) == (width as u32, 1))
                        // A sum of one static row, such as the last layer's tail, has row stride 0;
                        // a constant other operand is a bias, not a residual.
                        || (add.width == width
                            && (add.b.row, add.b.col) == (0, 1)
                            && matches!(&*sum.rows, [r] if r.max() == 1)
                            && !matches!(if side == 1 { a } else { b }, Source::Leaf(k) if *k >= n)))
                    && last[p] == p + 1
                    && !roots.contains(&p)
                    && matches!(w.0.host, Weights::DenseBf16 { .. })
                {
                    // The fused kernel reads x while writing the sum, so the sum must not reuse x's slot.
                    if let S(x) = x {
                        last[*x] = last[*x].max(p + 1);
                    }
                    residual.push((p, side));
                }
            }
            let limbs = std::env::var_os("TENSIL_M5_P512_SWIGLU").is_some_and(|v| v == "1");
            let strict = !limbs && crate::metal::tensil_metal_m5_max();
            // Only a plan with a 1536-wide RMSNorm asks, so others never build the base M2's lanes kernels.
            let ordered = std::env::var_os("TENSIL_PREFILL_RMS").is_some()
                || (stages.iter().any(|s| {
                    matches!(
                        s.0,
                        Stage::Normalize {
                            width: 1536,
                            group: 1536,
                            kind: crate::Norm::Rms,
                            ..
                        }
                    )
                }) && crate::metal::lanes_rms());
            if strict || _bf16 || ordered {
                for (i, pair) in stages.windows(2).enumerate() {
                    let [(
                        Stage::Normalize {
                            width: 1536,
                            group: 1536,
                            kind: crate::Norm::Rms,
                            ..
                        },
                        _,
                        Some(norm),
                    ), (
                        Stage::Point(mul),
                        [Some(S(src)), Some(Source::Leaf(gain)), None],
                        Some(out),
                    )] = pair
                    else {
                        continue;
                    };
                    if *src == i
                        && *gain >= n
                        && last[i] == i + 1
                        && !roots.contains(&i)
                        && norm.out == out.out
                        && matches!(&*norm.rows, [r] if _bf16 || (r.min() <= 512 && r.max() >= 512))
                        && matches!(mul.op, Op::Binary(Binary::Mul))
                        && (mul.width, mul.b.row, mul.b.col) == (1536, 0, 1)
                    {
                        // A BF16 output row overlaps other rows' FP32 input, so the fused kernel
                        // must not write into its input's slot.
                        if let (true, Some(S(x))) = (_bf16, stages[i].1[0]) {
                            last[x] = last[x].max(i + 1);
                        }
                        rms_gain.push(i);
                    }
                }
            }
            // On the capability route the fused bias/RoPE/append kernel also runs on one-row decode
            // elsewhere (param bit 4): it needs nothing beyond Apple7, but its prefill use is tuned for M5.
            let prefill_post_qkv = strict
                || _bf16
                || cfg!(tensil_post_qkv)
                || crate::metal::tensil_metal_post_qkv_prefill();
            if prefill_post_qkv
                || (crate::metal::tensil_metal_capability()
                    && !crate::metal::post_qkv_pipeline(false).is_null())
            {
                for i in 0..stages.len() {
                    let (Stage::Point(add), [Some(S(producer)), Some(_), None], Some(_)) =
                        stages[i]
                    else {
                        continue;
                    };
                    if !matches!(stages[producer].0, Stage::Project(_))
                        || !matches!(add.op, Op::Binary(Binary::Add))
                        || (add.b.row, add.b.col) != (0, 1)
                        || roots.contains(&i)
                        || last[i] != i + 1
                    {
                        continue;
                    }
                    let suffix = &stages[i + 1..];
                    let skip = match suffix {
                        [(Stage::Append(..), [Some(S(a)), None, None], _), ..] if *a == i => 1,
                        [(Stage::Matmul(_), [Some(rotation), Some(S(a)), None], _), (Stage::View(4), [Some(S(b)), None, None], _), rest @ ..]
                            if *a == i
                                && *rotation != S(i)
                                && *b == i + 1
                                && !roots.contains(&(i + 1))
                                && last[i + 1] == i + 2 =>
                        {
                            if matches!(rest.first(), Some((Stage::Append(..), [Some(S(c)), None,None], _)) if *c==i+2)
                                && !roots.contains(&(i + 2))
                                && last[i + 2] == i + 3
                            {
                                3
                            } else {
                                2
                            }
                        }
                        _ => continue,
                    };
                    if post_bias.is_empty() && crate::metal::post_qkv_pipeline(_bf16).is_null() {
                        #[cfg(tensil_cubecl)]
                        if crate::metal::tensil_metal_prefill_32_only() {
                            return Err(Error::Device(
                                "TENSIL_PREFILL_32_ONLY needs the fused post_qkv kernel",
                            ));
                        }
                        // The separate stages give other bits than the base M2 default's post_qkv.
                        if crate::metal::tensil_metal_m2_prefill()
                            && std::env::var_os("TENSIL_POST_QKV").is_none()
                        {
                            return Err(Error::Device("could not prepare the base M2's post_qkv"));
                        }
                        break;
                    }
                    // Bit 8: the add is the projection's only reader and the projection is not an
                    // output, so a kernel that fuses the two need not write the projection.
                    let sole = last[producer] == i && !roots.contains(&producer);
                    let skip = if prefill_post_qkv { skip } else { skip | 4 };
                    post_bias.push((i, if sole { skip | 8 } else { skip }));
                }
            }
            let try_p512 = (strict || limbs) && !_bf16;
            for (i, group) in stages.windows(4).enumerate() {
                let [(Stage::Project(gate), [Some(x), None, None], Some(g)), (Stage::Point(silu), [Some(S(a)), None, None], Some(s)), (Stage::Project(up), [Some(y), None, None], Some(u)), (Stage::Point(mul), [Some(S(b)), Some(S(c)), None], Some(m))] =
                    group
                else {
                    continue;
                };
                if x == y
                    && [*a, *b, *c] == [i, i + 1, i + 2]
                    && matches!(silu.op, Op::Unary(Unary::Silu))
                    && matches!(mul.op, Op::Binary(Binary::Mul))
                    && matches!((mul.width, mul.b.row, mul.b.col), (1, 1, 0) | (8960, 0, 1))
                    && [gate, up].into_iter().all(|w| {
                        w.widths() == (1536, 8960) && matches!(w.0.host, Weights::DenseBf16 { .. })
                    })
                    && matches!(&*g.rows, [_])
                    && [s, u, m].into_iter().all(|p| p.out == g.out)
                    && (i..i + 3).all(|j| last[j] <= i + 3 && !roots.contains(&j))
                {
                    let row = g.rows[0];
                    if gate_up.is_none() && row.min() == 1 {
                        gate_up = Some((i, 2 * gate.widths().1));
                    }
                    if try_p512 && row.min() <= 512 && row.max() >= 512 {
                        if strict
                            && p512_swiglu.stages.is_empty()
                            && (!p512_swiglu.strict_missing.is_empty()
                                || !p512_swiglu.prepare_strict()?)
                        {
                            p512_swiglu.strict_missing.push(i);
                            continue;
                        }
                        let product = i + 3;
                        let forward_down = strict
                            && last[product] == i + 4
                            && !roots.contains(&product)
                            && matches!(stages.get(i + 4),
                                Some((Stage::Project(down), [Some(S(src)), None, None], _))
                                if *src == product && down.widths() == (8960, 1536)
                                    && matches!(down.0.host, Weights::DenseBf16 { .. }));
                        p512_swiglu.stages.push(crate::metal::P512SwiGlu {
                            first: i,
                            forward_down,
                        });
                    } else if !try_p512 && gate_up.is_some() {
                        break;
                    }
                }
            }
            // Three dense BF16 projections of one input, such as Q, K and V, run as one GEMM
            // at the first; the other two copy their results from scratch at their own stages.
            // TENSIL_FP32_GEMM=mma's FP32-x GEMM has the same multi and residual variants.
            let fp32_mma =
                _fp32 && cfg!(tensil_cubecl) && std::env::var_os("TENSIL_FP32_GEMM").is_some();
            fp32_planned = fp32_mma && !_bf16;
            if _bf16 || fp32_mma {
                let gate = gate_up.map(|(first, _)| [first, first + 2]);
                let key = |i: usize| match &stages[i] {
                    (Stage::Project(w), [Some(x), None, None], Some(g))
                        if matches!(w.0.host, Weights::DenseBf16 { .. })
                            && w.widths().0 % 16 == 0
                            && w.widths().1 % 64 == 0
                            && matches!(&*g.rows, [r] if _bf16 || r.max() >= 32)
                            && !gate.is_some_and(|g| g.contains(&i)) =>
                    {
                        Some((x, w.widths().0, g.rows[0], w.widths().1))
                    }
                    _ => None,
                };
                // The SwiGLU GEMM reads x while writing the product; if the product took x's slot,
                // the runner would write a spare and copy it back. Only a chunk of 32 rows or more
                // reaches that GEMM.
                if let (false, Some([first, _])) = (_bf16, gate) {
                    if let (Some(S(x)), Some(g)) = (stages[first].1[0], &stages[first].2) {
                        if g.rows[0].max() >= 32 {
                            last[x] = last[x].max(first + 3);
                        }
                    }
                }
                let mut i = 0;
                while i < stages.len() {
                    let Some((x, inputs, rows, _)) = key(i) else {
                        i += 1;
                        continue;
                    };
                    let members: Vec<_> = (i + 1..stages.len())
                        .filter_map(|j| {
                            key(j)
                                .filter(|&(y, k, r, _)| y == x && k == inputs && r == rows)
                                .map(|(.., width)| (j, width))
                        })
                        .take(2)
                        .collect();
                    let [(j, a), (k, b)] = members[..] else {
                        i += 1;
                        continue;
                    };
                    joined.0.push([i, j, k]);
                    joined.1 = joined.1.max((a + b) * rows.max());
                    // The FP32 RoPE GEMM reads x while writing the post_qkv results, which end at most
                    // three stages after the last projection, so none of them may reuse x's slot. It
                    // runs only when each projection feeds a sole-reader post_qkv chain.
                    let rope = [i, j, k].iter().all(|&p| {
                        post_bias
                            .iter()
                            .any(|&(a, param)| a == p + 1 && param & 8 != 0)
                    });
                    if let (false, true, Some(S(src))) = (_bf16, rope, stages[i].1[0]) {
                        last[src] = last[src].max((k + 3).min(stages.len() - 1));
                    }
                    i = k + 1;
                }
                for (p, stage) in stages.iter().enumerate().skip(1).map(|(i, s)| (i - 1, s)) {
                    let i = p + 1;
                    let (Stage::Point(add), [Some(a), Some(b), None], Some(_)) = stage else {
                        continue;
                    };
                    if key(p).is_some()
                        && matches!(add.op, Op::Binary(Binary::Add))
                        && (*a == S(p)) != (*b == S(p))
                        && add.b.row as usize == add.width
                        && (add.width == 1 || add.b.col == 1)
                        && last[p] == i
                        && !roots.contains(&p)
                        && !joined.0.iter().any(|g| g.contains(&p))
                    {
                        // The GEMM reads x while writing the sum, so the sum must not reuse x's slot.
                        if let Some(S(x)) = stages[p].1[0] {
                            last[x] = last[x].max(i);
                        }
                        bf16_residual.push(p);
                    }
                }
                if _bf16 {
                    let readers = |v: usize| {
                        let r: Vec<_> = (v + 1..stages.len())
                            .filter(|&j| stages[j].1.contains(&Some(S(v))))
                            .collect();
                        let gemm = |j: &usize| {
                            joined.0.iter().any(|g| g.contains(j))
                                || gate.is_some_and(|g| g.contains(j))
                                || bf16_residual.contains(j)
                        };
                        (!r.is_empty() && !roots.contains(&v) && r.iter().all(gemm)).then_some(r)
                    };
                    gate_input = gate.and_then(|[first, _]| match stages[first].1[0] {
                        Some(S(v)) => Some(v),
                        _ => None,
                    });
                    bf16_values = rms_gain
                        .iter()
                        .map(|&i| i + 1)
                        .chain(gate.map(|[first, _]| first + 3))
                        .chain(prefill.iter().map(|p| p.1))
                        .filter_map(|v| readers(v).map(|r| (v, r)))
                        .collect();
                }
            }
        }
        #[cfg(tensil_cuda)]
        let mut softmax = Vec::new();
        #[cfg(tensil_cuda)]
        let mut gated = Vec::new();
        #[cfg(tensil_cuda)]
        if limit.is_none() && matches!(_queue, super::Queue::Cuda(_)) {
            use super::Reduction;
            use crate::{pointwise::Op, Binary, Reduce, Unary};
            use Source::Stage as S;
            for (i, group) in stages.windows(4).enumerate() {
                let [(Stage::Project(gate), [Some(x), None, None], Some(g)), (Stage::Point(silu), [Some(S(a)), None, None], Some(s)), (Stage::Project(up), [Some(y), None, None], Some(u)), (Stage::Point(mul), [Some(S(b)), Some(S(c)), None], Some(m))] =
                    group
                else {
                    continue;
                };
                if x == y
                    && [*a, *b, *c] == [i, i + 1, i + 2]
                    && matches!(silu.op, Op::Unary(Unary::Silu))
                    && matches!(mul.op, Op::Binary(Binary::Mul))
                    && matches!((mul.width, mul.b.row, mul.b.col), (1, 1, 0) | (8960, 0, 1))
                    && [gate, up].into_iter().all(|w| {
                        w.widths() == (1536, 8960)
                            && matches!(w.0.host, crate::Weights::DenseBf16 { .. })
                    })
                    && matches!(&*g.rows, [row] if row.min() == 1)
                    && [s, u, m].into_iter().all(|p| p.out == g.out)
                    && (i..i + 3).all(|j| last[j] <= i + 3 && !roots.contains(&j))
                {
                    if let S(j) = x {
                        last[*j] = last[*j].max(i + 3);
                    }
                    gated.push(i);
                }
            }
            for (i, group) in stages.windows(7).enumerate() {
                let [(Stage::Point(scale), [Some(input), None, None], _), (Stage::Point(mask), [Some(S(a)), None, None], Some(causal)), (
                    Stage::Reduce(_, Reduction::Float(Reduce::Maximum)),
                    [Some(S(b)), None, None],
                    Some(max),
                ), (Stage::Point(sub), [Some(S(c)), Some(S(d)), None], Some(diff)), (Stage::Point(exp), [Some(S(e)), None, None], _), (
                    Stage::Reduce(_, Reduction::Float(Reduce::Sum)),
                    [Some(S(f)), None, None],
                    Some(sum),
                ), (Stage::Point(div), [Some(S(g)), Some(S(h)), None], Some(quot))] = group
                else {
                    continue;
                };
                let Op::Scale(scale) = scale.op else { continue };
                if !matches!(mask.op, Op::MaskCausal)
                    || !matches!(sub.op, Op::Binary(Binary::Sub))
                    || !matches!(exp.op, Op::Unary(Unary::Exp))
                    || !matches!(div.op, Op::Binary(Binary::Div))
                    || [*a, *b, *c, *d, *e, *f, *g, *h]
                        != [i, i + 1, i + 1, i + 2, i + 3, i + 4, i + 4, i + 5]
                    || (i..i + 6).any(|j| last[j] > i + 6 || roots.contains(&j))
                {
                    continue;
                }
                let [key] = &*causal.width else { continue };
                if key.max() > 768
                    || causal.causal_queries.is_none()
                    || [max, diff, sum, quot]
                        .iter()
                        .any(|g| g.rows != causal.rows || g.width != causal.width)
                    || [sub, div].iter().any(|p| (p.b.row, p.b.col) != (1, 0))
                {
                    continue;
                }
                if let S(j) = input {
                    last[*j] = last[*j].max(i + 6);
                }
                softmax.push((i, scale));
            }
        }
        let leaves = n + constants.len();
        if leaves
            .checked_add(stages.len())
            .is_none_or(|count| count > u32::MAX as usize)
        {
            return Err(Error::Invalid("too many row values"));
        }

        let mut locations = Vec::with_capacity(stages.len());
        let mut equal_rows = Vec::new();
        let mut ends = Vec::new();
        let mut scratch: Vec<usize> = Vec::new();
        let mut intervals = Vec::new();
        let mut geometry = Vec::with_capacity(stages.len());
        for (i, (stage, reads, shape)) in stages.iter().copied().enumerate() {
            let extent = if let Some(g) = shape {
                Extent::Shaped(g.clone())
            } else {
                let row_input = |dep| match dep {
                    Source::Leaf(i) => i as u32,
                    Source::Stage(i) => match geometry[i] {
                        Extent::InputRows(input) => input,
                        Extent::Shaped(_) => unreachable!("row program cannot read a shaped stage"),
                    },
                };
                let source = row_input(reads[0].unwrap());
                for &dep in reads[1..].iter().flatten() {
                    let side = row_input(dep);
                    if side != source && inputs[side as usize].0.rows != (1..=1) {
                        equal_rows.push((source, side));
                    }
                }
                Extent::InputRows(source)
            };
            let rows = *extent.rows(inputs).end();
            let (width, size) = stage.output_spec();
            let bytes = rows
                .checked_mul(width)
                .filter(|&count| count <= u32::MAX as usize)
                .and_then(|count| count.checked_mul(size))
                .filter(|&size| size <= isize::MAX as usize)
                .ok_or(Error::Invalid("row program exceeds index range"))?;
            let dst = if let Some(output) = roots.iter().position(|&root| root == i) {
                (leaves + output) as u32
            } else {
                let words = bytes.div_ceil(4);
                // Reads and writes of one dispatch can overlap in time.
                let free = (0..scratch.len())
                    .filter(|&s| ends[s] < i)
                    .min_by_key(|&s| (words.saturating_sub(scratch[s]), scratch[s]));
                let slot = free.unwrap_or_else(|| {
                    ends.push(0);
                    scratch.push(0);
                    ends.len() - 1
                });
                ends[slot] = last[i];
                scratch[slot] = scratch[slot].max(words);
                if repack_scalar {
                    intervals.push((i, last[i], words));
                }
                (leaves + roots.len() + slot) as u32
            };
            geometry.push(extent);
            locations.push(dst);
        }
        if repack_scalar {
            repack(
                &mut intervals,
                leaves + roots.len(),
                &mut locations,
                &mut scratch,
            );
        }
        let mut steps = Vec::with_capacity(stages.len());
        for ((stage, reads, _), &dst) in stages.into_iter().zip(&locations) {
            let [src, b, c] = reads.map(|r| {
                r.map_or(u32::MAX, |id| match id {
                    Source::Leaf(i) => i as u32,
                    Source::Stage(i) => locations[i],
                })
            });
            let mut stage = stage.clone();
            if let Stage::Point(p) = &mut stage {
                p.b.slot = b;
                p.c.slot = c;
            } else if let Stage::Index(spec) = &mut stage {
                spec.b = b;
                spec.c = c;
            } else if let Stage::Indexed(_, spec) = &mut stage {
                spec.ids = b;
            } else if let Stage::Matmul(rhs) | Stage::Conv2d(_, rhs) = &mut stage {
                *rhs = b;
            } else if let Stage::Concat(_, sides) = &mut stage {
                *sides = [b, c];
            }
            steps.push((stage, src, dst));
        }
        let bytes = scratch
            .iter()
            .try_fold(0usize, |sum, &n| sum.checked_add(n))
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::Invalid("row scratch too large"))?;
        let budget = limit.unwrap_or(usize::MAX);
        if bytes > budget {
            // Under Bf16Inputs this keeps the BF16 GEMMs and drops flash attention,
            // post-QKV and RMS fusion.
            #[cfg(tensil_metal)]
            if !prefill.is_empty() {
                return Self::schedule_fp32(
                    outputs,
                    inputs,
                    limit,
                    &super::Queue::Scalar,
                    false,
                    _fp32,
                    repack_scalar,
                );
            }
            #[cfg(tensil_metal)]
            if fp32_planned {
                return Self::schedule_fp32(
                    outputs,
                    inputs,
                    limit,
                    _queue,
                    _bf16,
                    false,
                    repack_scalar,
                );
            }
            return Err(Error::Capacity {
                needed: bytes,
                available: budget,
            });
        }
        #[cfg(tensil_metal)]
        let gate_before = gate_up.map(|(first, _)| first);
        #[cfg(tensil_metal)]
        let remaining = (budget - bytes) / size_of::<f32>();
        #[cfg(tensil_metal)]
        let gate_up = gate_up.filter(|&(_, words)| words <= remaining);
        #[cfg(tensil_metal)]
        let joined = if joined.1 + gate_up.map_or(0, |(_, words)| words) <= remaining {
            joined
        } else {
            (Vec::new(), 0)
        };
        // A BF16 value stays BF16 only while every reader still runs a BF16 GEMM, and a
        // SwiGLU output only while its gate/up GEMM still writes it.
        #[cfg(tensil_metal)]
        let bf16_scratch = {
            let gemm = |j: &usize| {
                joined.0.iter().any(|g| g.contains(j))
                    || gate_up.is_some_and(|(first, _)| *j == first || *j == first + 2)
                    || bf16_residual.contains(j)
            };
            let mut kept: Vec<_> = bf16_values
                .iter()
                .filter(|(v, r)| {
                    (gate_before.is_none_or(|first| *v != first + 3) || gate_up.is_some())
                        && r.iter().all(gemm)
                })
                .collect();
            // The SwiGLU kernel loads BF16 only when it also stores BF16.
            if let Some(first) = gate_before {
                let has = |v: usize| kept.iter().any(|(w, _)| *w == v);
                if gate_input.is_some_and(has) != has(first + 3) {
                    kept.retain(|(v, _)| Some(*v) != gate_input && *v != first + 3);
                }
            }
            let mut marks = (Vec::new(), Vec::new());
            for (v, r) in kept {
                marks.0.push(*v);
                marks.1.extend(r);
            }
            marks.0.sort_unstable();
            marks.1.sort_unstable();
            marks.1.dedup();
            marks
        };
        equal_rows.sort_unstable();
        equal_rows.dedup();
        let output_extents = outputs
            .iter()
            .zip(roots)
            .map(|(v, root)| {
                let extent = match &geometry[root] {
                    Extent::InputRows(source) => Extent::InputRows(*source),
                    Extent::Shaped(_) => Extent::Shaped(v.dims.clone().unwrap()),
                };
                (v.width, extent)
            })
            .collect();
        Ok(Schedule {
            #[cfg(tensil_cuda)]
            softmax,
            #[cfg(tensil_cuda)]
            gated,
            steps,
            #[cfg(tensil_metal)]
            post_bias,
            #[cfg(tensil_metal)]
            rms_gain,
            #[cfg(tensil_metal)]
            residual,
            #[cfg(tensil_metal)]
            prefill: prefill
                .into_iter()
                .map(
                    |(first, end, q, k, v, heads, groups, scale)| crate::metal::Prefill {
                        first: first as u32,
                        end: end as u32,
                        q: locations[q],
                        k: locations[k],
                        v: locations[v],
                        heads: heads as u32,
                        groups: groups as u32,
                        scale,
                    },
                )
                .collect(),
            #[cfg(tensil_metal)]
            gate_up,
            #[cfg(tensil_metal)]
            joined,
            #[cfg(tensil_metal)]
            bf16_residual,
            #[cfg(tensil_metal)]
            bf16_scratch,
            #[cfg(tensil_metal)]
            p512_swiglu,
            constants,
            geometry,
            scratch,
            outputs: output_extents,
            equal_rows,
        })
    }
}

#[cfg(all(test, tensil_cubecl))]
#[test]
fn broadcast_binary_specializes_the_width_not_the_row_count() -> Result<()> {
    use crate::{
        broadcast_binary::{source, Target},
        Input, Tensor,
    };
    let rows = Dim::dynamic(1..=8)?;
    for (width, fixed) in [(Dim::from(17), true), (Dim::dynamic(1..=17)?, false)] {
        let x = Tensor::input(&Input::new((rows, width))?);
        let b = Tensor::input(&Input::new([width])?);
        for (tensor, lowered) in [
            (x.add(&b)?, true),
            (x.sub(&b)?, true),
            (x.div(&b)?, true),
            (x.maximum(&b)?, true),
            (x.minimum(&b)?, true),
            (x.mul(&b)?, true),
        ] {
            let Node::Apply(Stage::Point(p), _, Some(g)) = &*tensor.value.node else {
                panic!()
            };
            let eligible = Extent::Shaped(g.clone()).specializes_binary(p);
            assert_eq!(eligible, fixed && lowered);
            if eligible {
                for (target, qualifier, expected) in [
                    (
                        Target::Cuda,
                        "extern \"C\" __global__",
                        [
                            "floatconst*const",
                            "float*const",
                            "floatconst*const",
                            "uint32_tconst",
                        ],
                    ),
                    (
                        Target::Metal,
                        "[[kernel]]",
                        [
                            "devicefloatconst*const[[buffer(0)]]",
                            "devicefloat*const[[buffer(1)]]",
                            "devicefloatconst*const[[buffer(2)]]",
                            "uint3const[[thread_position_in_grid]]",
                        ],
                    ),
                ] {
                    let text = source(p.spec(), target)?;
                    let (prefix, entry) =
                        text.to_str().unwrap().split_once("broadcast_add(").unwrap();
                    assert!(prefix.lines().last().unwrap().contains(qualifier));
                    let (params, _) = entry.split_once('{').unwrap();
                    let abi: Vec<_> = params
                        .trim_end()
                        .strip_suffix(')')
                        .unwrap()
                        .split(',')
                        .map(|arg| {
                            let (decl, slot) = arg.split_at(arg.find("[[").unwrap_or(arg.len()));
                            let mut words: Vec<_> = decl.split_whitespace().collect();
                            words.pop(); // The compiler assigns the parameter names.
                            words.retain(|&w| w != "__restrict__");
                            words.concat() + slot.trim()
                        })
                        .collect();
                    assert_eq!(abi, expected);
                }
            }
        }
    }
    Ok(())
}
