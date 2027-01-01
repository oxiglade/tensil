# Qwen4 sparse attention for 1–16 causal rows

Run `cargo run --locked` here to emit two partial kernels and a shared merge.
Compile each separately with fast math off. All use 256 × 1 × 1 threads per
threadgroup and require SIMD width 32. The grids below count threadgroups.

## Batched dispatch

For `B` consecutive queries in one sequence, dispatch `qsa_partial` or
`qsa_int8` with `(2,33,B)`, make scratch writes visible, then dispatch
`qsa_merge` with `(16,1,B)`. Z selects a row in these tight row-major buffers:

| Buffer | Partial slot | Merge slot | Shape |
| --- | --- | --- | --- |
| QG | 0 | 0 | `f32[B,16,2,256]` |
| K, V | 1, 2 | | FP32 cache `[capacity,2,256]` or INT8 path's exact `f32[B,2,256]` each |
| Token IDs | 3 | | `u32[B,2051]` |
| Count and absolute position | 4 | 2 | `u32[B,2]`, each `[n,pos]` |
| Scratch | 5 | 1 | `f32[B,33,16,258]` |
| Page offsets, packed words | 6, 7 | | Shared INT8 history as below |
| Gated output | | 3 | `f32[B,16,256]` |

The selector enforces causality: use `select_indices` semantics with visible
length `pos + 1` for each row. Only its first `n` IDs are read, without a
dense mask. A count above 2,051 skips that row and leaves its output untouched.
Stage all batch rows in the shared cache before partial dispatch. For INT8,
also bind the exact current buffers. Query `r` reads exact K/V at `r` for
`id == pos` and packed K/V for every earlier ID, including those in this
batch. Commit the logical cache length only after success.

## Single row

For FP32, after Q/K normalization and rotation in `../src/qsa.rs`, write current K
and raw V to cache row `pos` before dispatch. Commit the new logical cache
length only after the step succeeds. Use finite FP32 inputs and scores,
contiguous row-major buffers and zero-based u32 indices. All indexing is
unchecked. Each cache offset `512 * id + 511` must fit in u32.

1. `qsa_partial`: dispatch `(2, P, 1)` where `P = ceil(n / 64)`. Bind slots
   0–5 in order: QG `[16,2,256]` (query then raw gate), K `[capacity,2,256]`,
   V `[capacity,2,256]`, expanded token IDs `u32[n]` from `select_indices`
   including the unfinished tail, count `u32[1] = [n]`, scratch `[P,16,258]`.
   IDs must be in `0..=pos`. Each SIMD group handles one query head, eight
   consecutive heads per KV head. They read the same rows directly, relying
   on cache reuse. Each split stores its max scaled logit (scale 1/16), sum
   of shifted exponentials and 256 unnormalized weighted values.
2. Make scratch writes visible to `qsa_merge`, then dispatch `(16,1,1)`.
   Bind slots 0–3: QG, scratch, count, output `[16,256]`. The merge rescales
   each split to a common maximum and applies the sigmoid gate. Feed the
   result straight to `attn_output.weight`. Do not gate a second time.

At most 2,051 IDs need 33 splits and 544,896 bytes of scratch. To avoid a
count readback, dispatch 33 splits with that full allocation. Extra splits
read no IDs and the merge ignores them. For zero IDs, skip partial and bind
valid dummy scratch for merge, which writes zeros.

## INT8 history keeps the current row exact

Replace `qsa_partial` with `qsa_int8` on the same grid. Slots 0–7 are QG,
current normalized and rotated K `[2,256]`, current raw V `[2,256]`, IDs,
`u32[2] = [n,pos]`, scratch, page offsets and packed words. Keep both current
buffers FP32. An ID equal to `pos` reads only those buffers, regardless of
its rank. Reuse `qsa_merge` unchanged with the same count buffer. A single
query can defer packing its current row until after the step succeeds.

Slot 6 holds one u32 **word offset** into slot 7 per logical page. For each
`id < pos`, the row begins at `offsets[id / 256] + (id % 256) * 272`.
Keep all word indices in u32 range. Bind dummy buffers if history is empty.
Each page holds 256 rows of 1,088 bytes. Each row has eight K blocks then
eight V blocks in head order, four blocks per head. Each block contains
one FP32 scale word then 64 signed bytes, lowest byte first in each u32.
Use `max(abs(x))/127` and rounded `x/scale` as in `qsa.rs`, with zero codes
for zero scale. Write these fields explicitly: Rust's `Block` and tuple
layout do not guarantee this wire format. Decode only the selected lanes
in registers. No expanded history or gather buffer is needed.

## Offline check

`cargo test --locked -- --nocapture` requires a C++17 compiler. The test
runs the generated kernel bodies on the CPU, replacing Metal address spaces
and replaying `simd_sum` in lane order. It compares all gated channels to
Tensil's CPU attention with the oracle's gathered rows. For INT8 it reverses
physical pages and dequantizes history before the CPU gather. This checks indexing
and arithmetic. Metal compilation, SIMD reduction order and M2 speed still
need a device check.
