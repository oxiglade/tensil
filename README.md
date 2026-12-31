# Tensil

Tensil is an experimental Rust tensor library. Its default build has no crate dependencies. A `Tensor<R,T>` describes a computed value; `TensorView<'a,R,T>` borrows host storage. Rank is known at compile time. Prepare a plan once, then bind buffers for each run:

```rust
let tokens = Dim::dynamic(1..=512)?;
let x = Input::<2>::new((tokens, 4))?;
let mut outputs = Outputs::new();
let sum = outputs.request(&Tensor::input(&x).sum(0)?);
let mut exec = outputs.prepare_in(device.workspace()?)?;
let mut a = x.reserve(device)?;
let mut y = sum.reserve(device)?;
a.fill([2, 4], |i| i as f32)?;
exec.run(&a, [sum.bind(&mut y)])?;
assert_eq!(y.shape(), Some([1, 4]));
assert_eq!(y.read()?, &[4., 6., 8., 10.]);
```

`prepare_in` gives `exec` its own workspace, so you only pass inputs and outputs to `exec.run`. To share one workspace across plans or queue dependent Metal plans without waiting between them, keep the workspace yourself: `let plan = outputs.prepare(&mut ws)?;` then `plan.run(&mut ws, …)`.

`Input::reserve` gives the buffer its input slot. Pass one buffer by reference or several as a tuple, in any order. Use `slot.bind(&previous_output)` to supply a buffer from another slot for one run. Output bindings stay explicit.

Each `Dim::dynamic` declares an independent, nonempty extent. Reuse the same `Dim` on axes that must agree. Reshape can regroup fixed factors around a dynamic axis. On a prepared tensor, `x.swap_axes(1, 2)?` exchanges two axes. `x.move_axis(1, 3)?` moves channels from NCHW to NHWC, keeping height and width in order. Use `permute` for a general reordering. Computed views materialize compactly, with at most 16 axes for a nontrivial permutation or broadcast. `sum`, `max`, `argmin` and `argmax` keep the reduced axis at length one; `softmax` normalizes over the named axis. The [Qwen caller](experiments/qwen25-dense) uses the same prepared plan for a prefill chunk and a single decode row.

`x.narrow(axis, start, len)?` selects a fixed window; `x.tail(axis, len)?` selects the last `len` elements of the live axis. Both keep the rank, and the nonempty window must fit the smallest declared extent. Apply the window before a permutation when possible: the window materializes, so slicing after a permutation can copy the whole source first.

`image.flatten::<3>(1..=2)?` turns `[batch, height, width, channels]` into `[batch, height × width, channels]`. Both endpoints count. `tokens.unflatten::<4>(1, [height, width])?` restores the image shape. The axes you combine or expand must be fixed, but the batch can stay dynamic. Omit the rank when Rust can infer it.

`let y = x.unsqueeze::<3>(1)?;` inserts a size-one axis between the two axes of a matrix, even if both are dynamic. `y.squeeze::<2>(1)?` removes that axis only if its size is fixed at one. Use `flatten` or `unflatten` to combine or split fixed axes and `reshape` for more general regrouping.

`let [value, gate] = projected.split_axis(2)?;` halves the third axis. The array length sets the number of parts. It must be positive and divide the fixed axis evenly. Each part keeps the other dimensions, including dynamic ones, and materializes like `narrow`. A single part reuses the input.

For nearest-neighbor upsampling by whole factors, use `x.repeat_interleave([1, 1, 2, 3])?`. This repeats each pixel of an NCHW image twice vertically and three times horizontally in one broadcast. Each axis takes a positive factor. Use 1 for dynamic axes and any axis you want to keep unchanged.

`IoBuffer::shape()` reads host metadata without fetching device data. An unused buffer or a failed ordinary output has no readable value. A rejected binding leaves all previous results and their shapes intact. A completed output can bind as the input to another plan without a host read.

`outputs.with_scratch_limit(bytes)` caps intermediate storage for one plan, whether it borrows a workspace with `prepare` or owns one with `prepare_in`. The planner can choose a smaller route to fit. Zero allows no scratch. Any explicit cap, including `usize::MAX`, rules out CUDA routes whose scratch the planner cannot account for. Omit the cap for unrestricted planning.

A plan from `prepare` is immutable and can be shared between workspaces. Both `exec.run` and `plan.run` validate the bindings and submit work. Success does not guarantee that the device has finished. Tensil orders dependent work and waits before it exposes or overwrites host data. Calls that return host views or model logits return completed values. A shape describes the submitted extent, not proof that its contents are valid. On a discrete device the first `read` or `view` can block on a download, and `write_rows` can synchronize an upload.

On Metal, the first access that needs pending work to finish drains the workspace's pending submissions (up to 64) and checks them in order. A failure invalidates outputs written by that submission and by later submissions in the batch. Reading an invalidated output returns `Error::Submission(id)`. The ID is an opaque process-local token; the Metal log records the same ID with the device error. The workspace reports the failure once on its next run even if a buffer access already reported it.

`TENSIL_DECODE_ONE_CB=1` is an experimental Metal switch outside the public API. Set it before starting the process. Metal reads it once, and any other value besides unset makes stage runs fail. It applies to all eligible asynchronous stage runs, including prefill. The first run on an idle workspace commits immediately. Later runs can share a command buffer until the workspace drains or needs a separate command buffer. A run that can fail partway through encoding takes its own buffer. Unset, each run gets its own.

If a shared command buffer fails, `Error::Submission` names its first submission. Every output written in that buffer or later in the pending batch is invalid, even a cache appended before the failing operation. Earlier completed writes survive only if no invalid submission overwrote them. Rebuild invalid caches from known good data before continuing. Retrying just the last token cannot restore them.

`let (prefix, dest) = rows.append_rows(keys, &mut outputs)?;` appends FP32 rows of fixed width to a caller-owned buffer. `keys` describes the row count **after** the append. Use `prefix` later in the expression and pass `dest.bind(&mut cache)` to `run`. Registering the destination here makes the write part of the plan even if nothing reads `prefix`.

A fresh or cleared buffer starts a sequence. On a checked index error, `run` drains the batch and keeps each append destination's previous prefix. Retrying overwrites the uncommitted tail. Other dispatch errors invalidate the bound destinations. On a healthy device, clear or refill an invalidated buffer before appending again; `clear()` keeps its storage. Do not retry on a lost device or context. Separate runs do not roll back together.

`Tensor::constant([hidden], &scale)?` copies a slice into the graph. `Tensor::constant_owned([hidden], scale)?` takes ownership of the vector without copying its elements. Both create a fixed-shape constant. The plan places it on the device at prepare time, outside the scratch limit. Use constants for scales, biases and small tables; use an `Input` for values that change between runs. Use `Linear` for weight matrices that need packed storage or tuned projection kernels.

Binary operations broadcast to the left operand’s rank. If the right operand has more axes, call `broadcast_to` on the left first. For elementwise add and multiply, put a bias or scale matching the trailing axes on the right to avoid copying its broadcast. Write an FP32 scalar multiplier on the right too: `&scores * 0.5`. A scalar also adds, subtracts and divides on the right and adds, multiplies and subtracts on the left, as in `1.0 - &x`, which gives the subtraction's bits except for the sign of a NaN. `x.compare(Comparison::Less, &y)?` gives a `u8` mask, `mask.select(&a, &b)?` takes `a` where the mask is nonzero and `b` elsewhere, `mask.logical(Logical::And, &other)?` and `mask.logical_not()` combine masks, and `x.cast::<u32>()` converts elements as Rust's `as` does. `x.unary(Unary::Tanh)` and `x.binary(Binary::Pow, &y)?` reach every `Unary` and `Binary` variant; `tanh`, `relu`, `neg`, `log`, `erf`, `square`, `reciprocal`, `rsqrt`, `div`, `pow`, `maximum` and `minimum` are also methods, and `&x / &y` divides. New operations belong on `Tensor`. There is no rank-two conversion between `RowProgram` and `Tensor`.

`x.scan(axis, Scan::Sum, ScanMode::ForwardInclusive)?` computes a cumulative sum along an axis without changing the shape. Use `ReverseInclusive` for a suffix sum, or an exclusive mode to leave each position's own value out of the fold.

`Tensor::matmul` contracts the last left axis with the penultimate right axis. It broadcasts singleton batch axes and reads consecutive axis permutations through strides without copying the operand. An explicit `broadcast_to` after a permutation still materializes the permutation. Reshape vectors to matrices first. For a shorter left operand, reshape it with leading ones. If an operand needs both a reshape and a permutation, reshape first when the layout allows it: reshaping a permuted cache can force a full cache copy on every run. The same prepared plan and device give repeatable FP32 results; accumulation order may differ between implementations.

`scores.mask_causal()?` takes the last two axes as queries and keys and requires at least as many keys as queries. It aligns their ends and replaces future scores with −∞, even if the original score was NaN. `scores.mask_window(width)?` applies the same rule and also masks every key more than `width − 1` positions before a query's last visible key. A general additive mask still uses ordinary addition. No mask skips terms in the following `P @ V`: a zero probability times NaN or infinity contributes NaN to that output column.

Host arithmetic on `TensorView` and free functions on slices is frozen. Use `Tensor` for new model arithmetic. Existing eager CPU callers can still borrow host slices directly:

```rust
let x = TensorView::view_rows(&[[1., 2., 3.]]);
let w = TensorView::view_rows(&[[1., 0., -1.], [0., 1., 0.]]);
let mut storage = [0.; 2];
let y = x.matmul_into(&w.transpose(), &mut storage)?;
assert_eq!(y[[0, 0]], -2.);
```

`TensorView::view(slice, shape)` checks the slice length. `reshape`, `permute`, `narrow` and `broadcast_to` borrow the original storage; a reshape that would need a copy returns an error. `take_into` gathers indices along one axis. `add_into`, `mul_into`, `swiglu_into` (`silu(gate) * up`) and `sum_axis_into` write row-major results into the caller’s output prefix. Matrix `transpose` swaps strides. `dot(a, b)` takes equal-length slices and returns a scalar. None of these CPU operations allocates.

`TensorView::from_slice` preserves the element type for host views, including `u32` indices and `bool` masks. Shape operations and `take_into` work on any `Copy` element. `compare_into` compares FP32 views and writes a boolean mask; `mask.select_into` selects between two views of the same type without converting values. Broadcast operands to the same shape first. The default `TensorView::view` constructor and prepared projection buffers use FP32.

`Layout` holds shape, strides and offset without borrowing storage. Compose `slice`, `diagonal`, `reshape`, `permute` and `broadcast_to` before preparing a copy. `prepare_copy` preserves the element type, `prepare_bitcopy` preserves equal-width bits and `prepare_cast` uses Rust numeric `as` semantics. All three materialize into a dense row-major prefix. I/O elements are `f32`, `u32`, `i32`, `u16` or `u8`.

```rust
let mut input = device.reserve_io::<f32>(12)?;
let mut output = device.reserve_io::<u16>(12)?;
let mut workspace = device.workspace()?;
let cast = device.prepare_cast(Layout::contiguous([3, 4])?.transpose())?;
input.fill(12, |i| i as f32 + 0.5)?;
cast.run_into(&mut workspace, &input, &mut output)?;
assert_eq!(output.read()?, &[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]);
```

A completed output can be another plan’s input without a `read()`. On Metal the host borrows the same shared bytes. On discrete CUDA the first host read of a device-written output uses staging reserved with that I/O buffer. Calling `fill` replaces the active prefix and does not fetch the previous contents.

On Metal, a materialization checks its workspace and source even if the layout has zero elements. If either reports an earlier submission failure, the copy leaves the destination unchanged. If the copy's own dispatch fails, the destination has no active elements. On a healthy device, `clear()`, a successful refill, or a successful full copy makes an invalidated output usable again. An empty copy also replaces the output, without dispatching a kernel.

Use `fill_with(len, |dst| ...)` to run a host operation directly on a zeroed slice of the buffer. `run_into` requires the fixed input extent; `run_active_rows_into` accepts fewer whole leading storage rows in an input reserved at the prepared maximum. Inner strides may reverse or broadcast, but the leading axis must still step by one storage row. Bind a materialization's FP32 output with `slot.bind_io(&buffer)?` to feed it straight into the projection.

`RowProgram` runs row copies, projections, numeric casts and elementwise operations with one device completion. `RowProgram::new` starts with FP32; `RowProgram::<T>::typed` starts with another I/O element type. A copy layout describes one row, so the same view applies to every active row. Here the projection consumes reversed rows and the caller requests only the integer result:

```rust
let weights = Linear::from_rows(vec![[2., -3., 1.], [1., 2., 3.]])?;
let reverse = Layout::contiguous([3])?.slice(0, 2, 3, -1)?;
let input = weights.input(1..=5);
let rows = RowProgram::new(&input)?.copy(reverse)?.project(&weights)?.cast::<i32>();
let mut outputs = Outputs::new();
let result = outputs.request(&rows);
let plan = outputs.with_scratch_limit(100).prepare(&mut workspace)?;
let mut x = device.reserve_io(15)?;
let mut y = result.reserve(device)?;
x.fill(3, |i| [0.5, 1.75, 2.25][i])?;
plan.run_bound_into(&mut workspace, [input.bind_arg(&x)], [result.bind(&mut y)])?;
assert_eq!(y.read()?, &[0, 7]);
```

At five rows, the reversed FP32 input needs 60 bytes and the projected FP32 rows need 40. A 99-byte limit fails at preparation. Preparation reserves scratch for intermediate values until their last read. Serial plans share slots; each slot retains its largest reservation. The limit covers this plan's scratch, not I/O, weights, earlier reservations or driver memory. A second worker can share the plan after calling `plan.reserve_workspace(&mut other_workspace)?` during setup.

For a single typed result, `RowProgram::prepare` returns a `RowPlan` that takes the destination directly. Here `usize::MAX` means unrestricted planning. With `Outputs`, omit `with_scratch_limit` for the same policy.

Elementwise stages can read a named input or another computed row. Preparing one output schedules only its reachable stages; two uses of the same row share its computation. For example, a SwiGLU uses an ordinary multiply:

```rust
let gate = RowInput::matrix(1..=5, 128)?;
let up = RowInput::matrix(1..=5, 128)?;
let plan = RowProgram::new(&gate)?.unary(Unary::Silu)
    .binary(Binary::Mul, &up)?.prepare(&mut workspace, usize::MAX)?;
plan.run_bound_into(&mut workspace, [up.bind_arg(&u), gate.bind_arg(&g)], &mut y)?;
```

Bind each slot once, in any order, even if several stages read it. A side input with one column repeats across the row; one declared as `1..=1` repeats across rows. Other axes must match. To broadcast or slice the primary within a row, use a `copy` node with the corresponding layout. ReGLU and GEGLU use `Relu`, `Gelu`, `GeluTanh` or `GeluQuick` followed by multiplication. `clamped_swiglu` also supports clipping the gate and shifting the up branch. Use separate gate and up slots or materialize the two views of packed rows first.

Computed operands must have the receiver's row range. A one-column reduction broadcasts across its own row. For example, `logits.softmax()?` prepares the same computation as:

```rust
let e = logits.binary(Binary::Sub, &logits.reduce(Reduce::Maximum))?.unary(Unary::Exp);
let probabilities = e.binary(Binary::Div, &e.reduce(Reduce::Sum))?;
```

Use `RowOutputs` to request the results of one evaluation. For example, bias can change the selected expert IDs without changing the scores used to weight them:

```rust
let ids = scores.binary(Binary::Add, &bias)?.topk_indices(2)?;
let selected = scores.take_along(&ids)?;
let weights = selected.binary(Binary::Div, &selected.reduce(Reduce::Sum))?;
let mut outputs = RowOutputs::new();
let ids = outputs.request(&ids);
let weights = outputs.request(&weights);
let plan = outputs.with_scratch_limit(scratch_limit).prepare(&mut workspace)?;
plan.run_bound_into(&mut workspace, [slot.bind_arg(&x), bias.bind_arg(&b)],
                    [ids.bind(&mut routes), weights.bind(&mut gates)])?;
```

The plan sorts once. Independent branches may request results with different row ranges. At run time, pass an array of bindings in any order; its length is known at the call site. Each handle accepts only a buffer of its element type. The outputs can feed later plans without a host read. A validation error preserves every output.

Arithmetic and comparisons take FP32 without implicit promotion. `FloorDiv` computes `floor(x / y)` after FP32 division; `Remainder` computes a separate sign-adjusted remainder. Comparisons and classifications return `u8` masks; logical operations treat every nonzero byte as true. Use `.is_close(...)?.all()` or `.compare(Comparison::Equal, rhs)?.all()` for a result per row. Bitwise operations use `u32`.

`RowProgram` reductions, scans and ordering operate across the columns of each nonempty row. Sum, product, extrema and log-sum-exp fold in column order in FP32; a reverse scan visits columns in reverse order. Mean divides the ordered sum by the width: `[1e8, 1, -1e8, 1]` gives a sum of `1` and a mean of `0.25`. Variance and standard deviation use a centered second pass. Scalar and CUDA use FP64 intermediates for these statistics, normalization and even-width median. Metal uses scaled, compensated FP32 for variance and normalization, and avoids overflow when averaging the two middle values. The statistics and norm fixtures compare finite results at relative tolerances of 2e-6 to 3e-6 with absolute floors near zero; this is not a worst-case error bound.

`argsort` orders FP32 values and produces stable `u32` indices, with NaNs last in both directions. `partition` and `topk_indices` currently sort the whole row. `take_along` takes `u32` indices and gathers any supported element type without changing its bits. To sort or deduplicate integer values via an FP32 cast, every integer from −16,777,216 through 16,777,216 is exact; larger adjacent IDs can collapse to the same value.

FP32 `scatter` applies duplicate updates in column order, so replacement keeps the last and addition includes every update. An out-of-range active index fails the batch and leaves ordinary outputs empty. CUDA reads back one four-byte status word for a checked batch; Metal reads a shared word after completion. A gather from `argsort` or `topk_indices` in the same plan needs no status word when the sorted row is no wider than the source of the gather. `RowProgram` retains that bound when slicing the indices. Shaped `argmin` and `argmax` also bound their IDs by the source axis's maximum extent. A gather, embedding or indexed projection can use that bound in the same plan. Narrowing or reordering the shaped IDs loses it. Both APIs check IDs bound as an external input.

`unique(capacity, fill)` returns sorted FP32 values and a `u32` count for each row. It pads short results with `fill` and keeps the smallest `capacity` values on overflow; the count is never truncated. Signed zeros form one group, retaining the first sign, and each NaN counts separately. Preparing the two outputs separately sorts twice. `masked_scatter` consumes one update per nonzero mask byte within each row. Unused updates are ignored; when updates run out, the remaining destination values stay unchanged. A width-one update is consumed once, not broadcast.

`normalize(kind, group_width, eps)` divides each row into equal, contiguous groups. For layer normalization, use `Norm::Centered` with the full row width; for grouped centering, use the number of columns in each group. Both centered and RMS normalization add `eps` before taking the square root. L2 normalization divides by the larger of the group's Euclidean norm and `eps`. Apply affine weights and bias with `binary` after normalization.

On Apple7 and newer Metal GPUs, a single ungrouped 1536-wide RMSNorm row uses lane-local compensated sums followed by a SIMD reduction, so rounding can differ across row partitions and devices.

Selection preserves the chosen element's bits, including a NaN payload or negative zero. Ordering, sign, step and rounding distinguish subnormals from zero; rounding breaks ties to even. Other Metal floating-point arithmetic may flush subnormal operands or results. Transcendental results need not match bit for bit: the numerical tests compare ordinary unary values to FP64 at 5e-6 relative tolerance. `ErfInv` uses 4e-5 in the interior and 1e-3 near ±1. Scalar erf-form GELU's CDF approximation reaches about 1% relative error at −8. These are checks at the tested inputs, not worst-case bounds.

For a shaped expert projection, `x.unsqueeze(1)?.indexed_project(&bank, &ids)?` shares the token activation without copying it. With a different activation per route, pass `[tokens, routes, k]` directly. IDs have shape `[tokens, routes]`; the result is `[tokens, routes, outputs]` in slot order, even for repeated IDs. In-plan top-k IDs need no bounds check when the bank covers the score axis. Reshaping those IDs preserves the bound; narrowing them or supplying external IDs requires a check.

The [gpt-oss diagnostic](experiments/expert-mlp/src/routed.rs) reshapes the biased projection to `[tokens, routes, k, 2]` and splits the last axis into gate and linear lanes. `gate.clamp(f32::NEG_INFINITY, 7.)?` caps only the gate’s upper tail. `sigmoid()` and ordinary arithmetic feed the down projection in the same plan. `gates.unsqueeze::<3>(1)?.matmul(&parts)?.squeeze::<2>(1)?` combines the `[tokens, routes, k]` result into one row per token. The fixed-route `indexed-check` reads only the final `[tokens, k]` values. `computed-check` takes only `x` and returns both the weighted sum and the four expert IDs in descending score order.

| Other inference operations | CPU | Metal | CUDA |
| --- | --- | --- | --- |
| `indexed_project`: select one `IndexedLinear` entry per token and route | All `Linear` weight formats | Homogeneous FP32 or MXFP4 bank | Homogeneous FP32 or MXFP4 bank |
| `ids.embedding(&table)`: decode one FP32 row per `u32` ID | All `Linear` formats | All formats, subject to scale limits below | All formats, subject to scale limits below |
| Grouped FP32 convolution (NCHW/OIHW, or NCL/OIK with `conv1d`) | `Tensor::conv2d` or eager views | `Tensor::conv2d` | `Tensor::conv2d` |
| Affine GroupNorm | FP32 views or reshape, LayerNorm and affine ops | Reshape, LayerNorm and affine ops | Reshape, LayerNorm and affine ops |
| Strided copy and numeric cast | Prepared; eager typed copy | Prepared | Prepared |
| Axis concatenation | `Tensor::concat` or eager views | `Tensor::concat` | `Tensor::concat` |
| NCHW nearest-neighbor resize | Eager views; reshape and broadcast for integer upscaling | Reshape and broadcast for integer upscaling | Reshape and broadcast for integer upscaling |
| NCHW bilinear resize (half-pixel centres, output size) and unpadded average pooling | `Tensor::interpolate`, `Tensor::avg_pool2d` | `Tensor::interpolate`, `Tensor::avg_pool2d` | `Tensor::interpolate`, `Tensor::avg_pool2d` |
| Elementwise math, comparisons, selection, logical and bitwise ops | Prepared row nodes; eager FP32 unary and selected binary ops | Prepared row nodes | Prepared row nodes |
| FP32 prefix sum, product, minimum, maximum and log-add-exp | `Tensor::scan` or `TensorView::scan_axis_into` on any axis | `Tensor::scan` on any axis | `Tensor::scan` on any axis |
| Sum, product, extrema, log-sum-exp, mean, population variance and standard deviation | FP32 strided axis or prepared row | Prepared, across columns | Prepared, across columns |
| Argmin/argmax, mask all/any, softmax, median, count nonzero and first differences | Prepared rows | Prepared rows | Prepared rows |
| Sort, top-k indices, partition, searchsorted, unique, gather, scatter, masked scatter and slice update | Prepared rows | Prepared rows | Prepared rows |
| RMS, centered and L2 normalization | Prepared FP32 groups; eager affine RMSNorm and LayerNorm | Prepared FP32 groups | Prepared FP32 groups |
| Split-half RoPE | Eager FP32 slices; prepared reshape, permute and 2×2 matmul | Prepared reshape, permute and 2×2 matmul | Prepared reshape, permute and 2×2 matmul |
| Batched FP32 matmul with broadcast batch axes | Prepared tensors; equal-rank eager views | Prepared tensors | Prepared tensors |
| Stateless scaled dot-product attention, including cross-attention | Eager FP32 views with optional boolean mask; prepared matmul, scaling and softmax | Prepared matmul, scaling and softmax | Prepared matmul, scaling and softmax |
| Causal grouped-query attention, with optional sink logits | Prepared | Prepared | Unsupported |
| Biased, interleaved gpt-oss expert | Prepared | Prepared | Unsupported |

`CausalAttention::prepare` reserves a fixed KV window and a maximum input batch. Pass token-major Q/K/V with RoPE already applied to Q and K. Each call appends the new rows; `position()` counts all tokens since the last `reset()`, including tokens that have fallen out of the window. Metal stages slices into prepared device buffers and waits before returning. For windows longer than 128 tokens, it computes softmax over successive 128-key tiles, so threadgroup storage does not grow with the window.

The [dense Llama caller](experiments/dense-llama/src/main.rs) runs all 30 layers of [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) on CPU using public operations. It widens BF16 weights at load and shares the embedding matrix with the output projection. To check the five-token prompt “The capital of France is”, pass that revision’s `model.safetensors` to `python3 experiments/dense-llama/oracle.py model.safetensors fixture 504 3575 282 4649 314` (NumPy required). Then run `cargo run --manifest-path experiments/dense-llama/Cargo.toml --release --locked --offline -- fixture`. It compares the last-token logits and three cached continuations against uncached FP64 inference, first with one prefill and then with a split prefill.

The [prepared attention example](experiments/dense-llama/examples/attention.rs) checks layer zero through the output projection and residual. It takes the rotation position from the key cache, including on retry after an invalid token. The same oracle exports the six token IDs and their attention residuals. Run `cargo run --manifest-path experiments/dense-llama/Cargo.toml --release --locked --offline --example attention -- fixture scalar`. For Metal or CUDA, enable the matching Cargo feature and replace `scalar` with `metal` or `cuda`.

The [diffusion caller](experiments/diffusion/README.md) reuses one prepared plan for six guided tiny Stable Diffusion U-Net calls. Its optional backend argument is `scalar` (default), `metal` or `cuda`. It checks every call against Diffusers on two trajectories, then repeats each with eight reusable output buffers and requires bit-identical surviving results. The scheduler and checkpoint loader belong to the caller; the `tensil` crate has no dependencies on them.

The dense CPU projection computes eight output columns together so the compiler can vectorize across columns without reordering each dot product. It uses stable Rust, with no SIMD crate or runtime ISA selector. The same source runs on x86-64, AArch64 and WebAssembly, including Wasm builds with `-C target-feature=+simd128`.

## Prepare a projection

Add `tensil = { path = "../tensil" }` to your crate's dependencies. In a fresh checkout, run `cargo fetch --locked` before building offline. Cargo resolves the pinned compiler crates even for a scalar build. Both `cuda` and `metal` compile them. Those pins are a git revision of Oxiglade's CubeCL fork, so `cargo publish` rejects them even apart from `publish = false`: crates.io has no release of that revision, and a release needs a published form of the pins first. `cargo run --locked --offline --example residual` runs the [3 → 2 FP32 residual](examples/residual.rs) at 7, 8, then 7 rows. On an Apple Silicon Mac, add `--features metal` to run it on Metal too; Metal uses the Xcode command-line tools at build time. On x86-64 Linux with an NVIDIA driver, add `--features cuda` to run it on `Device::Cuda`. No CUDA toolkit is needed.

```rust
let proj = Linear::from_rows(vec![[2., -1., 0.], [0., 1., 3.]])?;
let rows = Dim::dynamic(1..=512)?;
let (x, r) = (Input::new((rows, 3))?, Input::new((rows, 2))?);
let y = Tensor::input(&x).project(&proj)?.add(&Tensor::input(&r))?.relu();
let mut outputs = Outputs::new();
let out = outputs.request(&y);
let mut exec = outputs.prepare_in(device.workspace()?)?;
```

`x` and `r` share the dynamic `rows` dimension, so a run that binds 7 rows of one and 8 of the other returns `Error::Extent`. Reserve each buffer from its own input with `x.reserve(device)` and `r.reserve(device)`. A reserved buffer carries its input's slot, so `exec.run((&residual, &input), [out.bind(&mut result)])` matches buffers by slot, and passing them in the other order gives the same result. Bind a second result in the same array. The run allocates no Rust storage. On Metal it queues the work, and a submission failure can surface on the next run, bind or read.

An execution can outlive its `Linear`. You can prepare an execution and its buffers on one thread and move them to a worker.

Match `tensil::Error::Rows` when a batch falls outside the plan’s inclusive range, and `Error::Capacity` when storage is too short. Capacity counts rows for `Buffer::view`, `Buffer::fill_rows`, and `Block::run_into`, and FP32 elements for `TensorView::matmul_into`. Validation errors leave the destination unchanged. Bad bindings, mismatched shapes and mixed devices return `Error::Invalid`; backend limitations return `Error::Unsupported`. Device operations can return `Error::Device`. `Error` is non-exhaustive, so include a fallback match arm.

Pass `Linear::dense([outputs, inputs], values)` for FP32 weights, or construct a checked packed weight and pass it to `Linear::from`. Activations and outputs stay FP32 for all formats.

| Weight layout | Constructor | Scalar CPU | Metal | CUDA |
| --- | --- | --- | --- | --- |
| Row-major FP32 | `Linear::dense` | Yes | Direct or tiled | Direct |
| Row-major BF16 bits | `Linear::dense_bf16` | Yes | Direct or tiled | Unsupported |
| MXFP4, E2M1 + one UE8M0 byte per 32 weights | `MxFp4::from_parts` | Yes | Direct or tiled, scale bytes 2–252 | Direct, scale bytes 2–252 |
| Signed integers, 2 through 8 bits | `PackedInt::from_parts` or `PackedInt::quantize` | Yes | Direct, scale limits below | Direct |
| ModelOpt row-major NVFP4, E2M1 + one E4M3FN byte per 16 weights + FP32 tensor multiplier | `NvFp4::from_parts` | Yes | Direct, scale limits below | Direct |

`linear.gather_rows_into(indices, out)` reads selected weight rows on the CPU in any of these formats, including repeated rows. It decodes directly into the FP32 output rather than expanding the matrix at load. The gpt-oss caller keeps its embedding and vocabulary matrices in BF16; selecting a token widens one embedding row, and projecting logits widens each head weight before multiplication.

Use `ids.embedding(&linear)?` for rank-one or rank-two IDs in a prepared plan. The result appends the table width to the ID shape: `[tokens, routes]` expert IDs select `[tokens, routes, features]` bias values. Lookup and projection of the same `Linear` can share its encoded device weights. A GPU lookup reports an out-of-range ID before `run` returns. If the graph proves every ID fits the table, as when `topk_indices` selects among its rows, the lookup needs no status word. For the remaining checked operations, CUDA waits for the status word. Metal can skip that wait when every check is a lookup from a directly bound input with no pending use and all its live IDs are in range. This includes completed device-written inputs.

`PackedInt` restarts on a byte boundary at every output row. Signed two’s-complement codes start at the low bit and can cross bytes. Each row has a positive finite FP32 scale. `quantize` rounds ties to even and uses a symmetric range: at 2 bits it emits −1, 0 and 1, while `from_parts` also accepts −2. This layout is not a GGUF block format.

For NVFP4, pass unswizzled scale bytes `0x00..=0x7e` and the dequantization multiplier (`weight_scale_2` in ModelOpt). Packed loaders check scale fields and storage lengths. A finite scale can still produce an infinite FP32 weight; multiplying it by a zero activation yields NaN. NVFP4 combines the two scales first, so a zero code can also decode to NaN if their product overflows. Metal `prepare` rejects unsupported formats rather than running them on CPU.

Metal checks scales before uploading packed weights. For an integer row the scale must be normal, and multiplying it by the magnitude of the most negative code must stay finite. For NVFP4, each combined scale used by a block must be zero or give a normal weight at magnitude 0.5 and a finite weight at 6. These checks cover every possible code, even codes absent from the row or block.

The Metal signed integer and NVFP4 kernels use separate FP32 multiplies and adds in input order. The dense and MXFP4 kernels may contract a multiply and add, so even their direct paths can round differently from Scalar. Metal does not screen dense weights for subnormals. On M1, subnormal operands and results can flush to zero; use Scalar if you need gradual underflow.

For raw MXFP4 with at least 128 input features and 1–3 active rows, Metal can split each dot product across a 32-lane SIMD group on Apple7 or newer GPUs. On M1 and M5, a group computes four output columns when both widths are at least 2,048 and the output width is divisible by four. It reuses each load of eight FP32 activations across those columns. The group adds the lanes’ partial sums. This changes the rounding order relative to Scalar and to a fused projection, even with a zero residual. The kernel reads the original packed weights and needs no temporary buffer.

Each prepared Metal block has its own command queue, compiled pipelines and copy of the weights. Prepare it outside the inference loop. On supported GPUs, tiling requires the input width to be divisible by 32 and the output width by 64. A projection with 50,257 outputs uses the direct kernel even with a full batch.

For raw MXFP4 tiles with at least 768 inputs and more than 64 outputs, the M1 kernel reads 16 consecutive weights per thread and shares one scale across them. On M5 each thread stages eight adjacent FP32 activations from one row. A threadgroup computes 32 output columns, or 16 when the projection expands the feature width and the plan allows at most 128 rows. These kernels keep the original packed weights and FP32 accumulation order.

For signed INT4, Metal interleaves the packed bytes of up to 32 output rows during preparation. Neighboring GPU threads can then load neighboring bytes. The device copy uses the same number of bytes as the original; the caller still supplies ordinary row-major packed weights.

On eligible shapes, raw FP32 uses the tile from 1 active row and raw MXFP4 from 4. Fused projections keep the 32-row cutoff. On a base M1, the dense tile beat direct from one row on 2,880 → 5,760 and 1,536 → 2,048 projections, but neither kernel consistently won on 64 → 64 wall time. These are dispatch defaults, not performance guarantees. The MXFP4 tile decodes four weights at a time from the original bytes and reuses them across up to 32 rows. Crossing a dispatch boundary can change the last bits of the same FP32 row. No checkpoint or Python installation is needed for `cargo test --offline`.

For prepared rank-two Metal tensors, one live row can join two 1,536 → 8,960 BF16 projections of the same input when their only use is `silu(gate) * up`. The projections share one weight allocation. One FP32 kernel reads both projection results directly and writes the product. Multiple live rows still execute the two original projections separately. The plan stays materialized if an intermediate is requested, if the scratch limit cannot fit the extra 71,680 bytes, or if the activation pipeline or combined weight allocation is unavailable.

### Decode projections and rounding

For eligible one-row BF16 projections, Metal selects GEMV on M1 Max, M5 Max and the capability route. `TENSIL_DECODE_GEMV=wide4` selects the wide kernel on Apple7 or later. If a selected GEMV or its requested residual or K/V kernel cannot build, preparation returns a device error. The process caches build failures. To accept the tile's different summation order, restart with `TENSIL_DECODE_GEMV=tile` and unset `TENSIL_METAL_FUSE_RESIDUAL` and `TENSIL_DECODE_FUSE_QKV`. The tile switch replaces only default GEMV selections. On other routes, including base M2, it restores the ordinary projection choice.

`Device::bf16_route` reports the tile request (`decode_gemv_tile`) and counts failed preparations (`decode_gemv_prepare_failures`). `decode_gemv_dispatches` counts plain GEMV, `decode_wide4_dispatches` includes wide residuals, `residual_gemv_dispatches` counts residuals of either kind, and `fused_qkv_dispatches` counts fused K/V. `decode_gemv_bypasses` counts one-row calls that have GEMV prepared but need partial sums or an unfused residual. `decode_mma_dispatches` stays zero for existing readers.

These comparisons describe individual kernel choices. A matching source order alone does not establish identical bits on a device.

| Route | Reference and rounding evidence |
| --- | --- |
| M1 Max, M5 Max and capability, fused one-query attention | Can differ from separate score, softmax and value stages. The fused reduction groups even and odd terms separately. |
| M5 Max, 513 keys | Paired attention can differ from direct unfused attention. Partitioned attention merges eight partial results and can differ from paired. Nonfinite inputs can take the one-pass path instead. |
| M5 Max on Apple10, strict 512-row SwiGLU | Inferred to match separate MPP expansion and activation from the products and epilogue order. No direct bit check. |
| M5 Max, 512-row FP32 `rms_ordered_gain` | Inferred to match `rms_ordered` followed by a separate gain multiply. Both sum the 1,536 squares in the same order before scaling. |
| Apple8, one-row MXFP4 table | `generated_one_row_mx_matches_the_stock_kernel` compares bits with `project_mx_vec` for 2880 → 2880 and 5760 with random codes and scales. Only `generated=true cols=1` exercises this variant. |
| M1 Max, 512-row `expand16` | Inferred to match `mlp_k64`: both accumulate matrix slabs in ascending order. The stock-versus-generated tests compare each kernel with itself across implementations. |
| RTX 2070, CUDA G4 | The stated order matches `gated32` (ascending fused multiply-adds). The GPU check allows 0.002 error. |
| GTX 1060, generated one-row MXFP4 | Inferred to match generic FP4 from low-then-high nibble order without contraction. No direct parity test. |

## CUDA buffers keep a host mirror

The optional backend loads `libcuda.so.1` when first needed and the driver compiles embedded `sm_61` PTX. It uses CUDA device ordinal 0. Projection and materialization buffers use the same device storage and reserved host staging. Host fills invalidate the device copy.

`cuda-sm61-split` and `cuda-sm75-fast` are off by default and require both `cuda` and `cubecl`. NVRTC compiles the kernels during preparation. On compute capability 6.1 and 7.5 respectively, they enable the 32-row BF16 down projection from 8,960 to 1,536 columns without a fused residual. It uses 1.5 MiB of workspace for eight FP32 partial sums per output, added in ascending slice order. This changes rounding and does not need cuBLAS.

Only `cuda-sm75-fast` on compute capability 7.5 enables the other specialized projections and attention scores. The matching 512-row projection, gated and attention routes require cuBLAS 12 and return a device error if it is unavailable. A larger row capacity alone does not require the library.

With the experimental `cubecl` feature added to `metal` or `cuda`, a fixed-width FP32 pointwise add compiles the width and broadcast strides into the kernel during plan preparation. CubeCL's compiler reads its process-wide runtime configuration while lowering the Rust kernel. Tensil still owns the buffers, pipeline or module, and launch; it does not create a CubeCL device client. Runs bind the current buffers and row count. A width that varies between calls uses the generic pointwise kernel.

Without `cubecl`, every add uses the hand-written kernels. The `metal` feature always builds the pinned compiler crates because some routes use generated kernels by default. On the M2 family (Apple8 GPUs), these include the one-row raw MXFP4 projection from 2880 inputs to 2880 or 5760 outputs. The base M2 also uses generated kernels for 1536-wide RMSNorm, sums over fixed 4096-wide rows and `exp` on tensors with a fixed last dimension of 1536. The 40-core M5 Max has its own defaults below. The M3 and M4 keep the hand-written kernels unless `cubecl` is enabled.

For unfused dense projections with FP32 inputs, the base M2 uses generated tiles for 1536 inputs to 1536 outputs with FP32 weights at 32 or 512 rows, and 1536 inputs to 8960 outputs with BF16 weights at 512 rows. At one row it uses a generated vector kernel for BF16 weights at 8960 → 1536 and 4096 → 1024 only.

The base M2 ranks columns at widths 8–32 and uses a bitonic sorting network at widths 33–1024, at any row count. This also applies to the ordering step in sort, partition, median, unique and top-k. Unique counting and compaction stay hand-written. Plain `metal` keeps the hand-written projection or sort if the generated pipeline cannot be installed or its threadgroup is too large.

These kernels matched the hand-written results bit for bit on the 10-core base M2. The projection timings include output readback. Both one-row projections were neutral. The sort comparisons timed `argsort` at 4096 rows in both directions at selected widths, not every operation that sorts. Only the 10-core base M2 was timed, including 64 × 4096 for sum and 512 × 1536 for `exp`. The 8-core base M2 shares its name and GPU family and gets the same defaults without separate measurements.

The base M2 also defaults to the prefill route that `TENSIL_POST_QKV=prefill`, `TENSIL_PREFILL_RMS=lanes` and `TENSIL_FP32_ATTN=simd` select. It runs the MLP as `TENSIL_M1_PREFILL=mlp` with `TENSIL_M2_MLP_DOWN=tile` does: `mlp_k64` for the gate, up and down projections at exactly 32 rows, and at exactly 512 rows the expand16 gate and up projections with the fused SiLU×up and the hand-written down projection. The lanes RMSNorm, which takes every multi-row 1536-wide RMSNorm, and the generated FP32 attention sum in a different order than the hand-written kernels, so prefill and the decode after it give different bits than with `TENSIL_M2_PREFILL=stock`, which keeps the previous route for these defaults only. The first plan that reads the default, which can be any projection's, builds and checks both. If either fails, the process logs that once and keeps the previous route for the whole default, post_qkv and the MLP kernels included. The route record's `m2_prefill` field says which of the two choices ran. The fused Q/K/V and 512-row MLP kernels fall back to the previous route one by one if Metal can't build them; without expand16 the 512-row gate and up projections keep the stock route rather than `mlp_k64`, which gives other bits. Setting `TENSIL_PREFILL_RMS`, `TENSIL_PREFILL_ATTN=flash`, `TENSIL_FP32_ATTN` or `TENSIL_M1_PREFILL` replaces that part of the default, also under `TENSIL_M2_PREFILL=stock`. Only the 10-core base M2 measured this route, so it turns on only when the selected Metal device's registry entry reports exactly 10 GPU cores; the 8-core part, or a missing or unreadable count, keeps the previous route. The route record's `gpu_cores` field gives that count, or null.

On the 10-core base M2, `conv2d` also defaults to its generated twin for the 49 specs, each with its batch fixed at the measured size, where the twin matched the hand-written bits and won its race. The list is `M2_CONV` in `src/metal.rs`, which also holds one raced spec that came out neutral. A dynamic batch, every other spec, the 8-core part and a missing or unreadable core count keep the hand-written kernel. If the twin's source can't be generated, the process logs that once; if Metal can't build it, Metal logs the compile error on every attempt. Either way the plan keeps the hand-written kernel, and each substitution is counted under `conv2d` in the route record's `implementation_fallbacks`. `TENSIL_M2_CONV=stock` keeps the hand-written `conv2d` everywhere. `TENSIL_M2_CONV=generated` takes the twin for all 50 listed specs on any base M2, the 8-core part included, and fails preparation if Metal can't build it. Any other value makes every Metal `conv2d` preparation fail. Builds with `cubecl` ignore the setting, generate every `conv2d`, and fail preparation instead of falling back.

On the 10-core base M2, `matmul_dense` also defaults to `matmul_tiled`, a generated kernel that computes a 4×4 block of outputs per thread with each output's sums in the same order, for exactly three layouts of the diffusion attention at a 64×64 latent: the U-Net's self-attention scores and the VAE's scores and values. A layout matches only with fixed dimensions, the same shape, contraction width and both operands' strides as `M2_MATMUL` in `src/metal.rs`, and no offset into the right operand. Every other matmul, the 8-core part and a missing or unreadable core count keep `matmul_dense`. If Metal can't generate or build `matmul_tiled`, the plan keeps `matmul_dense` and counts each substitution under `matmul_tiled` in the route record's `implementation_fallbacks`. `TENSIL_M2_MATMUL=stock` keeps `matmul_dense` everywhere; any other value makes every Metal matmul preparation fail. Builds with `cubecl` ignore the setting.

On the 10-core M2, plain `metal` uses the generated `matmul_dense` for the one-token Q and K RoPE layouts (12 and 2 heads) and both attention products at exactly 33 keys. The shape, contraction width and both stride arrays must match `m2DenseLayout`, with no right operand offset. The generated `reduce_rows` handles dynamic attention maximum and sum at 12 rows of 33 keys. If generation or installation fails, the plan keeps the hand-written kernel and records the fallback. `TENSIL_M2_DECODE_ROWS=stock` disables both substitutions. `TENSIL_M2_MATMUL=stock` disables only the matmul substitution here. Other values fail preparation.

On the same M2, `broadcast_add` handles flat FP32 addition at 1, 32 or 512 rows of 1536 and multiplication at 32 rows of 8960. With a broadcast right-hand row it adds at one row of 256 or 1536 and multiplies at 1 or 32 rows of 1536. The last dimension must be fixed. `TENSIL_M2_POINTWISE=stock` keeps the hand-written kernel. Other values fail preparation for matching layouts. Generation or installation failure counts a fallback and keeps the hand-written kernel.

For a 151,936 × 1,536 BF16 table, plain `metal` uses generated `embedding` for 1, 32 or 512 rows on the 10-core base M2 and for 1 or 32 rows on the M5 Max. Other row counts, tables and GPUs keep the hand-written kernel. If generation or installation fails, the plan keeps the hand-written kernel and records an `embedding` fallback in `implementation_fallbacks`.

`TENSIL_M2_EMBEDDING=stock` and `TENSIL_M5_EMBEDDING=stock` disable the respective defaults. To keep the one-row M2 kernel but disable the 32- and 512-row cases, set `TENSIL_M2_EMBEDDING_PREFILL=stock`. An invalid `TENSIL_M2_EMBEDDING` value fails embedding preparation on every Metal GPU. Metal checks the prefill setting only when the generated M2 kernel is available and the M5 setting only on the M5 Max for the matching table. Both accept only `stock` when set. Builds with `cubecl` ignore all three settings.

Plain `metal` keeps the hand-written `post_qkv` and `decode_gemv` kernels whether you leave `TENSIL_M5_POST_QKV` and `TENSIL_M5_DECODE_GEMV` unset or set them to `stock`. Other values fail preparation. Metal checks the first setting only for FP32 post-QKV batches on a 40-core M5 Max and the second when preparing a projection on any Metal GPU. Builds with `cubecl` ignore both settings.

On the 40-core M5 Max, plain `metal` uses generated `broadcast_add` for flat FP32 addition at 1, 32 or 512 rows of 1536 and multiplication at 32 rows of 8960. With a broadcast right-hand row it adds at one row of 1536 and multiplies at 1 or 32 rows of 1536. The last dimension must be fixed. All leading dimensions count toward the row total. `TENSIL_M5_RESIDUAL_ADD=stock` disables only the flat 32-row add. `TENSIL_M5_POINTWISE=stock` disables the other six layouts. Other values fail preparation for matching layouts. If generation or installation fails, the plan keeps the hand-written kernel and records a `broadcast_add` fallback. Builds with `cubecl` ignore both settings.

On the 10-core base M2, plain `metal` uses a generated tile for joined one-row gate and up projections with 1536 FP32 inputs and 2 × 8960 outputs from BF16 weights. This also runs on the last row of the final layer during prefill. `TENSIL_M2_PREFILL=stock` or a failed tile installation keeps the hand-written tile, which gives the same bits.

On the same M2, plain `metal` selects these generated kernels independently:

| Kernel | When it runs | Keep the hand-written kernel |
| --- | --- | --- |
| `gate_up_direct` | Apply SiLU to the gate and multiply by the up projection after a joined one-row projection. This switch leaves the projection tile unchanged. | `TENSIL_M2_GATE_UP=stock` |
| `pointwise` | SiLU on 32 × 8960 elements, or `exp` or scaling by 1/√128 on 12 × 33 elements. At 12 rows of 33, it also handles a one-query causal mask and subtraction or division by one value per row. | `TENSIL_M2_GENERIC_POINT=stock` |
| `append_f32` | Append one row of 256 FP32 values after exactly 32 or 512 rows. | `TENSIL_M2_APPEND=stock` |

Other values fail preparation when the plan checks the setting on the 10-core M2. If generation or installation fails, Metal keeps the hand-written kernel and records the fallback. Builds with `cubecl` ignore these settings.

On the 10-core base M2, plain `metal` selects generated `copy_view` per run for these layouts of 4-byte elements (FP32 or `u32`). Offsets and strides count elements.

| Copy | Shape | Strides | Source offset |
| --- | --- | --- | --- |
| Query rotation | [1, 12, 2, 64, 1] | [1536, 128, 1, 2, 1] | 0 |
| Key rotation | [1, 2, 2, 64, 1] | [256, 128, 1, 2, 1] | 0 |
| Attention heads | [1, 2, 6, 128] | [128, 768, 128, 1] | 0 |
| Last row | [1, 1536] | [1536, 1] | 0, 31 × 1536 or 511 × 1536 |

Other layouts, the 8-core M2 and devices with an unknown core count keep the hand-written kernel. If generation or installation fails, Metal records a `copy_view` fallback in `implementation_fallbacks`. `TENSIL_M2_VIEW=rope` keeps only the two rotation layouts on the generated kernel. `TENSIL_M2_VIEW=stock` disables all four cases. Other values fail every Metal view preparation. Builds with `cubecl` ignore the setting.

On that same default route, plain `metal` fuses FP32 causal attention for one query at exactly 513 keys, with 12 query heads and two key/value heads of width 128. The generated kernel preserves the order of the dot products and softmax sum. Other key counts keep the unfused stages. If the kernel fails to build, Metal caches the failure, uses the unfused stages and counts each fallback under `decode_attention` in `implementation_fallbacks`.

On the 10-core base M2, plain `metal` also uses a generated tile for unjoined one-row projections with BF16 weights, 1536 inputs and 256, 1536 or 151936 outputs. This covers Q, K, V, the attention output and the language model head. Other row counts keep their existing routes. If the tile fails to build or install, the plan keeps the hand-written tile and counts a `project_tile` fallback in `implementation_fallbacks`. `TENSIL_M2_DECODE_TILE=stock` keeps the hand-written tile independently of `TENSIL_M2_PREFILL`. Any other value fails preparation on every Metal GPU for those input and output widths if the plan's row range includes one, regardless of weight format. Builds with `cubecl` ignore the setting.

On the 40-core M5 Max, plain `metal` uses the generated tile for 512-row projections with 1536 inputs and 1536 outputs that would run the hand-written `project_tile` variant 0x840, such as the attention output of Qwen2.5-1.5B, and it gives the same bits. Other shapes and row counts, the 32-core part and other GPUs keep the hand-written tile. If the tile fails to build or install, the plan keeps the hand-written tile and counts a `project_tile` fallback in `implementation_fallbacks`. `TENSIL_M5_TILE=stock` keeps the hand-written tile; any other value fails preparation of every Metal projection plan. Builds with `cubecl` ignore the setting.

On the same 40-core M5 Max, plain `metal` caches the generated `rms_single` pipeline for one-row, 1536-wide RMSNorm. Multi-row runs and staged decode keep their existing kernels. `TENSIL_M5_RMS_SINGLE=stock` keeps the hand-written kernel. Any other value fails preparation of an eligible plan. Builds with `cubecl` ignore this setting. If the pipeline fails to build or install, plain `metal` keeps the hand-written kernel and counts an `rms_single` fallback. A later plan retries a failed build.

Plain `cuda` can run with just the driver. Tensil checks the compiler once, when you call `tensil::cuda_compiler_status()` or first prepare a plan that selects a generated default. The query opens no CUDA device. `Ok(())` means the compiler qualifies, even if the device or plan selects no generated kernel. `Err(Error::Unsupported(reason))` keeps the whole process on hand-written kernels. Restart after changing libraries.

| Reason | What to check |
|---|---|
| `cannot load libnvrtc.so.12 or libnvrtc.so` | The dynamic loader must find NVRTC. |
| `missing NVRTC entry point NAME` | The named export must exist in the loaded library. |
| `expected NVRTC 12.9` | `nvrtcVersion` must return 12.9. |
| `nvrtcGetNumSupportedArchs failed` or `NVRTC does not support compute_61` | The compiler must report a supported architecture list that includes 61. |
| `cannot identify NVRTC and its sibling builtins` | Load one compiler and one `libnvrtc-builtins.so.12.9` from the same absolute directory. |
| `unqualified NVRTC or builtins build ID` | The NVRTC and builtins ELF build IDs must be `31f50d4d7c1c475a14b8167237b969ac50271fe5` and `489a74154cbb083c904277d0372bf2e0d64ea22e`, respectively. |

Once Tensil selects a generated default, preparation checks both the source and the PTX against the qualified pair before loading the module, even on a cache hit. A mismatch, compiler failure or driver error fails preparation. Explicit `cubecl` builds also fail preparation if a generated kernel needs a missing or incompatible compiler. NVRTC compile failures print the compiler log to stderr when it fits in 8 KiB.

With NVRTC 12.9 on Linux, Tensil saves PTX after the driver loads the module and finds the kernel. A later process can skip compilation if the source, entry name, options, compute capability and compiler and builtins build IDs match. Both libraries must load from the same directory with unambiguous identities. Other configurations still compile at preparation time. The NVIDIA driver manages its own JIT cache separately.

Tensil uses `$XDG_CACHE_HOME/tensil/nvrtc-v1`, or `$HOME/.cache/tensil/nvrtc-v1` if `XDG_CACHE_HOME` is empty or relative. Set `XDG_CACHE_HOME` to a fresh private directory to force a cold compile. Tensil skips the cache if neither root is absolute, the path crosses a symlink, permissions are unsafe or IO fails. It checks each entry for damage before use and recompiles damaged entries. The checksum cannot protect against someone who can write as your user. If the driver rejects an intact entry, preparation fails and stderr names the kernel and path. The cache has no automatic eviction. Remove the `nvrtc-v1` directory while idle to clear all entries and leftover temporary files.

CUDA keeps the packed codes and scales on the device and decodes weights during the dot product. For signed INT4 it loads each byte once, accumulating the low nibble before the high nibble and skipping the padding on odd-width rows. An NVFP4 plan also stores a 512-byte table of block scales multiplied by the tensor scale. Neither path expands the matrix into FP32 weights.

Do not reset the device’s primary context while Tensil blocks or buffers are alive. They share it with other CUDA code in the process. If a stream cannot be synchronized, Tensil aborts rather than release Rust borrows while the GPU may still use them. Context restoration and resource cleanup failures also abort. The backend does not recover from device loss.

Run `cargo test --release --features cuda --test prepared -- --ignored --skip expert_check::checkpoint` on a CUDA machine to check the dense and packed kernels without downloading a model. The separate `experiments/cuda-projection` crate compares transfer strategies on synthetic FP32 weights; run it with `cargo run --release --locked --offline --manifest-path experiments/cuda-projection/Cargo.toml`.

The 93 → 1,025 → 37 chain compares four ways to pass the intermediate. `bounce` copies it through both plans’ host buffers. `resident` passes its device address. `mirror` also downloads it once so a caller can inspect the intermediate immediately. All three wait after each projection. `pair` puts both kernels on one stream and waits only for the final output. Each timed path fills the host inputs and reads the final result. Byte counts cover explicit CUDA copies, not managed-memory migration.

## MXFP4 checkpoint probe

Run `sh experiments/residual-api/run.sh --expert` with stable Rust and Python 3. The script downloads the packed weights and scales for layer 0, expert 0, `mlp1_weight` from the [pinned gpt-oss-20b checkpoint](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee/original). It caches the 8,812,808-byte fixture under `target/` and checks its SHA-256 before computing reference values.

To check the same fixture on CUDA, set `TENSIL_EXPERT` and `TENSIL_ORACLE` to the paths of `target/residual-api/expert.bin` and `target/residual-api/oracle.bin`. Run `cargo test --release --features cuda --test prepared expert_check::checkpoint -- --ignored --exact`.

Scalar Rust, Metal and CUDA read one E2M1 nibble per weight and one UE8M0 scale per 32 weights. Activations stay FP32. Each GPU plan owns a packed copy; neither GPU backend expands the weight matrix. Both accept scale bytes 2 through 252 to keep decoded nonzero weights normal and finite. This expert uses 118 through 124. CUDA decodes in software on the GTX 1060; it does not need native FP4 instructions.

An independent Python decoder uses integer sums to check the 2,880 → 5,760 projection. The test compares every FP32 output bit for 7, 8, 7, 1 and 512 active rows. A fractional one-hot exposes activation narrowing. The test counts Rust allocations around each run, including the first.

## Full expert benchmark

`device.prepare_gpt_oss_expert(&up.forward(&x), &b1, &down, &b2)` returns a `Block` with one input. The up projection produces alternating gate and linear values. After adding `b1`, the block caps the gate at 7 and clamps the linear value to [−7, 7]. The down projection consumes `gate * sigmoid(1.702 * gate) * (linear + 1)` and adds `b2`. Both biases are FP32 slices, one value per output of the corresponding projection. The plan owns its biases and scratch and can outlive both layers.

The same expert is a composition of public `Tensor` operations. With `x` declared as `Input::new((rows, k))`, `up` producing `2 * h` interleaved values and `down` producing `width`:

```rust
let pairs = (&Tensor::input(&x).project(&up)? + &Tensor::constant([2 * h], &b1)?)?
    .reshape((rows, h, 2))?;
let [gate, linear] = pairs.split_axis(2)?;
let gate = gate.clamp(f32::NEG_INFINITY, 7.)?;
let linear = linear.clamp(-7., 7.)?;
let glu = (&gate * &(&gate * 1.702).sigmoid())?;
let hidden = (&glu * &(&linear + &Tensor::constant([], &[1.])?)?)?.reshape((rows, h))?;
let y = outputs.request(&(&hidden.project(&down)? + &Tensor::constant([width], &b2)?)?);
```

Prepare `outputs` and run it like any other graph. A NaN in either bias half reaches the output in both forms. On Metal, `prepare_gpt_oss_expert` runs the expert as one fused submission.

Scalar uses one row of scratch. Metal reserves `12 * max_rows * hidden_width` bytes for private FP32 intermediates. It submits the whole expert once and returns only after the command buffer completes successfully. The Metal result can differ from Scalar in the last bits because projection sums and `exp` round differently. CUDA returns `Error::Unsupported` for this operation; the two-projection caller still works there.

For serial reuse, `prepare_gpt_oss_expert_plan` returns a `ProjectionPlan` without a queue or scratch. Call `plan.reserve_workspace(&mut workspace)` at setup for the plans that will share it, then pass that workspace as the first argument to `plan.run_into`. Reservation grows capacity without shrinking it. Runs reuse that capacity without allocating scratch.

If both M5 expert projections have four-column vector and 32-column tile pipelines, they use the vector path through seven active rows and tile from eight. This cutoff does not apply to standalone projections. On a 2,880-wide expert at seven rows, the vector path reduced median GPU time by 24% and wall time by 15–16% across four M5 Max runs. At eight rows it missed the 10% wall-time threshold in three runs.

When the M5 down projection uses a 32-column MXFP4 tile at up to 64 active rows and its output width does not exceed the hidden width, it computes three partial sums per output. The first goes to the output. The other two reuse the up-projection buffer after SwiGLU has finished reading it. The bias kernel adds all three before adding bias. This changes FP32 rounding without reserving more storage or submitting more GPU workgroups for the bias step.

`experiments/expert-mlp` compares the prepared block with two ordinary projections of gpt-oss-20b layer 0, expert 0. The ordinary caller applies the biases and SwiGLU on the CPU. Both timers start with populated input rows and end with the final FP32 output in caller-owned host memory. They exclude preparation and validation. This measures one expert on deterministic activations, not routing or token throughput.

From `experiments/expert-mlp` in the source checkout, generate the fixture with `python3 expert.py target/fixture` (NumPy required). Run `cargo run --release --locked --offline -- scalar target/fixture forward`, then `python3 check_raw.py target/fixture` for the bitwise FP32 projection check. For Metal use `cargo run --release --locked --offline --features metal -- metal target/fixture forward`; for CUDA replace `metal` with `cuda` in both places. Use `reverse` to visit 64 rows before 1. `python3 mlx_expert.py target/fixture forward` runs the matched host-output comparison with MLX 0.32.4 on Metal. Python and the checkpoint are benchmark dependencies only.

Use `metal-expert` instead of `metal` to time the prepared block after a three-second warmup, with 101 observations per shape. On M5, set `MLX_ENABLE_TF32=0` for the FP32 reference comparison: the default MLX 0.32.4 path exceeded this fixture’s per-row tolerance at 64 rows.

## Routed expert timing

The routed caller measures layer 0 of gpt-oss-20b after the router has selected four experts per token. The fixture captures the post-attention inputs, expert IDs and gates for a 512-token prefill and the next token using the same attention cache. The 32-token case uses the first 32 prefill rows. Replay widens the captured BF16 inputs and gates to FP32 without changing their values. The expert weights stay in the checkpoint’s original MXFP4 format.

On an Apple Silicon Mac, start in `experiments/expert-mlp` with Python 3.12, NumPy, tokenizers, `mlx-lm==0.32.2` and `mlx==0.32.4`. The fetch reads about 1.64 GB from the pinned checkpoint and checks the byte ranges and digests. Keep the working files outside the source tree or under `target`:

```sh
bench=$PWD
mkdir -p target/routed && cd target/routed
export MLX_ENABLE_TF32=0
bash "$bench/fetch_routed.sh"
python3 "$bench/routed_capture.py" capture
python3 "$bench/routed_oracle.py" fixture
python3 "$bench/routed_capture.py" prefix32
cargo run --manifest-path "$bench/Cargo.toml" --release --locked --offline --features metal -- metal-routed fixture forward
python3 "$bench/routed_capture.py" time forward 1 32 512
```

Both timers end with the weighted sum in caller-owned FP32 host memory. Tensil counts assignments, gathers rows, runs each nonempty expert once and combines in the original top-four order. MLX uses mlx-lm’s `experts(x, indices)`, then weights and sums its outputs. Neither timer includes the router, model loading or reference checks. Both check each output row against an independently decoded FP64 reference. These are layer latencies on one routing distribution, not model tokens per second.

Use `reverse` for the opposite size order. The Tensil plans accept up to 512 rows each; `cap32` times the same 32 tokens with a smaller reservation. `check` skips the timing loop. `profile` measures the host phases separately from the designated comparison. `scalar-routed fixture check` runs the same caller without Metal.

For the untimed computed-router diagnostic, use the same `assets` and `fixture` after `prefix32`. The oracle reads layer 0’s BF16 router weights and bias, computes the top four of 32 and applies softmax to those four logits. It checks the selected set and gates by expert ID against the BF16 capture, but uses unrounded FP64 gates for the expert sum. The diagnostic checks the ordered IDs, each output row and Rust allocations at 1, 32 and 1 tokens. Its scratch limit is 10,326,016 bytes, 4,096 bytes above the fixed-route plan.

```sh
python3 "$bench/routed_oracle.py" fixture --computed assets
cargo run --manifest-path "$bench/Cargo.toml" --release --locked --offline -- scalar-routed fixture computed-check
```

Four workers beat MLX on the single decode token; MLX won at both prefill sizes. Each cell gives the pooled median / p90 in milliseconds on an M5 Max, with 512-row plans for Tensil and TF32 disabled for MLX. All four crossed blocks agreed on the direction for both metrics (101 samples per block and cell, after a three-second warmup).

| Tokens | Tensil, four workers | Tensil, serial | MLX |
| ---: | ---: | ---: | ---: |
| 1 | 0.210 / 0.253 | 0.574 / 0.614 | 0.247 / 0.270 |
| 32 | 2.486 / 2.610 | 6.275 / 6.434 | 2.232 / 2.310 |
| 512 | 11.317 / 11.589 | 19.752 / 19.985 | 10.357 / 10.442 |

Peak process footprint across all three sizes was 1.234 GB for the workers, 1.197 GB for serial and 1.276–1.298 GB for MLX. The four workers share one bank of weights; each has its own input and output buffers.

With the original four-row tile cutoff, the serial M5 Max baseline took 0.587, 7.299 and 19.772 ms at 1, 32 and 512 tokens; TF32-off MLX took 0.255, 2.225 and 10.383 ms. At 32 and 512, summed GPU spans alone were 3.665 and 12.661 ms. Eliminating host waits while keeping that GPU work serial would not close the prefill gap.

For a smaller memory footprint, set `EXPERT_CHUNK=128` on the serial caller. A 512-token input still runs: any expert assigned more than 128 rows takes multiple calls. In the four-row-cutoff baseline this reduced process footprint after prefill from 1.197 GB to 0.764 GB. The caller made 35 submissions instead of 32 and took 20.17 ms. At `EXPERT_CHUNK=64` it used 0.691 GB, made 49 submissions and took 21.81–21.84 ms. These limits belong to the caller, not the library.

Each reserved row costs 34,560 bytes of Metal scratch for one 2,880-wide expert. The serial 24-layer model requests one 4.42 MB scratch pair at cap 128, compared with 3.40 GB for 768 independently prepared blocks. These figures count buffer lengths, not resident memory. Changing the row count can change the selected kernel and the last FP32 bits.

`workers` and `workers-reverse` run four persistent workers sharing one bank of 32 experts; `workers-check` checks all four worker assignments per input size. The workers use 512-row plans regardless of `EXPERT_CHUNK`. Each owns its workspace and input and output buffers, and locks the expert it runs. The caller assigns each active expert to just one worker per call. The timer includes grouping, waking the workers, waiting for their results and combining in captured rank order.

## MXFP4 weight reuse on M1

Run `sh experiments/weight-reuse/run.sh > timings.log` on an Apple Silicon Mac with macOS 15 or later and the Xcode tools. `python3 experiments/weight-reuse/summarize.py < timings.log` reports first-call and warm median milliseconds per shape and path. Set `MLX_PYTHON` to a Python interpreter with MLX 0.32.4 and NumPy to include the optional dense FP32 reference.

The benchmark times the raw Metal projection from the checkpoint probe, a kernel that reuses each decoded weight across up to eight input rows, and expansion to INT8 followed by either one-row or eight-row FP32 multiplication. Both expansion paths unpack the whole expert on every call. They share one preallocated workspace: 16,588,800 coefficient bytes, 5,760 row exponents and a 64-byte test guard. One byte below that reservation, the benchmark selects packed reuse and requests no weight workspace. It also times a pre-expanded dense FP32 kernel; those 66,355,200 persistent weight bytes are outside the budget comparison. The limit is local to the benchmark, not a library API or a bound on driver memory.

The two sweeps visit the shapes in opposite orders and rotate kernel order between rounds. Each variant’s first call per shape is checked against the integer-derived oracle. The next two calls warm up the kernel; the median uses the following ten. Wall time includes encoding, expansion where used, commit and wait. GPU time spans the command buffer. The two measurements exclude output validation and preparation.

For the dense control, set `MLX_PYTHON` and run `sh experiments/weight-reuse/run.sh --blocked > dense.log`. Both the original `dense8` and blocked Metal kernels use the same pre-expanded weights. The blocked kernel computes a 32 × 64 output tile with four SIMD groups, loading 32 input features at a time into threadgroup memory. It uses FP32 matrix fragments for both inputs and accumulators. This probe supports the fixture’s aligned widths and whole eight-row fragments, not arbitrary tails. It checks all native output bits and inactive rows after calls 0 and 12, outside the timer. Call 12 contributes to the median. The MLX reference runs both shape orders on the same fixture. Compare warm wall medians at 64 and 512 routed rows; the 8-row case is diagnostic.

For the matched packed test, run the same command with `--matched`. At 64 and 65 routed rows, the dense, direct MXFP4, and timed INT8 expansion paths share the same FP32 tile multiply. The final partial fragment stages into threadgroup memory and writes only active rows. MLX runs dense `matmul` on expanded FP32 values and `quantized_matmul(mode='mxfp4')` on the original codes and scales. The INT8 expansion is benchmark-only; the library uses its own dense and packed tiles.

## Metal active rows

On an Apple Silicon Mac with stable Rust and the Xcode command-line tools, run:

```sh
cd experiments/metal-active-rows
sh run.sh
```

The script runs FP32 weights first, then packed INT4 weights with FP32 activations. Both compute a three-feature residual projection, `relu(x × wᵀ + r)`, and sum each output column. They compare Metal to scalar Rust at 7 → 8 → 7 active rows on the same 512-row shared buffers, then check the range boundaries, invalid shapes and two deliberately faulty dispatches. The probe counts Rust heap allocations and explicit Metal resource creations during each run, not allocations inside the driver.

The INT4 fixture stores signed two’s-complement weights in `[out, in]` order, low nibble first, with one FP32 scale per output row. Each three-weight row occupies two bytes; the unused high nibble is deliberately nonzero. Metal decodes the weights directly in the dot product. The Rust reference checks the packed bytes against nine known coefficients, and basis-vector inputs expose each coefficient without ReLU masking sign errors. This is a correctness fixture, not a checkpoint format or a performance benchmark.
