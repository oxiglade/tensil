# Qwen2.5 dense decoder benchmark

Build this standalone experiment with `cargo build --release --locked` from this directory. Add `--features metal` for the macOS backend. On the hub, run builds and each benchmark arm through the shared `turn.py` and `guarded.py`.

```text
target/release/qwen25-dense [--working-precision fp32|bf16-inputs] scalar|metal|cuda CHECKPOINT REQUEST.json ROW_CAP [LOGITS.jsonl|forward|reverse|--token-only]
```

`fp32` is the default. `bf16-inputs`, on Metal only, is outside the FP32 correctness gate below (0.002 max-abs logit error); observed max-abs error against the FP32 reference is 0.045 to 0.106. It rounds the inputs of every projection with at least 32 rows to BF16 and accumulates in FP32; the gate and up projections then run as one kernel that also applies SwiGLU. Prefill attention with at least 32 query rows runs as one causal flash-attention kernel per layer that rounds Q, K and V to BF16 and keeps scores, softmax and output in FP32. Calls with fewer than 32 rows, including decode, round nothing, so the same plan has FP32 inputs at 31 rows and BF16-rounded inputs at 32. At any row count, each RMSNorm and its gain run as one FP32 kernel, and the Q, K and V biases, RoPE and cache appends run in one FP32 kernel per projection, so results are not bit-identical to `fp32`. Stored activations and the K/V cache stay FP32. Apple7 to Apple9 GPUs run a `simdgroup_matrix` tile. Other GPUs use Metal Performance Primitives `matmul2d` when it compiles and passes a self-check at load, and otherwise the same tile. Set `TENSIL_BF16_GEMM` to `mpp` or `simdgroup` to choose. If the kernels fail to build or fail their load checks, or `TENSIL_BF16_GEMM` names another path, loading fails instead of falling back to FP32. Each stdout record includes `working_precision`, and on Metal `bf16_route`, which covers that step, or that timing case's warm-up and samples. It names the device, the GPU families and Metal4 flag that Metal reports, the GEMM path, the load-time self-check results, and each BF16 GEMM shape (`k` inputs, `n` outputs) that ran, with whether it used split-K. It also counts flash-attention, fused RMSNorm and fused bias/RoPE/append dispatches, along with prefill attention calls that flash attention declined.

`CHECKPOINT` is an existing snapshot with `config.json` and either one `model.safetensors` or a `model.safetensors.index.json` naming its shards. The caller checks dtype, shape, byte extents and shard assignments before reading each tensor from the native files. Use a verified snapshot; the caller does not check the revision or hash the shards. Dense BF16 matrices remain BF16 in storage and use FP32 activations and accumulators. Norm and bias vectors are FP32.

The request is a JSON object such as `{"prompt":[2,11,5,2,8],"decode_steps":3,"continuation":[12,4,1]}` or an array of those objects with a cache reset between requests. Omit `continuation` for greedy decoding. Step zero processes the prompt, then each decode step appends one token and emits logits for its successor. The row cap sets the maximum prefill chunk; the cache is sized for the longest request. Stdout is JSON Lines with load time, storage counts, and one record for each step, including top-1 and elapsed seconds. On macOS, capture mode also reports `[current, cumulative peak]` physical footprint in bytes before and after load and after each step. Capture writes logits outside the timer; omit it for timed arms.

## Storage and terminal row

Each layer runs one prepared expression per chunk. It applies RMSNorm, projects Q, K and V with separate weights and biases, and applies half-split RoPE to Q and K. The layer appends rotated K and projected V directly to the sequence's two token-major cache buffers. Both appends and attention run before the layer returns. The 28-layer model completes 28 layer runs per chunk and one head run per call. If a layer or the head fails, earlier layers may already have appended. The caller refuses further tokens on that sequence until reset; replay the prefix from the start.

Attention computes Q × Kᵀ, scales the dots, replaces future scores with −∞, normalizes over keys and multiplies by V. Consecutive query heads share a KV head. Two matrix multiplies read the updated prefixes through permutations without transposing or repeating them. Earlier layers compute the output projection, residuals and MLP for every row. The final layer computes those operations only for the last row of the chunk; its attention and K/V appends still cover every row.

The plans share one `Workspace`. Input and output `IoBuffer`s are allocated at load time and reused for each chunk, including one-row decode. Norm scales and biases are fixed tensor constants; the caller binds the rotation for the active positions. Prefill and decode use the same layer loop.

The first layer binds token IDs and looks up their embedding rows before RMSNorm. Its residual uses those same rows. Lookup and the logits head share the tied `Linear`: the Scalar plans retain the CPU weights, and the Metal and CUDA plans retain the same encoded device weights. The model does not keep a second table for host lookup. The pinned BF16 1.5B snapshot’s tied matrix contains 466,747,392 bytes.

After the last chunk, the head applies final RMSNorm to the single hidden row on device and projects it through the tied weights. Timing includes the copy of the completed FP32 logits into a preallocated host row (607,744 bytes for the pinned model), but excludes top-1 and capture. `last_row_copy_bytes` counts host copies; the head still materializes one row in its workspace.

With `--token-only`, the process prepares a different head on the same tied weights. It reads one `u32` from `logits.argmax(1)?` and one `f32` from `logits.max(1)?`. Generation rejects NaNs and accepts infinities, just as it does with host top-1. The reported seconds include the reductions and both scalar reads; do not compare them as full-logit benchmark samples.

In token-only mode, a request can set `"allowed_tokens":[3,8]` to restrict each prediction to those vocabulary IDs. If any request supplies a list, the head uses `logits.argmax_where(1, &allowed)?` with a byte mask bound per request. Omitting the list allows every token; an empty list has no winner. The caller still rejects a NaN anywhere in the logits.

The pinned index reports 3,087,428,608 bytes of tensor payload. FP32 K/V storage adds 57,344 bytes per context token across the 28 layers, before activation scratch, pipeline allocations and allocator overhead. These are payload sizes, not process-footprint measurements.

Attention needs three score-sized scratch buffers at peak. Each takes `4 × query_heads × row_cap × context` bytes: at 12 heads, cap 512 and context 513, that is 12.6 MB each, or 37.8 MB shared across layers. This excludes scratch for the other layer operations. The effective row cap cannot exceed the longest prompt; the context includes decode steps. Lower the cap to reduce prefill scratch. At context 513, cap 32 processes a 512-token prompt in 16 chunks; cap 512 processes it in one.

## Tiny fixture

Run `python3 -I fixture.py target/release/qwen25-dense scalar` under the hub guards. The fixture writes its own temporary two-shard checkpoint, computes independent full-prefix logits in Python, and compares them with cached prefill and decode at row caps 5, 3 and 1. It also checks that malformed extents, transposed embeddings and packed weights are rejected. Pass `metal` as the second argument to check the Metal path with the same data.

## Bounded full-model correctness

From this directory, set `SNAPSHOT` to the verified native snapshot, `FIXTURE` to the stock capture directory, `OUT` to an existing scratch directory and `MLX_PYTHON` to the stock MLX venv's Python. `TURN` and `GUARD` are the shared hub scripts. Use one turn per model process.

```sh
python3 -I check_full.py requests "$FIXTURE" > "$OUT/request.json"
GUARD_TASK_BYTES=6500000000 python3 -I "$TURN" python3 -I "$GUARD" \
  /usr/bin/time -l target/release/qwen25-dense metal "$SNAPSHOT" \
  "$OUT/request.json" 512 "$OUT/tensil.jsonl" > "$OUT/tensil.log" 2>&1
GUARD_TASK_BYTES=6500000000 python3 -I "$TURN" python3 -I "$GUARD" \
  /usr/bin/time -l env MLX_ENABLE_TF32=0 "$MLX_PYTHON" -I check_full.py reference \
  "$SNAPSHOT" "$OUT/request.json" "$OUT/fp32.npy" > "$OUT/fp32.log" 2>&1
"$MLX_PYTHON" -I check_full.py compare "$FIXTURE" "$OUT/tensil.jsonl" "$OUT/fp32.npy"
```

This is a correctness check, not a timing arm. The FP32 reference recomputes each full causal prefix with the same BF16 weights and does not use Tensil or the stock KV cache. It widens matrices temporarily for each layer or the final head. The comparison reports max absolute and RMS error, both top-1 IDs, and logits and NLL at a common token. Prefill uses the stock forced continuation; decode has no supplied target, so its diagnostic token is the stock decode top-1.

## Timing

After the intended cap passes correctness, run each cap and order in a fresh process. Set `QUIET` to the shared `m5-transformer/guard.sh` and export it alongside `TURN` and `GUARD`.

```sh
bash time_metal.sh "$SNAPSHOT" "$OUT/request.json" 512 forward "$OUT/cap512-forward-1.log"
```

Run the same command with `reverse`, then repeat for cap 32 as a separate comparison. Keep each attempted log; only use a clean watchdog exit and `exit=0 overlap=0`. The wrapper extends the quiet guard's process timeout to 120 seconds without relaxing its overlap checks or the 6.5 GB footprint cap.

For each prompt length the runner makes one first pair, warms for at least three seconds with whole pairs, then measures 21 pairs. Each pair resets the existing KV storage outside the timer, processes the prompt, then decodes the fixed teacher token against that cache. Both calls include synchronization and the caller-owned FP32 logits copy, and exclude argmax, logging and writes. Each record includes the first call, raw samples, p50/p90, chunk count, cache position and case-end footprint.
