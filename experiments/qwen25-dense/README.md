# Qwen2.5 dense decoder benchmark

Build this standalone experiment with `cargo build --release --locked` from this directory. Add `--features metal` for the macOS backend. On the hub, run builds and each benchmark arm through the shared `turn.py` and `guarded.py`.

```text
target/release/qwen25-dense scalar|metal CHECKPOINT REQUEST.json ROW_CAP [LOGITS.jsonl|forward|reverse]
```

`CHECKPOINT` is an existing snapshot with `config.json` and either one `model.safetensors` or a `model.safetensors.index.json` naming its shards. The caller checks dtype, shape, byte extents and shard assignments before reading each tensor from the native files. Use a verified snapshot; the caller does not check the revision or hash the shards. Dense BF16 matrices remain BF16 in storage and use FP32 activations and accumulators. Norm and bias vectors are FP32.

The request is a JSON object such as `{"prompt":[2,11,5,2,8],"decode_steps":3,"continuation":[12,4,1]}` or an array of those objects with a cache reset between requests. Omit `continuation` for greedy decoding. Step zero processes the prompt, then each decode step appends one token and emits logits for its successor. The row cap sets the maximum prefill chunk; the cache is sized for the longest request. Stdout is JSON Lines with load time, storage counts, and one record for each step, including top-1 and elapsed seconds. On macOS, capture mode also reports `[current, cumulative peak]` physical footprint in bytes before and after load and after each step. Capture writes logits outside the timer; omit it for timed arms.

## Storage and terminal row

The loader concatenates Q/K/V weights by row into a single BF16 `Linear` per layer. The caller splits the projected rows while adding bias and applies RoPE to Q and K at the cache position. `CausalAttention` appends K and V to the layer's cache and writes the attended rows into the input of the output projection. The residual additions use host tensor views.

On both Scalar and Metal the caller prepares one MLP expression per layer. It RMS-normalizes each active hidden row over its features, multiplies by that layer's `[hidden]` scale, and projects the result with separate gate and up weights. Down projects `silu(gate) * up` back to the hidden width. Only down has a bound output; the caller does not read the two branches or their product.

The MLPs, Q/K/V projections, attention output projections and head share one `Workspace`. Input and output `IoBuffer`s are allocated at load time and reused for each chunk, including one-row decode. Each MLP plan owns its affine scale as a constant; only the active hidden rows need an input binding. Prefill and decode use the same layer loop.

The embedding gather and head use one `Linear`. Scalar retains one backing allocation. Metal copies the weights into the prepared projection's `MTLBuffer` and retains the CPU copy for row gather. The pinned BF16 1.5B snapshot's tied matrix is 466,747,392 bytes, all of which is duplicated on Metal.

The head has a one-row plan. Final RMSNorm reads the last active hidden row and writes directly into the head input. There is no separate hidden-row copy or all-token logits buffer. Timing includes one copy of the completed FP32 logits into a preallocated host row (607,744 bytes for the pinned model), but excludes top-1 and capture.

The pinned index reports 3,087,428,608 bytes of tensor payload before the Metal tied duplicate. FP32 K/V storage adds 57,344 bytes per context token across the 28 layers, before activation scratch, pipeline allocations and allocator overhead. These are payload sizes, not process-footprint measurements. This caller supports Scalar and Metal only.

At context 513, cap 32 processes a 512-token prompt in 16 chunks. Cap 512 processes it in one chunk, so the two caps are not interchangeable for timing.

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
