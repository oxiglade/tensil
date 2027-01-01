# Qwen4 CPU oracle

Export `QWEN4_MODEL` as the absolute path to your [local model.json](../README.md). For all 40 blocks, use both complete UD-IQ2_XS shards and `tokenizer.json` and `chat_template.jinja` from [Qwen's tokenizer-compat directory](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat). Export `QWEN4_FIRST` and `QWEN4_SECOND` as absolute shard paths and `QWEN4_TEXT` as the directory containing the two text files. From this directory:

```sh
bash reproduce.sh "$QWEN4_MODEL" "$QWEN4_FIRST" --full
cargo test --release --locked greedy_chat -- --ignored --nocapture
cargo run --release --locked -- "$QWEN4_FIRST" "$QWEN4_SECOND" "$QWEN4_TEXT" '2+2?' 8
```

The CLI streams one answer with thinking off. The last argument limits generated tokens. Append temperature, top-p and seed (for example `0.7 0.9 42`) to sample instead of decoding greedily. Client text containing control markers is encoded as literal text. Keep the shards immutable while the process runs because it maps weight rows directly.

The full capture uses the 27 prompt IDs in `reproduce.sh`. Each `logits-N.f32` holds 248,320 little-endian scores for the next token, starting at N=0. The test compares the greedy IDs and all scores with `.work/full` (FP32, absolute tolerance 0.002), checks the streamed answer `4.` and stop, then interleaves a second sequence and checks both against their isolated scores exactly. `.work/stock` is a separate comparison with native activation rounding.

## First four blocks

From this directory, run `bash reproduce.sh "$QWEN4_MODEL"`, then `cargo run --release --locked -- .work/model-*.gguf f32`. Tensil processes four prompt tokens together and one cached token, then compares every stream with the CPU reference. A missing row, nonfinite value or absolute error above 0.0001 fails the check. Stock llama.cpp uses different activation rounding and is a separate comparison.

For complete shards, pass the first path after the configuration to `reproduce.sh`. The script derives the second path from the `-00001-of-00002.gguf` suffix and verifies both hashes. Replace `.work/model-*.gguf` with both paths in order. The four-block reader checks header hashes and file lengths only. To check for nonfinite values in every tensor, including unselected experts, set `QWEN4_FIRST` and `QWEN4_SECOND` to the complete shard paths and run `cargo test --release --locked decode_all_weights -- --ignored`.

Use `f32/` for the scalar comparison. Files in this directory's root come from stock llama.cpp. Both runs feed IDs `[1, 42, 314, 2718]` at positions 0–3 in a single batch, then ID `17` at position 4 on the same sequence without resetting the cache. Neither run inserts a BOS.

`prefill-N.f32` and `cached-N.f32` hold `l_last-N` after the FFN residual combine for block N (0–3). Read them as headerless little-endian float32 in row-major order `[tokens, 4, 2048]`, with 4 tokens for prefill and 1 for cached decode. The middle axis contains the four hyperconnection streams, before any reduction.

Run on x86-64 Linux with AVX2, Git, curl, Python 3.11+, CMake, Ninja and GCC (captured with 13.3). The script builds pinned llama.cpp, runs both captures and checks `SHA256SUMS`. Different toolchains can change float rounding.

For sparse downloads, add three arrays to `source`, each in shard order: `files` (paths relative to the Hugging Face repository), `lengths` (bytes) and `ranges` (one list of `[start, end)` byte pairs per file). `fetch.py` checks the returned ranges and lengths, not whole-file hashes. Include the original headers, all weights for blocks 0–3, token rows through 2718 and 80 PLE rows for this sequence. The harness disables eager mmap population and checks that every PLE lookup hits a populated row. Later blocks run on sparse holes. Their outputs and logits are invalid and cannot feed back into the first four blocks, which have their own cache state.

Both runs use one CPU thread, no weight repacking and no flash attention. Stock uses F16 KV. `f32.patch` bypasses tiled and llamafile matmuls, expands Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL and BF16 weights one row at a time with ggml's own converters, and accumulates their dot products with F32 activations. The patched run also uses F32 KV. The rest of the model graph and native F32 operations remain upstream's.
