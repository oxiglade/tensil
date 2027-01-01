# Qwen4 serving experiment

Run Qwen4-35B-A3B UD-IQ2_XS locally with Qwen’s public chat template. Supply both complete GGUF shards and the [pinned tokenizer files](oracle/README.md). Keep them immutable. The server checks all four hashes before binding its loopback port and logs the SHA-256 of the configuration it read.

Build with `cargo build --release --locked` here. Write a local `model.json` with absolute paths. Replace the placeholders with the repository, full 40-digit Git revision and both 64-digit SHA-256 hashes from a trusted source, in shard order. Keep the configuration private.

```json
{
  "source": {
    "repository": "owner/repository",
    "revision": "<commit>",
    "sha256": ["<first digest>", "<second digest>"]
  },
  "shards": ["/models/first.gguf", "/models/second.gguf"],
  "tokenizer": "/models/tokenizer.json",
  "template": "/models/chat_template.jinja",
  "context": 4096,
  "slots": 1,
  "thinking": false,
  "int8_kv": true,
  "metal": false
}
```

Set `int8_kv` explicitly. `false` keeps past keys and values in FP32. `true` stores them in signed 8-bit blocks with a scale per 64 values, reducing storage across ten layers from 40,960 to 10,880 bytes per token before the pooled index. Rounding can change the next token, as it did for the raw prompt `2+2`. The current row stays in FP32. This example does not select a production cache format.

Set `KEY_FILE` to the path of a file containing your bearer token. Pass the configuration, local port, key file and model name in order:

```sh
target/release/qwen4-serving --serve model.json 8080 "$KEY_FILE" qwen4
```

`GET /health` checks readiness. `POST /v1/chat/completions` requires the bearer token and matching model name. It accepts text messages, streaming, usage, temperature, top-p, seed, stops, `reasoning_effort` (`off`, `none` or `high`) and automatic function calls. A full slot pool returns 429. Each slot holds one conversation and one prompt checkpoint. The context limit includes the requested completion. Reusing an edited answer replays the last prompt token to recover the scores.

`metal: true` requires macOS. The server submits all 40 layers in one command per prompt batch (up to 16 tokens) or generated token. Slots share GPU scratch and take turns submitting batches. Packed projections occupy about 11.33 GiB before cache, scratch and other weights. The n-gram table stays on disk. Each Metal slot allocates its configured KV capacity as the sparse layers initialize. The 262,144-token implementation limit does not establish that a given configuration fits.

`cargo test --workspace --locked` runs the offline checks, including C++ replays of generated kernels. These do not compile Apple shaders. For commands other than `--serve`, export `QWEN4_MODEL` as the absolute path to `model.json`. For one token, run `qwen4-serving MODE SHARD1 SHARD2 OUTPUT` with verified files and a new output path. Choose `--check-cpu` for the CPU reference, `--check-metal` for the hybrid control or `--check-graph` for the server’s Metal path. Each writes 248,320 little-endian FP32 scores after token ID 1 at position zero, without BOS. For cached decode, the ignored `metal_chat` test uses the same files and llama.cpp scores as `greedy_chat`.
