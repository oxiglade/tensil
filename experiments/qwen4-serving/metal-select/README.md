# Qwen4 sparse row selection

`cargo run --locked -q -- index_scores` emits the scorer. With no argument it emits `sparse_rows`. Compile them separately with fast math off. Dispatch 256 threads per group on a SIMD32 device. Grid Z indexes 1–16 consecutive queries in one sequence.

For `index_scores`, bind FP32 queries `[B,heads,128]`, FP32 pooled keys `[groups,128]`, the dimensions below and FP32 scores `[B,stride]`. Set `groups` to the final valid length divided by four, rounded down, and `stride` to at least `groups`. Dispatch `(ceil(groups / 256),1,B)` groups, skipping the scorer if no group is complete. Query `b` reads only the first `(first_valid_len + b) / 4` pooled keys.

Dispatch `sparse_rows` with `(1,1,B)` groups and these buffers:

| Slot | Type | Contents |
| --- | --- | --- |
| 0 | `float[B,stride]` | Scores, with `-∞` for masked groups |
| 1 | `uint[3]` | First valid length including the current token, head count, score stride |
| 2 | `uint[B,2051]` | Output token row IDs, valid up to each returned count |
| 3 | `uint[B,2]` | Count and zero-based current position per query |

Use lengths through 262,147 tokens. Attention can consume slots 2 and 3 directly after the dispatch. Reject a `UINT32_MAX` count (visible NaN) before indexing. A zero count means no visible rows.

Above 512 complete groups, one threadgroup scans the scores 32 times to find the cutoff by bits. Two more passes count and gather winners, taking earlier groups first at the cutoff. A bitonic network orders only the 512 winner slots. Each winner emits four consecutive IDs, followed by any unfinished group outside the budget. The repeated reads and single threadgroup may limit throughput on long rows.

`cargo test --locked` needs a C++20 compiler with barriers and threads. It executes the emitted kernel body with host substitutes for Metal storage and SIMD operations and compares it with `../src/sparse.rs`. It does not check Apple compilation, device behavior or speed.
