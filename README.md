# Tensil

Tensil is a Rust tensor library in development. The hardware probes run without third-party dependencies; there is no public tensor API yet.

## Metal active rows

On an Apple Silicon Mac with stable Rust and the Xcode command-line tools, run:

```sh
cd experiments/metal-active-rows
sh run.sh
```

The script runs FP32 weights first, then packed INT4 weights with FP32 activations. Both compute a three-feature residual projection, `relu(x × wᵀ + r)`, and sum each output column. They compare Metal to scalar Rust at 7 → 8 → 7 active rows on the same 512-row shared buffers, then check the range boundaries, invalid shapes and two deliberately faulty dispatches. The probe counts Rust heap allocations and explicit Metal resource creations during each run, not allocations inside the driver.

The INT4 fixture stores signed two’s-complement weights in `[out, in]` order, low nibble first, with one FP32 scale per output row. Each three-weight row occupies two bytes; the unused high nibble is deliberately nonzero. Metal decodes the weights directly in the dot product. The Rust reference checks the packed bytes against nine known coefficients, and basis-vector inputs expose each coefficient without ReLU masking sign errors. This is a correctness fixture, not a checkpoint format or a performance benchmark.
