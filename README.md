# Tensil

Tensil is a Rust tensor library in development. The hardware probes run without third-party dependencies; there is no public tensor API yet.

## Metal active rows

On an Apple Silicon Mac with stable Rust and the Xcode command-line tools, run:

```sh
cd experiments/metal-active-rows
sh run.sh
```

The probe computes a three-feature residual projection, `relu(x × wᵀ + r)`, and sums each output column. It compares Metal to scalar Rust at 7 → 8 → 7 active rows on the same 512-row shared buffers, then checks the range boundaries, invalid bindings and two deliberately faulty dispatches. It counts Rust heap allocations and explicit Metal resource creations during each run, not allocations inside the driver.
