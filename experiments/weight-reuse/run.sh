#!/bin/sh
set -eu
cd "$(dirname "$0")"
build=../../target/weight-reuse
fixture=../../target/residual-api
case "${1-}" in
    --blocked) export BLOCKED_FP32=1; : "${MLX_PYTHON:?set MLX_PYTHON to an interpreter with MLX 0.32.4 and NumPy}" ;;
    --matched) export MATCHED_PACKED=1; : "${MLX_PYTHON:?set MLX_PYTHON to an interpreter with MLX 0.32.4 and NumPy}" ;;
    '') ;;
    *) echo 'usage: sh run.sh [--blocked|--matched]' >&2; exit 2 ;;
esac
mkdir -p "$build" "$fixture"
if [ ! -f "$fixture/expert.bin" ]; then python3 ../residual-api/fetch_expert.py "$fixture/expert.bin"; fi
python3 ../residual-api/oracle.py "$fixture/expert.bin" "$fixture/oracle.bin"
xcrun clang++ -std=c++17 -fobjc-arc -O2 -ffp-contract=off -DTENSIL_METAL_BENCH bench.mm ../../src/metal/backend.mm -framework Foundation -framework CoreFoundation -framework IOKit -framework Metal -o "$build/bench"
"$build/bench" "$fixture/expert.bin" "$fixture/oracle.bin" reuse.metal
if [ -n "${1-}" ]; then
    "$MLX_PYTHON" mlx_dense.py "$fixture/expert.bin" "$fixture/oracle.bin"
    REVERSE_SWEEP=1 "$MLX_PYTHON" mlx_dense.py "$fixture/expert.bin" "$fixture/oracle.bin"
fi
REVERSE_SWEEP=1 "$build/bench" "$fixture/expert.bin" "$fixture/oracle.bin" reuse.metal
if [ -z "${1-}" ] && [ -n "${MLX_PYTHON:-}" ]; then "$MLX_PYTHON" mlx_dense.py "$fixture/expert.bin" "$fixture/oracle.bin"; fi
