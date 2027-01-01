#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 3 )) || [[ ${2:-} == --full || ( $# == 3 && $3 != --full ) ]]; then
    echo 'usage: reproduce.sh MODEL_JSON [FIRST_SHARD [--full]]' >&2
    exit 1
fi
if (( $# == 1 )); then
    python3 fetch.py "$1"
    model=$PWD/.work/model-00001-of-00002.gguf
else
    model=$(realpath -- "$2")
    python3 fetch.py "$1" "$model"
fi
full=${3:-}
pin=6ea86e84164929ef675bc0dbbfaef131f9117427
src=.work/llama
if [[ ! -d $src/.git ]]; then
    git init -q "$src"
    git -C "$src" fetch --depth 1 https://github.com/ggml-org/llama.cpp "$pin"
    git -C "$src" checkout --detach FETCH_HEAD
fi
test "$(git -C "$src" rev-parse HEAD)" = "$pin"
git -C "$src" diff --exit-code HEAD
cmake -S "$src" -B .work/build -G Ninja -DLLAMA_BUILD_COMMON=OFF \
    -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DCMAKE_BUILD_TYPE=Release

run() {
    local dir=$1
    shift
    cmake --build .work/build -j4 --target llama
    c++ -std=c++17 "$@" -I"$src/include" -I"$src/ggml/include" capture.cpp \
        -L.work/build/bin -Wl,-rpath,"$PWD/.work/build/bin" -lllama -lggml-base -o .work/capture
    local exe=$PWD/.work/capture
    mkdir -p "$dir"
    (cd "$dir" && "$exe" "$model")
    if [[ $full == --full ]]; then
        local out=.work/stock
        if [[ $dir == f32 ]]; then out=.work/full; fi
        mkdir -p "$out"
        # Qwen tokenizer-compat, single user message "2+2?", thinking off.
        (cd "$out" && "$exe" "$model" 248045 8678 198 24342 286 4879 369 716 310 974 13 248046 198 \
            248045 846 198 17 10 17 30 248046 198 248045 74455 198 248068 248069)
    fi
}

run .
git -C "$src" apply "$PWD/f32.patch"
trap 'git -C "$src" apply -R "$PWD/f32.patch"' EXIT
run f32 -DF32_ORACLE
sha256sum -c SHA256SUMS
