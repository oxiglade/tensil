#!/bin/bash
set -euo pipefail

mkdir deps
git -C ../source archive HEAD | tar xf - -C deps
cp pt2.Cargo.lock deps/experiments/qwen25-dense/Cargo.lock
cargo fetch --locked --manifest-path deps/experiments/qwen25-dense/Cargo.toml
export CARGO_NET_OFFLINE=true
mkdir work
bash landed.sh ../source work
for arm in K twin-D twin-K; do
    cp "work/$arm.bin" ../result/bins/
    cp "work/$arm.log" ../result/proof/
    cmp pt2.Cargo.lock "work/$arm/experiments/qwen25-dense/Cargo.lock"
    compile=$(grep 'Running .*--crate-name tensil .*src/lib.rs' "work/$arm.log")
    test "$(echo "$compile" | wc -l)" -eq 1
    expected='--cfg tensil_metal'
    if [[ $arm != twin-D ]]; then expected=$'--cfg tensil_cubecl\n--cfg tensil_metal'; fi
    test "$(echo "$compile" | grep -Eo -- '--cfg tensil_[a-z_]+' | sort -u)" = "$expected"
done
