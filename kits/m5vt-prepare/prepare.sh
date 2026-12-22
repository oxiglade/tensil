#!/bin/bash
set -euo pipefail

export GIT_INDEX_FILE="$PWD/index"
git -C ../source read-tree HEAD
git -C ../source apply --cached "$PWD/port-off.patch" "$PWD/prepare.patch"
for arm in S G; do
    case $arm in
        S) tree=a31f09ed54692e0ef7972bdb4c68700673106afe ;;
        G) git -C ../source apply --cached "$PWD/enable.patch"
           tree=8caca76942f78bd078a091fa70ed5e8d227b18ca ;;
    esac
    test "$(git -C ../source write-tree)" = "$tree"
    echo "$arm $tree"
    git -C ../source archive "$tree" >"$arm.tar"
    mkdir src
    tar xf "$arm.tar" -C src
    (
        unset GIT_INDEX_FILE
        cd src/experiments/qwen25-dense
        echo 'e253e74912980458fdb56db1cec8326865e87fc019153d98ba76e61ad52d850b  Cargo.lock' | shasum -a 256 -c -
        cargo fetch --locked
        cargo build --frozen --release --features metal -vv
    )
    cp src/experiments/qwen25-dense/target/release/qwen25-dense "../result/bins/$arm"
    codesign -s - -f "../result/bins/$arm"
    mv src "src-$arm"
done
