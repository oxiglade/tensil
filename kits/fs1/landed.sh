#!/bin/bash
# Usage: bash build/landed.sh REPO EMPTY_OUTPUT
set -eu
src=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$1" && pwd -P)
out=$(cd "$2" && pwd -P)
dev=7cb94f988e5237332e9bea7907438d4c14f87020
test "$(git -C "$repo" rev-parse "$dev^{tree}")" = d5ed03aeca0653c96415d236bbcd1c26fa00f46c
export DEVELOPER_DIR=/Applications/Xcode_27.3.app/Contents/Developer
export MACOSX_DEPLOYMENT_TARGET=26.0
SDKROOT=$(xcrun --show-sdk-path); export SDKROOT
rustc -V | grep '^rustc 1\.100\.1 '
xcodebuild -version | grep 'Build version 27C47'
test "$(shasum -a 256 "$src/pt2.Cargo.lock" | cut -d' ' -f1)" = d1f560e34e63399411425299f984012efee5b70b06c798287b587fc4c80489a3
git clone --quiet --no-checkout "$repo" "$out/source"
cd "$out/source"
for arm in K twin-D twin-K; do
    git read-tree "$dev"
    features=metal
    if [ "$arm" != twin-D ]; then
        git apply --cached "$src/v1.patch"
        features=metal,tensil/cubecl
    fi
    if [ "$arm" != K ]; then git apply --cached "$src/dump.patch"; fi
    case $arm in
        K) tree=6b7951391e81e5c8a279a645d35b966cf6a5a446 ;;
        twin-D) tree=00c8d2340324a7297649d2a57469a75c20204c87 ;;
        twin-K) tree=fb7ddcc46870596821baab278d620703216b7627 ;;
    esac
    test "$(git write-tree)" = "$tree"
    echo "$arm $tree"
    mkdir "$out/$arm"
    git archive "$tree" -o "$out/$arm.tar"
    tar xf "$out/$arm.tar" -C "$out/$arm"
    (
        cd "$out/$arm/experiments/qwen25-dense"
        cp "$src/pt2.Cargo.lock" Cargo.lock
        cargo build --locked --release --features "$features" -v >"$out/$arm.log" 2>&1
        cp target/release/qwen25-dense "$out/$arm.bin"
        codesign --verify "$out/$arm.bin"
        shasum -a 256 "$out/$arm.bin"
    )
done
