#!/bin/bash
set -euo pipefail

lock=2c93e6bfaa4bde85f85a13b273439eb6f0f971e87579e7953530bcc98e815882
for arm in src m2; do
    checkout=../source
    if [[ $arm = m2 ]]; then checkout=../candidate; fi
    git -C "$checkout" show -s --format="$arm %H tree %T" HEAD
    echo "$lock  $checkout/Cargo.lock" | shasum -a 256 -c -
    git -C "$checkout" -c tar.umask=0002 archive --format=tar --mtime=2026-12-21T00:00:00Z HEAD^{tree} >"$arm.tar"
done
shasum -a 256 -c trees.sha256
for arm in src m2; do
    mkdir "$arm"
    tar xf "$arm.tar" -C "$arm"
    echo "$lock  $arm/Cargo.lock" | shasum -a 256 -c -
    cargo fetch --locked --manifest-path "$arm/Cargo.toml"
done
bash build.sh
cp bins/src bins/m2 ../result/bins/
cp proof/rustc proof/src.json proof/m2.json trees.sha256 ../result/proof/
for arm in src m2; do
    jq -r 'select(.reason == "compiler-message" and .message.level == "warning") | .message.message' \
        "proof/$arm.json" | sort >"../result/proof/$arm.warnings"
done
diff -u ../result/proof/{src,m2}.warnings
