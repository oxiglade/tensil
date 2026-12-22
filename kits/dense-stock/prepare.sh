#!/bin/bash
set -euo pipefail

git -C ../source -c tar.umask=0002 archive --format=tar --mtime=2026-12-21T00:00:00Z HEAD^{tree} >src.tar
shasum -a 256 -c trees.sha256
mkdir src
tar xf src.tar -C src
echo '2c93e6bfaa4bde85f85a13b273439eb6f0f971e87579e7953530bcc98e815882  src/Cargo.lock' | shasum -a 256 -c -
cargo fetch --locked --manifest-path src/Cargo.toml
export CARGO_TARGET_DIR="$PWD/src/target"
(cd src; cargo test --frozen --lib --release --no-run --features metal --message-format=json) >../result/proof/src.json
bin=$(jq -ers '[.[] | select(.executable and (.fresh == false)) | .executable] | if length == 1 then .[0] else error("expected one test binary") end' ../result/proof/src.json)
cp "$bin" ../result/bins/src
codesign -s - -f ../result/bins/src
cp trees.sha256 ../result/proof/
