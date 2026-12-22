#!/bin/bash
set -euo pipefail

git -C ../source -c tar.umask=0002 archive --format=tar --mtime=2026-12-21T00:00:00Z HEAD^{tree} >base.tar
export GIT_INDEX_FILE="$PWD/parity.index"
git -C ../source read-tree HEAD
git -C ../source apply --cached --whitespace=error "$PWD/parity.patch"
tree=$(git -C ../source write-tree)
unset GIT_INDEX_FILE
test "$tree" = 35c180458abb1fa262096c69d018325631216883
git -C ../source -c tar.umask=0002 archive --format=tar --mtime=2026-12-21T00:00:00Z "$tree" >src.tar
shasum -a 256 -c trees.sha256
mkdir src
tar xf src.tar -C src
echo '7c262dbb72be3b4d8fb85ba3ee0e7bd177f4434cf6208d0b4bbc20a4b5e98c84  src/Cargo.lock' | shasum -a 256 -c -
cargo fetch --locked --manifest-path src/Cargo.toml
export CARGO_TARGET_DIR="$PWD/src/target"
(cd src; cargo test --frozen --lib --release --no-run --features metal,cubecl --message-format=json) >../result/proof/src.json
bin=$(jq -ers '[.[] | select(.executable and (.fresh == false)) | .executable] | if length == 1 then .[0] else error("expected one test binary") end' ../result/proof/src.json)
cp "$bin" ../result/bins/src
codesign -s - -f ../result/bins/src
cp trees.sha256 ../result/proof/
