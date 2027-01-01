#!/bin/bash
set -euo pipefail
root=$PWD
proof=$root/../result/proof
bin=$root/../result/bins/qwen4-serving
export GIT_INDEX_FILE=$root/index
git -C ../source read-tree HEAD
git -C ../source apply --cached "$root/source.patch"
git -C ../source apply --cached "$root/checks.patch"
tree=$(git -C ../source write-tree)
test "$tree" = ad607ec68d6682fb97d6510f25059109047fb7d4
git -C ../source apply --cached "$root/trace.patch"
tree=$(git -C ../source write-tree)
test "$tree" = eaf4d335211c3b4b9cc8a5c229aaa59fc259bdd4
echo "qwen4-serving pilot 21 trace tree $tree"
mkdir work
git -C ../source archive "$tree" | tar xf - -C work
unset GIT_INDEX_FILE
find work -type f -exec shasum -a 256 {} + >"$proof/source.sha256"
cmp THIRD_PARTY.md work/experiments/qwen4-serving/THIRD_PARTY.md
cp THIRD_PARTY.md "$proof/"
export CARGO_TARGET_DIR=$root/target
(
    cd work/experiments/qwen4-serving
    cargo fetch --locked
    cargo tree --frozen -e normal,build -f '{p} {f}' >"$proof/qwen4.graph"
    grep -F 'cubecl-cpp v' "$proof/qwen4.graph" | grep -F 'rev=d39427924d8c2536a525eb0486d4a7571c49c6b2#d3942792'
    cargo rustc --release --frozen --bin qwen4-serving -vv -- -C "link-arg=-Wl,-map,$proof/qwen4.map"
)
shasum -a 256 -c "$proof/source.sha256"
test -s "$proof/qwen4.map"
cp "$CARGO_TARGET_DIR/release/qwen4-serving" "$bin"
shasum -a 256 "$bin" >"$proof/qwen4.before-signing"
codesign -s - -f "$bin"
codesign -dv --verbose=4 "$bin" 2>"$proof/qwen4.identity"
grep -Fx 'Signature=adhoc' "$proof/qwen4.identity"
grep -Eq '^CDHash=[0-9a-f]{40}$' "$proof/qwen4.identity"
xcrun otool -L "$bin" >"$proof/qwen4.links"
awk 'NR > 1 && $1 !~ /^\/(System\/Library\/Frameworks|usr\/lib)\// {exit 1} END {if (NR < 2) exit 1}' "$proof/qwen4.links"
