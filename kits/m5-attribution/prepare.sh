#!/bin/bash
set -euo pipefail
root=$PWD
proof=$root/../result/proof
rev=d39427924d8c2536a525eb0486d4a7571c49c6b2
export ATTR_PATCH=4ef82380dfb5581f3632f09b3c7c8bcc08cc536a2ca8772e6661ea8fa09100cd
echo "$ATTR_PATCH  traversal.patch" | shasum -a 256 -c -
export GIT_INDEX_FILE=$root/index
git -C ../source read-tree HEAD
git -C ../source apply --cached "$root/v-on.patch"
test "$(git -C ../source write-tree)" = 3491b9eda9ec472ee17588d7205f9ddb0e62d4e9
git -C ../source apply --cached "$root/measure.patch"
mkdir probes
git -C ../source archive "$(git -C ../source write-tree)" | tar xf - -C probes
(
    cd probes
    python3 -I ../instrument.py
    git --git-dir="$root/../source/.git" --work-tree="$PWD" add -u -- src
)
tree=$(git -C ../source write-tree)
echo "instrumented $tree traversal.patch $ATTR_PATCH"
test "$tree" = 189b7b299d7067d29424ad840b9ace1af4986e8f
git -C ../source apply --cached "$root/cache-helpers-r2.patch"
tree=$(git -C ../source write-tree)
echo "identity $tree"
test "$tree" = 9d815185c8828dbb9846d6480a7796ad0545ff8b
unset GIT_INDEX_FILE
mkdir src
git -C ../source archive "$tree" | tar xf - -C src
cd src/experiments/qwen25-dense
lock=4cbc53a3108129ce109b9713eb036d7691d589a28579fe42e755460e3b631a2f
echo "$lock  Cargo.lock" | shasum -a 256 -c -
cargo fetch --locked
checkout=("$CARGO_HOME"/git/checkouts/cubecl-*/d394279)
test "${#checkout[@]}" = 1
test "$(git -C "$checkout" rev-parse HEAD)" = "$rev"
mkdir "$root/compiler"
git -C "$checkout" archive "$rev" | tar xf - -C "$root/compiler"
cpp=$root/compiler/crates/cubecl-cpp
builtin=$cpp/src/metal/builtin.rs
echo "d213148793a7251f54777cfe1cc501198b170bb427b0968974a2ed1f2590b573  $builtin" | shasum -a 256 -c -
for arm in U V K; do
    features=metal
    if test "$arm" = V; then
        (cd "$root/compiler" && patch -p1 <../traversal.patch)
    fi
    if test "$arm" = K; then features=metal,tensil/cubecl; fi
    if test "$arm" != U; then
        echo "709e7a644594ce618bd2ea0cca852a60ac380a8232c7f2fc167b4fec1f4ca1ad  $builtin" | shasum -a 256 -c -
    fi
    echo "arm $arm compiler $rev patch $ATTR_PATCH features $features"
    shasum -a 256 "$builtin"
    graph=(tree --frozen --features "$features" -e normal,build -f '{p} {f}')
    cargo "${graph[@]}" >"$proof/$arm.locked"
    local_cargo=(cargo --config "paths=['$cpp']")
    "${local_cargo[@]}" "${graph[@]}" >"$proof/$arm.override"
    sed -E 's@ \((https://github.com/oxiglade/cubecl[^)]*|/[^)]*/compiler/crates/cubecl-cpp)\)@@g' "$proof/$arm.locked" >"$root/base"
    sed -E 's@ \(/[^)]*/compiler/crates/cubecl-cpp\)@@g' "$proof/$arm.override" | cmp - "$root/base"
    grep -F "cubecl-cpp v" "$proof/$arm.override" | grep -F "($cpp)"
    "${local_cargo[@]}" build --frozen --release --features "$features" -vv
    cp target/release/qwen25-dense "$root/../result/bins/$arm"
    codesign -s - -f "$root/../result/bins/$arm"
    xcrun otool -L "$root/../result/bins/$arm" >"$proof/$arm.links"
    awk 'NR > 1 && $1 !~ /^\/(System\/Library|usr\/lib)\// {exit 1} END {if (NR < 2) exit 1}' "$proof/$arm.links"
    mv target "$root/target-$arm"
    echo "$lock  Cargo.lock" | shasum -a 256 -c -
done
cmp "$proof/U.override" "$proof/V.override"

cd "$root"
export GIT_INDEX_FILE="$root/tags.index"
git -C ../source read-tree HEAD
git -C ../source apply --cached "$root/tags.patch"
tree=$(git -C ../source write-tree)
test "$tree" = 63182b651eab0f1f81cbdbe515f0fe531273a22d
git -C ../source -c tar.umask=0002 archive --format=tar --mtime=2026-12-21T00:00:00Z "$tree" >tags.tar
echo 'fc5d11cc35d36a5bd6bbfe835124612673376cbc1a426431a88e6cfeaeb8817b  tags.tar' | shasum -a 256 -c -
git -C ../source apply --cached "$root/selector-pid.patch"
tree=$(git -C ../source write-tree)
echo "selectors $tree"
test "$tree" = 2586723f1003222b70dbe94d039ce6e2a2f1161f
unset GIT_INDEX_FILE
mkdir tags
git -C ../source archive "$tree" | tar xf - -C tags
cd tags
echo '7c262dbb72be3b4d8fb85ba3ee0e7bd177f4434cf6208d0b4bbc20a4b5e98c84  Cargo.lock' | shasum -a 256 -c -
cargo fetch --locked
export CARGO_TARGET_DIR="$PWD/target"
test ! -e "$CARGO_TARGET_DIR"
cargo test --frozen --lib --release --no-run --features metal,cubecl --message-format=json >"$proof/tags.json"
bin=$(jq -ers '[.[] | select(.executable and (.fresh == false)) | .executable] | if length == 1 then .[0] else error("expected one test binary") end' "$proof/tags.json")
cp "$bin" "$root/../result/bins/T"
codesign -s - -f "$root/../result/bins/T"
xcrun otool -L "$root/../result/bins/T" >"$proof/T.links"
awk 'NR > 1 && $1 !~ /^\/(System\/Library|usr\/lib)\// {exit 1} END {if (NR < 2) exit 1}' "$proof/T.links"
codesign --verify --strict "$root/../result/bins/T"
"$root/../result/bins/T" --list >"$proof/T.list"
test "$(grep -c ': test$' "$proof/T.list")" = 71
grep -Fx '71 tests, 0 benchmarks' "$proof/T.list"
grep -Fx 'metal::generated_v_tags_match_the_stock_kernels: test' "$proof/T.list"
grep -Fx 'metal::v_tags_match_untagged_scan: test' "$proof/T.list"
