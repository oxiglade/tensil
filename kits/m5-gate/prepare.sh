#!/bin/bash
set -euo pipefail
root=$PWD
bins=$root/../result/bins
proof=$root/../result/proof
export GIT_INDEX_FILE=$root/index
git -C ../source read-tree HEAD
test "$(git -C ../source write-tree)" = 413a0de911ceff07cd3a6453d53462633364e0c0
while read -r patch tree; do
    git -C ../source apply --cached "$root/$patch"
    test "$(git -C ../source write-tree)" = "$tree"
    echo "$patch tree $tree"
done <trees
tree=$(git -C ../source write-tree)
unset GIT_INDEX_FILE
mkdir trial
git -C ../source archive "$tree" | tar xf - -C trial
find trial -type f -exec shasum -a 256 {} + >"$proof/source.sha256"
for role in local graph audit; do
    (
        cd trial
        bin=gate-local
        if test "$role" != local; then
            cd experiments/qwen25-dense
            bin=qwen25-dense
        fi
        if test "$role" != graph; then
            export TENSIL_GATE_AUDIT=1 RUSTFLAGS='--cfg gate_audit'
        fi
        if test "$role" = local; then export RUSTFLAGS="$RUSTFLAGS --cfg gate_local"; fi
        export CARGO_TARGET_DIR="$root/target-$role"
        echo "$role features metal audit ${TENSIL_GATE_AUDIT:-off} flags ${RUSTFLAGS:-none}"
        cargo fetch --locked
        cargo tree --frozen --features metal -e normal,build -f '{p} {f}' >"$proof/$role.graph"
        grep -E 'tensil v0\.0\.1 \(.*\) metal$' "$proof/$role.graph"
        grep -F 'cubecl-cpp v' "$proof/$role.graph" | grep -F 'rev=d39427924d8c2536a525eb0486d4a7571c49c6b2#d3942792'
        cargo rustc --frozen --release --features metal --bin "$bin" -vv -- -C "link-arg=-Wl,-map,$proof/$role.map"
        cp "$CARGO_TARGET_DIR/release/$bin" "$bins/$role"
        find "$CARGO_TARGET_DIR/release/build" -type f -path '*/out/*' -exec shasum -a 256 {} + >"$proof/$role.generated"
        grep -F '/out/libtensil_metal.a' "$proof/$role.generated"
    )
done
shasum -a 256 -c "$proof/source.sha256"
xcrun clang -Wall -Wextra -Werror -O2 guard.c -Wl,-map,"$proof/guard.map" -o "$bins/guard"
for bin in "$bins"/*; do
    name=${bin##*/}
    test -s "$proof/$name.map"
    codesign -s - -f "$bin"
    codesign -dv --verbose=4 "$bin" 2>"$proof/$name.identity"
    grep -Eq '^CDHash=[0-9a-f]{40}$' "$proof/$name.identity"
    xcrun otool -L "$bin" >"$proof/$name.links"
    awk 'NR > 1 && $1 !~ /^\/(System\/Library\/Frameworks|usr\/lib)\// {exit 1} END {if (NR < 2) exit 1}' "$proof/$name.links"
done
