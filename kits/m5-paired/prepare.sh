#!/bin/bash
set -euo pipefail
root=$PWD
bins=$root/../result/bins
proof=$root/../result/proof
base=$root/../recipe/kits/m5-gate
export GIT_INDEX_FILE=$root/index
git -C ../source read-tree HEAD
test "$(git -C ../source write-tree)" = f790d20ccc590b7fe76d55daf08114092b426528
git -C ../source apply --cached "$base/gate.patch" "$base/dense.patch"
test "$(git -C ../source write-tree)" = d42526faf8b746c670cca5bfb8dbd47161f38c7d
git -C ../source apply --cached "$root/adapter.patch"
tree=$(git -C ../source write-tree)
test "$tree" = cd1734b86e1317bd6150fea2ba6820287580b091
mkdir stock
git -C ../source archive "$tree" | tar xf - -C stock
unset GIT_INDEX_FILE
find stock -type f -exec shasum -a 256 {} + >"$proof/source.sha256"
export CARGO_TARGET_DIR=$root/target TENSIL_GATE_AUDIT=1 RUSTFLAGS='--cfg gate_audit'
release=$CARGO_TARGET_DIR/release
(
    cd stock
    cargo fetch --locked
    cargo tree --frozen --features metal -e normal,build -f '{p} {f}' >"$proof/stock.graph"
    cargo rustc --frozen --release --lib --features metal --crate-type staticlib
    xcrun clang -O2 -Wall -Wextra -Werror -DMETAL_LOCAL ../driver.c "$release/libtensil.a" \
        -lc++ -lobjc -framework Foundation -framework CoreFoundation -framework IOKit -framework Metal \
        -framework Security -framework SystemConfiguration -Wl,-map,"$proof/driver.map" -o "$bins/driver"
)
shasum -a 256 -c "$proof/source.sha256"
xcrun clang -O2 -Wall -Wextra -Werror "$base/guard.c" -Wl,-map,"$proof/guard.map" -o "$bins/guard"
for bin in "$bins"/*; do
    name=${bin##*/}
    test -s "$proof/$name.map"
    codesign -s - -f "$bin"
    codesign -dv --verbose=4 "$bin" 2>"$proof/$name.identity"
    xcrun otool -L "$bin" >"$proof/$name.links"
    xcrun nm -gU "$bin" >"$proof/$name.symbols"
done
