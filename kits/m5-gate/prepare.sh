#!/bin/bash
set -euo pipefail
root=$PWD
bins=$root/../result/bins
proof=$root/../result/proof
export GIT_INDEX_FILE=$root/index
git -C ../source read-tree HEAD
test "$(git -C ../source write-tree)" = f790d20ccc590b7fe76d55daf08114092b426528
while read -r patch tree; do
    git -C ../source apply --cached "$root/$patch"
    test "$(git -C ../source write-tree)" = "$tree"
    echo "$patch tree $tree"
done <trees
stock=$(git -C ../source write-tree)
mkdir pilot
git -C ../source archive "$stock" | tar xf - -C pilot
while read -r arm projection tree fixture patches; do
    git -C ../source read-tree "$stock"
    for patch in $patches; do git -C ../source apply --cached "$root/$patch"; done
    test "$(git -C ../source write-tree)" = "$projection"
    git -C ../source apply --cached "$root/untimed.patch"
    test "$(git -C ../source write-tree)" = "$tree"
    git -C ../source apply --cached "$root/reuse.patch" "$root/verify-dense.patch"
    test "$(git -C ../source write-tree)" = "$fixture"
    echo "$arm projection $projection untimed $tree fixture $fixture"
    mkdir "$arm"
    git -C ../source archive "$fixture" | tar xf - -C "$arm"
done <variants
unset GIT_INDEX_FILE
find pilot stock gate dense -type f -exec shasum -a 256 {} + >"$proof/source.sha256"
for arm in pilot stock gate dense; do
  for role in local graph audit; do
    (
        cd "$arm"
        name=$arm-$role
        bin=gate-local
        if test "$role" != local; then
            cd experiments/qwen25-dense
            bin=qwen25-dense
        fi
        if test "$role" != graph; then
            export TENSIL_GATE_AUDIT=1 RUSTFLAGS='--cfg gate_audit'
        fi
        if test "$role" = local && test "$arm" != pilot; then export RUSTFLAGS="$RUSTFLAGS --cfg gate_local"; fi
        export CARGO_TARGET_DIR="$root/target-$name"
        echo "$name features metal audit ${TENSIL_GATE_AUDIT:-off} flags ${RUSTFLAGS:-none}"
        cargo fetch --locked
        cargo tree --frozen --features metal -e normal,build -f '{p} {f}' >"$proof/$name.graph"
        grep -E 'tensil v0\.0\.1 \(.*\) metal$' "$proof/$name.graph"
        grep -F 'cubecl-cpp v' "$proof/$name.graph" | grep -F 'rev=d39427924d8c2536a525eb0486d4a7571c49c6b2#d3942792'
        release=$CARGO_TARGET_DIR/release
        if test "$name" = pilot-local; then
            target=aarch64-apple-darwin
            release=$CARGO_TARGET_DIR/$target/release
            export RUSTFLAGS="$RUSTFLAGS -C link-arg=-Wl,-map,$proof/$name.map"
            cargo test --target "$target" --frozen --release --features metal --lib --no-run -vv \
                --message-format=json-render-diagnostics >"$proof/$name.log"
            python3 - "$proof/$name.log" "$release" "$bins/$name" <<'PY'
import json, os, shutil, sys
from pathlib import Path

messages, release, output = map(Path, sys.argv[1:])
with messages.open() as stream:
    artifacts = (json.loads(line) for line in stream if line.startswith('{'))
    image, = (Path(m['executable']).resolve(strict=True) for m in artifacts
              if m['reason'] == 'compiler-artifact' and m['executable']
              and Path(m['manifest_path']).resolve() == Path.cwd() / 'Cargo.toml'
              and m['target']['name'] == 'tensil' and m['target']['kind'] == ['lib']
              and m['profile']['test'] is True)
image.relative_to(release.resolve(strict=True))
if not image.is_file() or not os.access(image, os.X_OK):
    raise SystemExit('invalid libtest executable')
shutil.copy(image, output)
PY
        else
            cargo rustc --frozen --release --features metal --bin "$bin" -vv -- -C "link-arg=-Wl,-map,$proof/$name.map"
            cp "$release/$bin" "$bins/$name"
        fi
        find "$release/build" -type f -path '*/out/*' -exec shasum -a 256 {} + >"$proof/$name.generated"
        grep -F '/out/libtensil_metal.a' "$proof/$name.generated"
        rm -rf "$CARGO_TARGET_DIR"
    )
  done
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
