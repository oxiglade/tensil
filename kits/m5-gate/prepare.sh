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
tree=$(git -C ../source write-tree)
unset GIT_INDEX_FILE
mkdir stock
git -C ../source archive "$tree" | tar xf - -C stock
find stock -type f -exec shasum -a 256 {} + >"$proof/source.sha256"
for role in local graph audit; do
    (
        cd stock
        if test "$role" != local; then
            cd experiments/qwen25-dense
            bin=qwen25-dense
        fi
        if test "$role" != graph; then
            export TENSIL_GATE_AUDIT=1 RUSTFLAGS='--cfg gate_audit'
        fi
        export CARGO_TARGET_DIR="$root/target-$role"
        echo "$role features metal audit ${TENSIL_GATE_AUDIT:-off} flags ${RUSTFLAGS:-none}"
        cargo fetch --locked
        cargo tree --frozen --features metal -e normal,build -f '{p} {f}' >"$proof/$role.graph"
        grep -E 'tensil v0\.0\.1 \(.*\) metal$' "$proof/$role.graph"
        grep -F 'cubecl-cpp v' "$proof/$role.graph" | grep -F 'rev=d39427924d8c2536a525eb0486d4a7571c49c6b2#d3942792'
        release=$CARGO_TARGET_DIR/release
        if test "$role" = local; then
            target=aarch64-apple-darwin
            release=$CARGO_TARGET_DIR/$target/release
            export RUSTFLAGS="$RUSTFLAGS -C link-arg=-Wl,-map,$proof/local.map"
            cargo test --target "$target" --frozen --release --features metal --lib --no-run -vv \
                --message-format=json-render-diagnostics >"$proof/local.log"
            python3 - "$proof/local.log" "$release" "$bins/local" <<'PY'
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
            cargo rustc --frozen --release --features metal --bin "$bin" -vv -- -C "link-arg=-Wl,-map,$proof/$role.map"
            cp "$release/$bin" "$bins/$role"
        fi
        find "$release/build" -type f -path '*/out/*' -exec shasum -a 256 {} + >"$proof/$role.generated"
        grep -F '/out/libtensil_metal.a' "$proof/$role.generated"
    )
done
shasum -a 256 -c "$proof/source.sha256"
for bin in "$bins"/*; do
    name=${bin##*/}
    test -s "$proof/$name.map"
    codesign -s - -f "$bin"
    codesign -dv --verbose=4 "$bin" 2>"$proof/$name.identity"
    grep -Eq '^CDHash=[0-9a-f]{40}$' "$proof/$name.identity"
    xcrun otool -L "$bin" >"$proof/$name.links"
    awk 'NR > 1 && $1 !~ /^\/(System\/Library\/Frameworks|usr\/lib)\// {exit 1} END {if (NR < 2) exit 1}' "$proof/$name.links"
done
