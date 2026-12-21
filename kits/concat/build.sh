#!/bin/bash
set -euo pipefail
root=$PWD
export RUSTUP_TOOLCHAIN=1.100.0
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS TENSIL_METAL_COUNTERS TENSIL_METAL_TEST_HOOKS
[[ $(uname -sm) = 'Darwin arm64' ]]
shasum -a 256 -c trees.sha256
mkdir bins proof
rustc -Vv >proof/rustc
for name in src m2; do
    mkdir "proof/$name"
    tar xf "$name.tar" -C "proof/$name"
    export CARGO_TARGET_DIR="$root/proof/$name/target"
    log="$root/proof/$name.json"
    (cd "proof/$name"; cargo test --frozen --lib --release --no-run --features metal --message-format=json) >"$log"
    python3 - "$log" "bins/$name" <<'PY'
import json, shutil, sys
with open(sys.argv[1]) as f:
    path, = [v['executable'] for v in map(json.loads, f) if v.get('executable') and not v['fresh']]
shutil.copy(path, sys.argv[2])
PY
    codesign -s - -f "bins/$name"
    codesign --verify --strict "bins/$name"
    if [[ $name != src ]]; then ! cmp -s bins/src "bins/$name" || exit 1; fi
done
