#!/bin/sh
set -eu
cd "$(dirname "$0")"
build=../../target/residual-api
mkdir -p "$build"
case "${1-}" in
    --expert)
        export TENSIL_EXPERT="$(pwd)/$build/expert.bin" TENSIL_ORACLE="$(pwd)/$build/oracle.bin"
        if [ ! -f "$TENSIL_EXPERT" ]; then python3 fetch_expert.py "$TENSIL_EXPERT"; fi
        python3 oracle.py "$TENSIL_EXPERT" "$TENSIL_ORACLE"
        ;;
    '') ;;
    *) echo 'usage: sh run.sh [--expert]' >&2; exit 2 ;;
esac
cd ../..
cargo run --offline --features metal --release --example residual
cargo test --offline --features metal --release --test prepared -- --nocapture
if [ -n "${TENSIL_EXPERT-}" ]; then
    TENSIL_METAL_COUNTERS=1 cargo test --offline --features metal --release --test prepared -- --ignored --test-threads=1 --nocapture
fi
