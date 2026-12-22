#!/bin/bash
set -euo pipefail
probe=$1
work=$2
proof=$3
for value in unset 0 01 true empty 1; do
    log=$proof/switch-$value
    args=(PATH=/usr/bin:/bin LC_ALL=C HOME="$work/home" TMPDIR="$work/cwd")
    if test "$value" != unset; then args+=(TENSIL_VTAG_RECEIPTS="${value%empty}"); fi
    env -i "${args[@]}" "$probe" --exact metal::source_cache::tests::only_a_complete_approved_pair_skips_lowering \
        --nocapture --test-threads=1 >"$log.out" 2>"$log.err"
    grep -F 'test result: ok. 1 passed; 0 failed' "$log.out"
    if test "$value" != 1; then test ! -s "$log.err"; fi
done
grep -Ex 'vtags (disk|fresh) writer=[0-9a-f]{64} reader=[0-9a-f]{64} native_ok=true' "$proof/switch-1.err" | cut -d' ' -f2 | sort -u >"$proof/switch.routes"
test "$(cat "$proof/switch.routes")" = $'disk\nfresh'
test "$(grep -cx 'vtags bypass would-block' "$proof/switch-1.err")" -eq 2
