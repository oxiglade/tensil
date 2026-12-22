#!/bin/bash
set -euo pipefail
root=$PWD
bins=$root/../result/bins
proof=$root/../result/proof
export GIT_INDEX_FILE=$root/index
git -C ../source read-tree HEAD
. ./pins.sh
for arm in S G; do
    if test "$arm" = S; then
        tree=$stock
        lock=$stock_lock
    else
        while read -r patch tree; do
            git -C ../source apply --cached "$root/$patch"
            test "$(git -C ../source write-tree)" = "$tree"
        done <trees
        tree=$candidate
        lock=$candidate_lock
    fi
    test "$(git -C ../source write-tree)" = "$tree"
    echo "$arm tree $tree lock $lock features metal"
    mkdir "$arm"
    git -C ../source archive "$tree" | tar xf - -C "$arm"
    (
        unset GIT_INDEX_FILE
        cd "$arm/experiments/qwen25-dense"
        echo "$lock  Cargo.lock" | shasum -a 256 -c -
        cargo fetch --locked
        cargo tree --frozen --features metal -e normal,build -f '{p} {f}' >"$proof/$arm.graph"
        grep -E 'tensil v0\.0\.1 \(.*\) metal$' "$proof/$arm.graph"
        grep -F 'cubecl-cpp v' "$proof/$arm.graph" | grep -F 'rev=d39427924d8c2536a525eb0486d4a7571c49c6b2#d3942792'
        cargo build --frozen --release --features metal -vv
        cp target/release/qwen25-dense "$bins/$arm"
        echo "$lock  Cargo.lock" | shasum -a 256 -c -
    )
done
unset GIT_INDEX_FILE
xcrun clang -Wall -Wextra -Werror -O2 snapshot.c -o "$bins/snapshot"
for bin in "$bins"/*; do
    name=${bin##*/}
    codesign -s - -f "$bin"
    codesign -dv --verbose=4 "$bin" 2>"$proof/$name.identity"
    grep -Eq '^CDHash=[0-9a-f]{40}$' "$proof/$name.identity"
    if test "$name" != snapshot; then
        xcrun vtool -show-build "$bin" >"$proof/$name.version"
        grep -Eq '^[[:space:]]+minos 26\.0$' "$proof/$name.version"
        grep -Eq '^[[:space:]]+sdk 27\.3$' "$proof/$name.version"
    fi
    xcrun otool -L "$bin" >"$proof/$name.links"
    awk 'NR > 1 && $1 !~ /^\/(System\/Library\/Frameworks|usr\/lib)\// {exit 1} END {if (NR < 2) exit 1}' "$proof/$name.links"
done
grep -F '/Security.framework/' "$proof/G.links"
/usr/bin/perl -c run.pl
(
    cd G
    echo "$probe_lock  Cargo.lock" | shasum -a 256 -c -
    TENSIL_METAL_TEST_HOOKS=1 cargo test --locked --lib --features metal --no-run --message-format=json >../tests.jsonl
)
probe=$(python3 -c 'import json,sys; p, = [r["executable"] for r in map(json.loads,sys.stdin) if r.get("executable") and r["profile"]["test"]]; print(p)' <tests.jsonl)
codesign -s - -f "$probe"
codesign --verify --strict "$probe"
codesign -dv --verbose=4 "$probe" 2>"$proof/probe.identity"
hash=$(sed -n 's/^CDHash=//p' "$proof/probe.identity")
umask 077
work=$(mktemp -d /private/tmp/m5warm.XXXXXX)
trap 'chmod -RN "$work"; rm -rf "$work"' EXIT
mkdir "$work/home" "$work/cwd"
bash switch.sh "$probe" "$work" "$proof"
check_home() {
    env -i PATH=/usr/bin:/bin LC_ALL=C HOME="$work/home" TMPDIR="$work/cwd" PROBE_CDHASH="$hash" \
        "$probe" --exact "metal::source_cache::tests::$1" --test-threads=1 >"$proof/$2.log" 2>&1
}
check_home private_roots_only roots
grep -F 'test result: ok. 1 passed; 0 failed' "$proof/roots.log"
snap() { "$bins/snapshot" "$work/home" "$work/cwd" | LC_ALL=C sort; }
snap >"$proof/empty.meta"
test "$(wc -l <"$proof/empty.meta")" -eq 2
for pass in first repeat; do
    check_home signed_private_home "$pass"
    grep -F 'test result: ok. 1 passed; 0 failed' "$proof/$pass.log"
    snap >"$proof/$pass.meta"
    test "$(wc -l <"$proof/$pass.meta")" -eq 6
done
cmp "$proof/first.meta" "$proof/repeat.meta"
dir=$work/home/Library/Caches/tensil/metal-source-v1
touch "$dir/writer" "$dir/reader"
snap >"$proof/files.meta"
test "$(wc -l <"$proof/files.meta")" -eq 8
chmod 0644 "$dir/writer"
if snap; then exit 1; fi
chmod 0600 "$dir/writer"
chmod 0755 "$dir"
if snap; then exit 1; fi
chmod 0700 "$dir"
chmod +a 'everyone deny delete' "$work/home/Library"
check_home signed_private_home deny
grep -F 'test result: ok. 1 passed; 0 failed' "$proof/deny.log"
chmod +a "user:$(id -un) allow list" "$dir"
rc=0
check_home signed_private_home allow || rc=$?
test "$rc" = 101
line=$(awk '/let dir = directory\(\).unwrap\(\);/ {print NR}' G/src/metal/source_cache.rs)
grep -F "src/metal/source_cache.rs:$line:" "$proof/allow.log"
grep -F 'called `Option::unwrap()` on a `None` value' "$proof/allow.log"
chmod -N "$dir" "$work/home/Library"
check_home signed_private_home restored
grep -F 'test result: ok. 1 passed; 0 failed' "$proof/restored.log"
