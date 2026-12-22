#!/bin/bash
set -euo pipefail
export DEVELOPER_DIR=/Applications/Xcode_27.3.app/Contents/Developer
export LC_ALL=C
mkdir air
cd air
exec 2>tools.stderr
echo 'c4e3b2697804bc126cb9322764ee224429683f594e768a7b3a4c542993bad269  ../recipe/kits/m5-air/inputs.tgz' | shasum -a 256 -c -
tar xzf ../recipe/kits/m5-air/inputs.tgz
shasum -a 256 -c raw.sha256
{
    echo "$GITHUB_SHA $GITHUB_RUN_ID $GITHUB_RUN_ATTEMPT $ImageOS $ImageVersion"
    echo "DEVELOPER_DIR=$DEVELOPER_DIR"
    sw_vers
    xcodebuild -version
    xcrun --sdk macosx --show-sdk-path
    xcrun --sdk macosx --show-sdk-version
} >tools.txt
if ! tool=$(xcrun --sdk macosx --find metal) || ! xcrun --sdk macosx metal --version >>tools.txt; then
    echo unavailable >status
    exit 0
fi
shasum -a 256 "$tool" >>tools.txt
status=complete
while read -r sha input; do
    mkdir "$sha"
    cp "$input" "$sha/kernel.metal"
    (
        cd "$sha"
        cmd=(xcrun --sdk macosx metal -fno-fast-math -c kernel.metal -o kernel.air)
        printf '%s\n' "${cmd[*]}" >command
        rc=0
        "${cmd[@]}" >stdout 2>stderr || rc=$?
        echo "$rc" >exit
    ) </dev/null
    if test "$(cat "$sha/exit")" != 0 || ! test -s "$sha/kernel.air"; then status=incomplete; fi
done <raw.sha256
echo "$status" >status
find . -type f ! -name SHA256SUMS | sort | xargs shasum -a 256 >SHA256SUMS
