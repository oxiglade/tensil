#!/bin/bash
set -euo pipefail

kit=$1
root=$PWD
mkdir kit result result/bins result/proof
cp recipe/kits/"$kit"/* kit/
cd kit
echo "$2  SHA256SUMS" | shasum -a 256 -c -
shasum -a 256 -c SHA256SUMS
cp SHA256SUMS ../result/proof/inputs.sha256

proof() {
    python3 - "$root" "$@" <<'PY'
import os, pathlib, sys
root = pathlib.Path(sys.argv[1])
paths = sorted((root / 'result/proof').iterdir())
failed = len(sys.argv) > 2
if failed:
    print(f'build.sh failed at line {sys.argv[2]}')
    for pattern in ('kit/work/*.log', 'kit/proof/*.json'):
        paths += [p for p in sorted(root.glob(pattern)) if not (root / 'result/proof' / p.name).exists()]
for path in paths:
    text = path.read_text(errors='replace')
    for value, label in [(str(root), '$WORK'), (os.environ['HOME'], '$HOME'),
                         (os.environ['TMPDIR'].rstrip('/'), '$TMPDIR')]:
        text = text.replace(value, label)
    if failed:
        print(f'--- {path.relative_to(root)} ---')
        print(text)
    else:
        path.write_text(text)
PY
}
exec 3>&2
trap 'proof "$LINENO" >&3' ERR

export DEVELOPER_DIR=/Applications/Xcode_27.3.app/Contents/Developer
export MACOSX_DEPLOYMENT_TARGET=26.0
SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
export SDKROOT
export CARGO_HOME="$root/cargo"
{
    echo "workflow $GITHUB_SHA run $GITHUB_RUN_ID attempt $GITHUB_RUN_ATTEMPT"
    echo "image $ImageOS $ImageVersion"
    git -C ../source show -s --format='source %H tree %T' HEAD
    shasum -a 256 ../recipe/.github/workflows/metal-kit.yml ../recipe/build.sh
    sw_vers
    uname -sm
    echo "DEVELOPER_DIR=$DEVELOPER_DIR SDKROOT=$SDKROOT MACOSX_DEPLOYMENT_TARGET=$MACOSX_DEPLOYMENT_TARGET"
    xcodebuild -version
    xcrun --sdk macosx --show-sdk-version
    rustup which rustc
    rustup which cargo
    rustc -Vv
    cargo -Vv
    for tool in clang ld; do xcrun --find "$tool"; done
    xcrun clang --version
    xcrun ld -v
    if ! xcrun --find metal; then
        echo 'offline metal absent'
    elif ! xcrun metal --version; then
        echo 'offline metal unavailable'
    fi
} >../result/proof/tools.log 2>&1
test "$(uname -sm)" = 'Darwin arm64'
test "$(xcodebuild -version)" = $'Xcode 27.3\nBuild version 27C47'
test "$(xcrun --sdk macosx --show-sdk-version)" = 27.3
rustc -Vv | grep -Fx 'host: aarch64-apple-darwin'
cargo -Vv | grep -Fx 'host: aarch64-apple-darwin'
[[ $(rustc -V) == "rustc $RUSTUP_TOOLCHAIN ($3 "* ]]
[[ $(cargo -V) == "cargo $RUSTUP_TOOLCHAIN (3acc79c0c "* ]]

bash prepare.sh >../result/proof/build.log 2>&1
cd ../result
for bin in bins/*; do
    test -x "$bin"
    test "$(lipo -archs "$bin")" = arm64
    codesign --verify --strict --verbose=4 "$bin"
    xcrun vtool -show-build "$bin" >"proof/${bin##*/}.version"
    grep -Eq '^[[:space:]]+minos 26\.0$' "proof/${bin##*/}.version"
    grep -Eq '^[[:space:]]+sdk 27\.3$' "proof/${bin##*/}.version"
done >proof/signatures.log 2>&1
shasum -a 256 bins/* | cut -d' ' -f1 | sort | uniq -d >duplicates
test ! -s duplicates
proof
stat -f '%Lp %N' bins/* proof/* >modes
shasum -a 256 modes bins/* proof/* >SHA256SUMS
COPYFILE_DISABLE=1 tar cf ../result.tar bins proof modes SHA256SUMS
cd ..
shasum -a 256 result.tar
