#!/bin/bash
set -euo pipefail
export DEVELOPER_DIR=/Applications/Xcode_27.3.app/Contents/Developer
export xcrun_nocache=1
mkdir install
exec 2>install/stderr
echo "$GITHUB_SHA $GITHUB_RUN_ID $GITHUB_RUN_ATTEMPT $ImageOS $ImageVersion" >install/run
echo '19db6717bb9698ee5eefd76877687fc75cf055dc62468085588bdef0617642f5  recipe/kits/m5-air/capture.sh' | shasum -a 256 -c -
xcodebuild -version >install/xcode
test "$(cat install/xcode)" = $'Xcode 27.3\nBuild version 27C47'
sdk=$(xcrun --sdk macosx --show-sdk-path)
echo "$sdk" >install/sdk
test "$sdk" = "$(cd "$DEVELOPER_DIR" && pwd -P)/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.3.sdk"
test "$(xcrun --sdk macosx --show-sdk-version)" = 27.3
xcodebuild -showComponent MetalToolchain -json >install/before.json
build=$(jq -er '.buildVersion | select(type == "string" and length > 0)' install/before.json)
if ! xcrun --sdk macosx metal --version >install/probe 2>&1; then
    xcodebuild -downloadComponent metalToolchain >install/download.log 2>&1
    for i in {1..30}; do
        if xcrun --sdk macosx metal --version >>install/probe 2>&1; then break; fi
        sleep 2
    done
fi
xcodebuild -showComponent MetalToolchain -json >install/after.json
jq -e --arg build "$build" '.status == "installed" and .buildVersion == $build' install/after.json
xcrun --sdk macosx metal --version >install/version
tool=$(xcrun --sdk macosx --find metal)
shasum -a 256 "$tool" >install/compiler.sha256
bash recipe/kits/m5-air/capture.sh
shasum -a 256 air/tools.txt | tee install/tools.sha256
test "$(cat air/status)" = complete
test ! -s air/tools.stderr
grep -Fx -f install/compiler.sha256 air/tools.txt
(cd air && shasum -a 256 --strict -c SHA256SUMS)
