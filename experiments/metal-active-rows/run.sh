#!/bin/sh
set -eu
uname -m; sw_vers; sysctl -n machdep.cpu.brand_string; rustc --version
xcrun clang++ -std=c++17 -fobjc-arc -O2 -c device.mm -o device.o
rustc --edition=2021 -O check.rs -C link-arg=device.o -l objc -l c++ -l framework=Foundation -l framework=Metal -o active-rows
./active-rows
./active-rows int4
