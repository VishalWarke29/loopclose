#!/bin/sh
# Builds, tests and runs the benchmark. Needs cmake, a C++17 compiler, and Python with gtsam and numpy.
set -e
[ -d third_party/eigen ] || git clone -q --depth 1 --branch 3.3.7 https://github.com/eigenteam/eigen-git-mirror third_party/eigen
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build
./build/test_posegraph
python3 -m pytest -q tests
python3 scripts/bench.py        # about 15 minutes; writes out/report.json
