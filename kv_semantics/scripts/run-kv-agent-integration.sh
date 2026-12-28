#!/usr/bin/env bash
# MIT License
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Usage: run-kv-agent-integration.sh AGENT BUILD [functional|recovery|network|concurrency|all] [case regex]
set -euo pipefail
agent=$(realpath "${1:-agent-build}")
build=${2:-sim-build}
suite=${3:-functional}
if [[ ${KV_NETWORK_FAULTS:-0} == 1 && $# -lt 3 ]]; then suite=network; fi
case "$suite" in
    functional|recovery|network|concurrency) label="^$suite$" ;;
    all) label='^agent$' ;;
    *) echo "Unknown suite: $suite" >&2; exit 2 ;;
esac

export LD_LIBRARY_PATH="$agent/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# The generated test file uses absolute paths to the shared read-only binaries.
# Each container keeps its own CTest logs, locks and last-failed state.
results=${KV_RESULTS_DIR:-$build}
if [[ "$results" != "$build" ]]; then
    mkdir -p "$results"
    cp "$build/CTestTestfile.cmake" "$results/"
fi
ctest --test-dir "$results" --no-tests=error --output-on-failure \
    -L "$label" -R "${4:-.*}"
