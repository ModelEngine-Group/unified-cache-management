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

# Run from the Ceph development image, after build-kv-agent.sh.
set -euo pipefail
src=$(cd "$(dirname "$0")/../tests/simulator" && pwd)
agent=$(realpath "${1:-agent-build}")
build=${2:-sim-build}

lib="$agent/lib/libkv_agent.so"
[[ -f "$lib" ]] || { echo "Missing $lib. Run build-kv-agent.sh first." >&2; exit 1; }
cmake -S "$src" -B "$build" -DBUILD_TESTING=ON -DKV_AGENT_LIBRARY="$lib"
cmake --build "$build" --parallel "${JOBS:-4}"
