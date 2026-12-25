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

# Run from the repository root after compiling both targets into /build.
set -euo pipefail
image=${1:?Expected Ceph SDK image}
build=$(realpath -e "${2:?Expected build directory}")
reports=${3:?Expected report directory}
mkdir -p "$reports"
reports=$(realpath "$reports")
prefix="kv-agent-$$"
suites=(smoke functional recovery network)
declare -A pids

cleanup() {
    for suite in "${suites[@]}"; do
        docker rm -f "$prefix-$suite" >/dev/null 2>&1 || true
    done
    docker image rm "$prefix-network" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_suite() {
    local suite=$1 sdk=$image
    local -a options=() command=(kv_semantics/scripts/run-kv-agent-integration.sh /build/agent /build/simulator "$suite")
    case "$suite" in
        smoke) command=(kv_semantics/scripts/run-kv-agent-smoke.sh /build/agent) ;;
        network)
            # Install nft in a disposable image. Tests themselves have no external network.
            sdk="$prefix-network"
            docker build --build-arg "SDK=$image" -t "$sdk" - <<'DOCKERFILE'
ARG SDK
FROM ${SDK}
RUN apt-get update && apt-get install -y --no-install-recommends nftables && rm -rf /var/lib/apt/lists/*
DOCKERFILE
            options+=(--cap-add NET_ADMIN)
            ;;
    esac
    docker run --rm --init --name "$prefix-$suite" --network none "${options[@]}" \
        -v "$PWD:/work:ro" -w /work -v "$build:/build:ro" \
        -v "$reports/$suite:/results" -e KV_RESULTS_DIR=/results -e KV_CEPH_PROFILE=fast \
        "$sdk" "${command[@]}"
}

for suite in "${suites[@]}"; do
    mkdir -p "$reports/$suite"
    echo "Starting $suite"
    (TIMEFORMAT='wall %3R'; time run_suite "$suite") >"$reports/$suite.log" 2>&1 &
    pids[$suite]=$!
done

status=0
for suite in "${suites[@]}"; do
    if wait "${pids[$suite]}"; then
        result=PASS
    else
        result="FAIL ($?)"
        status=1
    fi
    log="$reports/$suite.log"
    echo "::group::$suite $result"
    cat "$log"
    echo "::endgroup::"
    elapsed=$(awk '$1 == "wall" {seconds=$2} END {print seconds}' "$log")
    echo "$suite $result (${elapsed}s)"
done
exit "$status"
