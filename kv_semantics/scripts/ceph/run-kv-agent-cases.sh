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

# gtest_add_tests supplies one filter. Keep the timeout inside the MON wrapper
# so its EXIT trap can clean up even if the worker hangs.
set -euo pipefail
wrapper=$(cd "$(dirname "$0")" && pwd)/run-with-ceph-mon.sh
filter=$1
binary=$2
case "$filter" in
    --gtest_filter=AgentNetworkTest.*)
        command -v nft >/dev/null || { echo "Network tests require nft and NET_ADMIN" >&2; exit 1; }
        ;;
    --gtest_filter=AgentControlPlaneTest.*|--gtest_filter=AgentRecoveryTest.*|--gtest_filter=AgentConcurrencyTest.*) ;;
    *) echo "Invalid test filter: $filter" >&2; exit 2 ;;
esac

export KV_AGENT_CASE=1
export KV_TEST_AUTO_OUT=0
export KV_AUTO_MARK_IN=false
export KV_CEPH_PROFILE=${KV_CEPH_PROFILE:-fast}
budget=180
if [[ $filter == --gtest_filter=AgentRecoveryTest.AutoOutAndRejoin ]]; then
    export KV_TEST_AUTO_OUT=1
    if [[ $KV_CEPH_PROFILE == standard ]]; then budget=1100; fi
elif [[ $filter == --gtest_filter=AgentRecoveryTest.ManualOutAndAutomaticRejoin ]]; then
    export KV_AUTO_MARK_IN=true
fi

# Cases reuse OSD IDs, so every iteration needs its own MON. KV_CASE_REPEATS
# repeats one case to expose intermittent failures. The first failing iteration
# stops this case only: its log and seed are the evidence, and further
# iterations of the same defect only cost time. CTest keeps running the
# remaining cases, so one failure never hides the others.
repeats=${KV_CASE_REPEATS:-1}
[[ $repeats =~ ^[1-9][0-9]*$ ]] || { echo "Invalid KV_CASE_REPEATS: $repeats" >&2; exit 2; }
base_seed=${KV_JITTER_SEED:-}

# Only a random jitter schedule can fail intermittently. The other cases force
# their interleaving, so repeating them would rerun the same schedule.
case "$filter" in
    --gtest_filter=AgentConcurrencyTest.ConcurrentGroupCreation | \
        --gtest_filter=AgentConcurrencyTest.ConcurrentMemberRotation | \
        --gtest_filter=AgentConcurrencyTest.FullMemberRotation) ;;
    *)
        if (( repeats > 1 )); then
            echo "$filter: forced interleaving, running once instead of $repeats times"
        fi
        repeats=1
        ;;
esac

for ((iteration = 1; iteration <= repeats; ++iteration)); do
    if [[ -n $base_seed ]]; then
        export KV_JITTER_SEED=$((base_seed + iteration - 1))
    fi
    echo "=== $filter iteration $iteration/$repeats seed=${KV_JITTER_SEED:-random}"
    if "$wrapper" timeout -k 5 "$budget" "$binary" "$filter"; then
        echo "PASS $filter iteration $iteration"
        continue
    fi
    status=$?
    echo "FAIL $filter iteration $iteration of $repeats (exit $status, seed=${KV_JITTER_SEED:-random})" >&2
    exit 1
done

echo "$filter: $repeats iteration(s) passed"
