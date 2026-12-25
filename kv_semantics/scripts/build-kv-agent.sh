#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd "$(dirname "$0")/../agent" && pwd)
build_dir=${1:-agent-build}
ceph=${CEPH_SOURCE_DIR:-/ceph}

cmake -S "$source_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release -DKV_AGENT_BUILD_SHARED=ON \
    -DCEPH_SOURCE_DIR="$ceph" -DCEPH_BUILD_DIR="${CEPH_BUILD_DIR:-$ceph/build}"
cmake --build "$build_dir" --parallel "${JOBS:-4}" \
    --target kv-osd-agent-smoke kv-osdmap-pull-smoke
