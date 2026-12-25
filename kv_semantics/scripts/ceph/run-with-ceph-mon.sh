#!/usr/bin/env bash
# Start one disposable MON per command. Smoke also sources start_monitor directly.
set +x
set -euo pipefail

monitor() {
    timeout -k 2 10 sh "$KV_MON_HELPER" "$@"
}

cleanup_monitor() {
    local pid
    for pid in "${smoke_pid:-}" "${mon_pid:-}"; do
        [[ -n "$pid" ]] || continue
        kill "$pid" 2>/dev/null || true
        for _ in {1..50}; do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.1
        done
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    rm -rf -- "${root:?}"
}

# Check effective values on the running MON. "config get" alone only reads
# the database and can miss overrides in the daemon's local configuration.
check_test_policy() {
    local config
    config=$(timeout 10 ceph --admin-daemon "$root/mon.asok" config show)
    jq -e --argjson report "$KV_REPORT_TIMEOUT" --argjson out "$KV_DOWN_OUT" --arg auto_in "$KV_AUTO_MARK_IN" '
        (.mon_osd_report_timeout | tonumber) == $report and
        (.mon_osd_down_out_interval | tonumber) == $out and
        (.mon_osd_min_up_ratio | tonumber) == 0 and
        (.mon_osd_min_in_ratio | tonumber) == 0 and
        .mon_osd_down_out_subtree_limit == "osd" and
        (.mon_osd_adjust_down_out_interval | tostring) == "false" and
        (.mon_osd_auto_mark_in | tostring) == $auto_in and
        (.mon_osd_auto_mark_new_in | tostring) == "false" and
        (.mon_osd_auto_mark_auto_out_in | tostring) == "true"
    ' <<<"$config" >/dev/null || {
        echo "Unexpected MON membership policy" >&2
        jq 'with_entries(select(.key | test("^mon_osd_(report_timeout|down_out|auto_mark|min_.*ratio|adjust_down_out)")))' <<<"$config" >&2
        return 1
    }
    monitor dump | jq -e '(.flags | test("(^|,)(noin|noout|noup|nodown)(,|$)")) | not' >/dev/null ||
        { echo "MON flags block membership transitions" >&2; return 1; }
}

start_monitor() {
    local tool fsid actual deadline
    case "${KV_CEPH_PROFILE:-standard}" in
        fast)
            KV_REPORT_TIMEOUT=10
            KV_DOWN_OUT=120
            if [[ ${KV_TEST_AUTO_OUT:-0} == 1 ]]; then KV_DOWN_OUT=15; fi
            ;;
        standard) KV_REPORT_TIMEOUT=30; KV_DOWN_OUT=900 ;;
        *) echo "Unknown KV_CEPH_PROFILE: $KV_CEPH_PROFILE" >&2; exit 2 ;;
    esac
    export KV_REPORT_TIMEOUT KV_DOWN_OUT
    echo "MON report timeout=${KV_REPORT_TIMEOUT}s, down-out interval=${KV_DOWN_OUT}s" >&2
    umask 077
    unset CEPH_ARGS CEPH_KEYRING
    export PATH="${CEPH_BUILD_DIR:-${CEPH_SOURCE_DIR:-/ceph}/build}/bin:$PATH"
    export LD_LIBRARY_PATH="${CEPH_BUILD_DIR:-${CEPH_SOURCE_DIR:-/ceph}/build}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    for tool in ceph ceph-mon ceph-authtool monmaptool timeout jq; do
        command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
    done
    export KV_MON_IP=127.20.1.1
    export KV_MON_HOST="[v2:${KV_MON_IP}:3300,v1:${KV_MON_IP}:6789]"
    KV_MON_HELPER=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ceph-cluster-ops.sh
    export KV_MON_HELPER
    root=$(mktemp -d)
    root=$(realpath "$root")
    mon_pid=
    smoke_pid=
    trap cleanup_monitor EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    export CEPH_CONF="$root/ceph.conf"
    fsid=$(cat /proc/sys/kernel/random/uuid)
    cat >"$CEPH_CONF" <<CONF
[global]
fsid = $fsid
mon host = $KV_MON_HOST
mon initial members = a
auth cluster required = cephx
auth service required = cephx
auth client required = cephx
run dir = $root
log to file = false
[mon.a]
mon data = $root/mon
admin socket = $root/mon.asok
mon allow pool delete = true
mon osd min up ratio = 0
mon osd min in ratio = 0
mon osd report timeout = $KV_REPORT_TIMEOUT
mon osd down out interval = $KV_DOWN_OUT
mon max pg per osd = 2048
CONF
    if [[ ${KV_AGENT_CASE:-0} == 1 ]]; then
        # Only the manual OUT/rejoin case enables unconditional IN on boot.
        cat >>"$CEPH_CONF" <<POLICY
mon osd auto mark in = $KV_AUTO_MARK_IN
mon osd auto mark new in = false
mon osd auto mark auto out in = true
mon osd adjust down out interval = false
mon osd down out subtree limit = osd
POLICY
    fi
    monitor init "$fsid"
    (cd "$root" && exec ceph-mon -i a -c "$CEPH_CONF" -f) >"$root/mon.log" 2>&1 &
    mon_pid=$!
    deadline=$((SECONDS + 60))
    until actual=$(monitor fsid 2>/dev/null); do
        if ! kill -0 "$mon_pid" 2>/dev/null || (( SECONDS >= deadline )); then
            echo "MON failed to become ready" >&2
            tail -40 "$root/mon.log" >&2
            exit 1
        fi
        sleep 1
    done
    [[ "$actual" == "$fsid" ]] || { echo "Unexpected MON identity" >&2; exit 1; }
    # The Agent queries the MON config database, independently of ceph.conf.
    if [[ ${KV_AGENT_CASE:-0} == 1 ]]; then
        monitor down-out "$KV_DOWN_OUT"
        check_test_policy
    fi
    echo "Private MON ready: $fsid" >&2
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    (( $# )) || { echo "Usage: run-with-ceph-mon.sh COMMAND [ARGS...]" >&2; exit 2; }
    start_monitor
    if "$@"; then
        kill -0 "$mon_pid"
    else
        status=$?
        if [[ ${KV_AGENT_CASE:-0} == 1 ]]; then
            echo "Case exit $status. Final MON state:" >&2
            monitor dump | jq -c '{epoch,flags,osds:[.osds[]|{osd,up,in}]}' >&2 || true
        fi
        exit "$status"
    fi
fi
