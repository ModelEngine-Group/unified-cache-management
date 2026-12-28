#!/usr/bin/env bash
set +x
set -euo pipefail
# shellcheck source=ceph/run-with-ceph-mon.sh
source "$(dirname "$0")/ceph/run-with-ceph-mon.sh"
build=$(realpath "${1:-agent-build}")
export LD_LIBRARY_PATH="$build/lib"
command -v jq >/dev/null || { echo "Missing jq" >&2; exit 1; }
[[ -x "$build/bin/kv-osd-agent-smoke" && -x "$build/bin/kv-osdmap-pull-smoke" &&
   -f "$build/lib/libkv_agent.so" ]] || {
    echo "Run build-kv-agent.sh first" >&2
    exit 1
}

osd_id=2
endpoint=127.20.1.12:6800
start_monitor
echo "Registering osd.$osd_id"
uuid=$(cat /proc/sys/kernel/random/uuid)
key=$(monitor identity "$osd_id" "$uuid")
monitor out "$osd_id"
echo "Starting OSD Agent"
timeout -k 5 60 "$build/bin/kv-osd-agent-smoke" \
    --library "$build/lib/libkv_agent.so" --mon-host "$KV_MON_HOST" \
    --osd-id "$osd_id" --osd-key "$key" --osd-uuid "$uuid" \
    --addrs "$endpoint" --heartbeat-interval 2 --runtime 35 --restart-count 1 \
    --log-dir "${root:?}" >"${root:?}/smoke.out" 2>&1 &
smoke_pid=$!
unset key

pull_map() {
    timeout -k 1 8 "$build/bin/kv-osdmap-pull-smoke" \
        --mon-host "$KV_MON_HOST" --client-name client.admin --client-key "$client_key" \
        --target-addr "$endpoint" --current-epoch "$1" --expect "$2" --wait 5 \
        --log-dir "${root:?}" 2>"$root/pull.err"
}

seen=0
while kill -0 "$smoke_pid" 2>/dev/null; do
    if monitor dump 2>/dev/null | jq -e --argjson id "$osd_id" --arg endpoint "$endpoint" '
        any(.osds[]? | select(.osd == $id and .up == 1);
            any((.public_addr, .public_addrs.addrvec[]?.addr) | strings;
                sub("^v[12]:"; "") | split("/")[0] == $endpoint))
    ' >/dev/null; then
        seen=1
        break
    fi
    sleep 1
done
if (( seen )); then
    client_key=$(monitor client)
    # The MON can report UP before the Agent has consumed the same map.
    for attempt in 1 2 3; do
        echo "Pulling OSDMap from $endpoint (attempt $attempt)"
        if pull_map 0 full >"$root/view" &&
            awk -v id="osd.$osd_id" -v ip="addr=${endpoint%:*}" '
                $1 == id && $2 == "up=1" {
                    for (i=4; i<=NF; i++) if ($i == ip) found=1
                }
                END { exit !found }
            ' "$root/view"; then
            break
        fi
        if (( attempt == 3 )); then
            echo "No full OSDMap with the expected UP endpoint" >&2
            exit 1
        fi
        sleep 1
    done
    epoch=$(awk '/^result: full OSD map epoch / {print $NF}' "$root/view")
    [[ $epoch =~ ^[1-9][0-9]*$ ]] || { echo "Invalid OSDMap epoch" >&2; exit 1; }
    if ! pull_map "$epoch" empty >"$root/empty" ||
        ! grep -Fxq "result: already up to date at epoch $epoch" "$root/empty"; then
        echo "Expected an unchanged OSDMap at epoch $epoch" >&2
        exit 1
    fi
    echo "Verified full and unchanged OSDMap at epoch $epoch"
    unset client_key
fi

rc=0
wait "$smoke_pid" || rc=$?
smoke_pid=
echo "osd.$osd_id endpoint=$endpoint smoke_rc=$rc seen_up=$seen"
(( rc == 0 && seen == 1 ))
