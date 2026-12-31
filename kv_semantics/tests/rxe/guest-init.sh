#!/bin/sh
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# SPDX-License-Identifier: MIT
# PID 1 inside the disposable guest only.
[ "$$" = 1 ] || exit 2
export PATH=/bin:/sbin HOME=/tmp
/bin/busybox --install -s /bin
mount -t devtmpfs devtmpfs /dev
mount -t proc proc /proc
mount -t sysfs sys /sys
mkdir -p /dev/shm
mount -t tmpfs tmpfs /dev/shm
exec </dev/console >/dev/console 2>&1

run_node() {
    prlimit --pid $$ --memlock=unlimited || return 2
    while read -r module; do
        case "$module" in
            */e1000.ko) insmod "$module" RxDescriptors=4096 TxDescriptors=4096 || return 2 ;;
            *) insmod "$module" || return 2 ;;
        esac
    done < /modules/order
    set --
    read -r cmdline < /proc/cmdline
    for arg in $cmdline; do
        case "$arg" in
            valbytes=*) bytes=${arg#valbytes=} ;;
            rxerecover=1) set -- --recover ;;
            rxerole=*) role=${arg#rxerole=} ;;
        esac
    done
    case "$role" in
        peer)   ip4=192.0.2.20; suffix=0214 ;;
        client) ip4=192.0.2.10; suffix=020a ;;
        *) return 2 ;;
    esac
    /bin/ip link set lo up || return 3
    # Keep the ordinary MTU for small and cross-MTU cases. Give large reads
    # enough room for a burst of responses on the emulated receive ring.
    if [ "$bytes" -gt 65536 ]; then
        /bin/ip link set eth0 mtu 9000 || return 3
    fi
    /bin/ip link set eth0 up || return 3
    /bin/ip addr add "$ip4/24" dev eth0 || return 3
    # Creating RXE before carrier is up can leave the RDMA port DOWN.
    for _ in $(seq 1 100); do
        [ "$(cat /sys/class/net/eth0/carrier)" = 1 ] && break
        sleep 0.1
    done
    [ "$(cat /sys/class/net/eth0/carrier)" = 1 ] || return 3
    rdma link add rxe0 type rxe netdev eth0 || return 4
    gid=
    for _ in $(seq 1 100); do
        if rdma link show | grep -q 'state ACTIVE'; then
            for file in /sys/class/infiniband/rxe0/ports/1/gids/*; do
                if [ "$(cat "$file")" = "0000:0000:0000:0000:0000:ffff:c000:$suffix" ]; then
                    gid=${file##*/}
                    break 2
                fi
            done
        fi
        sleep 0.1
    done
    rdma link show
    ibv_devinfo -d rxe0 -v | grep -Ei 'mtu|gid\[|link_layer|state|hca_id'
    [ -n "$gid" ] || { echo "Missing active RXE port or IPv4 GID"; return 4; }
    rdma resource show
    if [ "$role" = peer ]; then
        timeout 130 kvclient_rxe_appliance "$ip4" 18001 rxe0 "$gid" "$@"
    else
        timeout 60 kvclient_rxe_client "$ip4" 192.0.2.20 18001 "$gid" "$bytes" "$@"
    fi
}

run_node
echo "RXE_RESULT=$?"
rdma resource show
poweroff -f
