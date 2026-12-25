#!/bin/sh
# Commands are confined to the private environment created by run-with-ceph-mon.sh.
set -eu
umask 077
host=$KV_MON_HOST
cd "$(dirname "$CEPH_CONF")"
action=$1
shift
mon() {
    ceph -c "$CEPH_CONF" -m "$host" -k admin.keyring "$@"
}

case "$action" in
    init)
        mkdir mon
        ceph-authtool --create-keyring mon.keyring --gen-key -n mon.
        ceph-authtool --create-keyring admin.keyring --gen-key -n client.admin \
            --cap mon 'allow *' --cap osd 'allow *' --cap mgr 'allow *'
        ceph-authtool mon.keyring --import-keyring admin.keyring
        monmaptool --create --fsid "$1" --addv a "$host" map
        exec ceph-mon -i a -c "$CEPH_CONF" --mkfs --monmap map --keyring mon.keyring
        ;;
    fsid) mon fsid ;;
    down-out)
        mon config set mon mon_osd_down_out_interval "$1"
        actual=$(mon config get mon mon_osd_down_out_interval)
        [ "$actual" = "$1" ] || { echo "Unexpected down-out interval: $actual" >&2; exit 1; }
        ;;
    client) ceph-authtool admin.keyring -n client.admin --print-key ;;
    identity)
        id=$1
        key=$(ceph-authtool --gen-print-key)
        actual=$(printf '{"cephx_secret":"%s"}' "$key" | mon osd new "$2" "$id" -i -)
        [ "$actual" = "$id" ] || exit 1
        mon auth caps "osd.$id" mon 'allow *' osd 'allow *' mgr 'allow profile osd' >/dev/null
        printf '%s' "$key"
        ;;
    out) mon osd out "$1" ;;
    in) mon osd in "$@" ;;
    dump) mon osd dump -f json ;;
    *) exit 2 ;;
esac
