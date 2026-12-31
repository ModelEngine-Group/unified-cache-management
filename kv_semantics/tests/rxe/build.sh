#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# SPDX-License-Identifier: MIT
# Build an ephemeral x86-64 Debian/Ubuntu guest without changing host modules.
set -euo pipefail
export LC_ALL=C
umask 077
if [[ $# != 1 ]]; then
    echo "Usage: bash build.sh <configured-cmake-build-dir>" >&2
    exit 2
fi
build=$(realpath "$1")
release=${KERNEL_RELEASE:-$(uname -r)}
kernel_root=${KERNEL_ROOT:-/}
kernel="$kernel_root/boot/vmlinuz-$release"
if [[ ! -r $kernel ]]; then
    echo "Cannot read $kernel. Set KERNEL_ROOT and KERNEL_RELEASE (see README.md)." >&2
    exit 1
fi
drivers=(/usr/lib/x86_64-linux-gnu/libibverbs/librxe-rdmav*.so)
if [[ -n ${RXE_PROVIDER:-} ]]; then
    drivers=("$RXE_PROVIDER")
fi
if [[ ${#drivers[@]} != 1 || ! -f ${drivers[0]} ]]; then
    echo "Install ibverbs-providers or set RXE_PROVIDER to one librxe-rdmav*.so." >&2
    exit 1
fi
cmake --build "$build" --target kvclient_rxe_client kvclient_rxe_appliance
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
root="$work/root"
mkdir -p "$root"/{bin,sbin,dev,sys,proc,run,tmp,modules,lib64,etc/libibverbs.d}
mkdir -p "$root"/{lib/x86_64-linux-gnu,usr/lib/x86_64-linux-gnu/libibverbs}
install -m 755 "$(dirname "$0")/guest-init.sh" "$root/init"
cp -L "$(command -v busybox)" "$root/bin/busybox"
ln -s busybox "$root/bin/sh"
cp -L /lib64/ld-linux-x86-64.so.2 "$root/lib64/"
for tool in ip rdma ibv_devinfo prlimit; do
    cp -L "$(command -v "$tool")" "$root/bin/$tool"
done
cp "$build"/kvclient_rxe_{appliance,client} "$root/bin/"
cp -L "${drivers[0]}" "$root/usr/lib/x86_64-linux-gnu/libibverbs/"
echo 'driver rxe' > "$root/etc/libibverbs.d/rxe.driver"

# Resolve only the dependencies of the guest programs and the dlopen'ed RXE driver.
for binary in "$root"/bin/{ip,rdma,ibv_devinfo,prlimit} "$build"/kvclient_rxe_{appliance,client} "${drivers[0]}"; do
    ldd "$binary" >> "$work/ldd"
done
if grep -F 'not found' "$work/ldd" >&2; then
    exit 1
fi
awk '$2 == "=>" && $3 ~ /^\// { print $3 }' "$work/ldd" | sort -u |
    while read -r library; do
        cp -L "$library" "$root/lib/x86_64-linux-gnu/"
    done

# Preserve dependency order, including the crypto algorithm looked up by older RXE.
modules=(e1000 ib_uverbs rdma_rxe)
probe=(modprobe -d "$kernel_root" -S "$release" --show-depends)
if "${probe[@]}" crc32_generic >/dev/null 2>&1; then
    modules=(crc32_generic "${modules[@]}")
fi
for module in "${modules[@]}"; do
    "${probe[@]}" "$module" >> "$work/dependencies"
done
touch "$root/modules/order"
awk '$1 == "insmod" && !seen[$2]++ { print $2 }' "$work/dependencies" |
    while read -r path; do
        name=${path##*/}
        dest="$root/modules/${name%%.ko*}.ko"
        case "$path" in
            *.ko) cp "$path" "$dest" ;;
            *.ko.zst) zstd -dc "$path" > "$dest" ;;
            *.ko.xz) xz -dc "$path" > "$dest" ;;
            *.ko.gz) gzip -dc "$path" > "$dest" ;;
            *) echo "Unsupported module: $path" >&2; exit 1 ;;
        esac
        echo "/modules/${dest##*/}" >> "$root/modules/order"
    done

(cd "$root" && find . -print0 | cpio --quiet -o --null --format=newc --owner=0:0) > "$work/ramfs"
mkdir -p "$build/rxe"
cp "$kernel" "$build/rxe/vmlinuz"
mv "$work/ramfs" "$build/rxe/ramfs"
echo "Guest ready in $build/rxe"
