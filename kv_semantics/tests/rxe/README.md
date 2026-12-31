# Soft-RoCE client and appliance on one host

[简体中文](README-zn.md) · [Module tests](../README.md)

Run the [SDK client](../rxe_client.cc) and the [in-memory appliance](../rxe_appliance.cc)
in two diskless QEMU guests on one x86-64 Linux host. Each guest uses Linux RXE,
libibverbs and one RC QP. The appliance shares TCP control message definitions with
the client and decodes the SQEs independently. This setup runs without an RDMA NIC,
KVM or a host RXE device. With two isolated Linux machines, you can instead
[run the two programs directly](../README.md#soft-roce-on-two-hosts).

## Prepare tools and a guest kernel

The commands below target Ubuntu amd64. Use CMake 3.18 or later, a C++17 compiler,
Python 3.8 or later and enough memory for two 768 MiB guests and QEMU.

```sh
sudo apt-get update
sudo apt-get install -y g++ cmake ninja-build python3 qemu-system-x86 busybox-static \
    cpio kmod iproute2 util-linux libibverbs-dev ibverbs-providers ibverbs-utils \
    zstd xz-utils gzip libfmt-dev libspdlog-dev zlib1g-dev
cmake --version
```

The guest kernel needs initramfs, devtmpfs, a serial console, e1000, ib_uverbs and
rdma_rxe. The default setup uses the running kernel's image and matching modules
if the image is readable. The following commands list module dependencies.

```sh
for mod in e1000 ib_uverbs rdma_rxe; do
    modprobe --show-depends "$mod"
done
```

If the image is unreadable or modules are missing, unpack a matching Ubuntu kernel
and module set in a temporary directory. This leaves the host kernel unchanged.
Run the remaining steps in the same shell. You can also set `KERNEL_ROOT` and
`KERNEL_RELEASE` to use an existing kernel tree.

```bash
export KERNEL_ROOT="$(mktemp -d)"
export KERNEL_RELEASE="$(LC_ALL=C apt-cache depends linux-image-generic |
    sed -nE 's/.*Depends: linux-image-([0-9][^ ]*-generic)$/\1/p' | head -n 1)"
(
    set -eu
    test -n "$KERNEL_RELEASE"
    cd "$KERNEL_ROOT"
    apt download "linux-image-$KERNEL_RELEASE" "linux-modules-$KERNEL_RELEASE" \
        "linux-modules-extra-$KERNEL_RELEASE"
    for package in ./*.deb; do dpkg-deb -x "$package" .; done
    depmod -b "$KERNEL_ROOT" "$KERNEL_RELEASE"
    modprobe -d "$KERNEL_ROOT" -S "$KERNEL_RELEASE" --show-depends rdma_rxe
)
```

## Build and package the guests

Start from `kv_semantics/`. These commands use a standalone `kv_semantics` build.

```bash
src=.
build=build/kvclient-roce
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_UNIT_TESTS=ON -DKVCLIENT_MODULE=all -DKVCLIENT_ENABLE_CPU_ROCE=ON
bash "$src/tests/rxe/build.sh" "$build"
```

[build.sh](build.sh) compiles the two executables, packages their shared libraries
(including `libkv_client.so` and `libkv_metrics.so`), the RXE driver, kernel modules and
[guest startup script](guest-init.sh) into `$build/rxe/ramfs`, and copies the kernel
to `$build/rxe/vmlinuz`. If the system provider directory contains multiple
`librxe-rdmav*.so` files, set `RXE_PROVIDER` to the one matching libibverbs.
**Rebuild the image after changing C++ files, the kernel or the guest startup script.**
The default CTest suite leaves the guests stopped.

## Run and repeat

```bash
python3 -B "$src/tests/rxe/run.py" "$build"
# Exercise small values, an unaligned tail spanning several MTUs, and larger values.
for n in 64 8195 65536; do
    python3 -B "$src/tests/rxe/run.py" "$build" --bytes "$n" || break
done
```

[run.py](run.py) accepts 1 to 1,048,560 bytes per value and defaults to 8,195 bytes.
Every run starts fresh guests. The client starts when the appliance is ready.
QEMU uses TCG and a private socket pair connecting only the two virtual NICs.
The client uses `192.0.2.10` and the appliance uses `192.0.2.20`. The guests create
RXE devices, wait for ACTIVE ports and select the GID for each local IPv4 address.
The host needs no bridge, listening TCP port or loaded RDMA modules. The test
writes fixed keys in the `rxe-test` namespace.

For values above 65,536 bytes the guests set the Ethernet MTU to 9,000 bytes.
Smaller cases keep the default MTU to exercise segmentation. Larger e1000
descriptor rings reduce drops during bursts of replies.

### Drop a response after storing the data

```sh
python3 -B "$src/tests/rxe/run.py" "$build" --recover --bytes 8195
```

The appliance reads all four values using RDMA READ, stores them, and withholds
the first Store response. The client must report a connection error for each
entry after the response timeout. The appliance retains the data and accepts a
second handshake on a new QP. The client reuses its original memory registrations
to verify the Store with Query and Load, without replaying the Store. Across both
connections expect 136 commands, 135 responses, four READs and 276 WRITEs. The
checker validates the command IDs (CIDs) and the bytes read back after reconnection.
This scenario injects one lost response. Physical link failures and in-flight DMA
visibility still need hardware tests.

### Inspect a saved capture

The script prints a fresh `$build/rxe/run-*` directory containing `peer.log`,
`client.log` and `rxe.pcap`. Replace the example directory with that of the run
and pass its value size to the checker.

```sh
python3 -B "$src/tests/rxe/trace_check.py" --bytes 8195 "$build/rxe/run-EXAMPLE/rxe.pcap"
```

For a recovery run also pass `--recover` to `trace_check.py`.

## Interpret the results

Exit status zero from the runner means both guests and the capture checks passed.
A normal run has the following expected results.

| Source | Expected result |
| --- | --- |
| Client | `RXE client PASS` after checking four 8-byte keys in 16-byte protocol slots, a 16-byte remote offset, reads, partial hits, unchanged miss buffers, deletion, SQ wraparound and MR deregistration |
| Appliance | `commands=136 replies=136`, four RDMA READs and 278 RDMA WRITEs |
| Capture | 136 SENDs carrying SQEs with `rflag` set. Store issues four READs and Load issues six data WRITEs. The appliance writes each response body and then publishes the CID with a separate four-byte WRITE to DWORD3. |

The [capture checker](trace_check.py) uses the Python standard library. It expects
classic little-endian Ethernet PCAP, one QP per connection and the request order
of this test. It deduplicates by direction, QP, opcode and PSN, reassembles
segments, and checks SQEs, remote addresses, rkeys, lengths, data, entry results
and CIDs. Frame counts vary with segmentation and retransmission. The 278 WRITEs
consist of six data transfers, 136 response bodies and 136 DWORD3 publications.

If `READY` is missing, check the appliance log for module, port or GID issues.
For failures after connection establishment, compare both logs with the capture
from the same run. Keep images, logs and captures in the build directory.

This test covers serial traffic on a single connection and software interoperability.
The appliance discards the data on exit. Verify DMA visibility, in-flight work
during disconnects and performance on the target hardware.
