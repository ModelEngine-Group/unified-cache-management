# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# SPDX-License-Identifier: MIT
"""Boot two diskless RXE guests on a private point-to-point Ethernet link."""

import argparse
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import trace_check


def launch(log, role, link, size, recover):
    mac = "20" if role == "peer" else "10"
    args = [
        "qemu-system-x86_64",
        "-accel",
        "tcg",
        "-cpu",
        "max",
        "-m",
        "768",
        "-smp",
        "2",
        "-vga",
        "none",
        "-display",
        "none",
        "-serial",
        "stdio",
        "-monitor",
        "none",
        "-no-reboot",
        "-netdev",
        f"socket,id=lan,fd={link.fileno()}",
        "-device",
        f"e1000,netdev=lan,mac=52:54:00:44:44:{mac},romfile=",
        "-kernel",
        "../vmlinuz",
        "-initrd",
        "../ramfs",
        "-append",
        "console=ttyS0 panic=-1 random.trust_cpu=on loglevel=4 "
        f"rxerole={role} valbytes={size} rxerecover={int(recover)}",
    ]
    if role == "peer":
        args.extend(["-object", "filter-dump,id=trace,netdev=lan,file=rxe.pcap"])
    with (log / f"{role}.log").open("wb") as serial:
        return subprocess.Popen(
            args,
            cwd=log,
            pass_fds=(link.fileno(),),
            stdin=subprocess.DEVNULL,
            stdout=serial,
            stderr=subprocess.STDOUT,
        )


def run(log, size, recover):
    processes = []
    left, right = socket.socketpair()
    try:
        with left, right:
            peer = launch(log, "peer", left, size, recover)
            processes.append(peer)
            # Probing the TCP port would consume a real handshake.
            deadline = time.monotonic() + 60
            while b"READY 192.0.2.20 18001" not in (log / "peer.log").read_bytes():
                if peer.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("appliance did not become ready")
                time.sleep(0.1)
            client = launch(log, "client", right, size, recover)
            processes.append(client)
        if client.wait(timeout=100) or peer.wait(timeout=20):
            raise RuntimeError("QEMU failed")
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait()

    replies = 135 if recover else 136
    expected = {
        "peer": f"commands=136 replies={replies} stores=4 loads=6 deletes=4 queries=524 "
        f"probes=0 rdma_reads=4 rdma_writes={6 + 2 * replies}",
        "client": "RXE client PASS",
    }
    for role, marker in expected.items():
        lines = (log / f"{role}.log").read_text(errors="replace").splitlines()
        if "RXE_RESULT=0" not in lines or not any(s.startswith(marker) for s in lines):
            raise RuntimeError(f"{role} failed or unexpected result")
        if role == "peer":
            sessions = sum(line.startswith("CONNECTED ") for line in lines)
            if sessions != 1 + int(recover):
                raise RuntimeError("unexpected connection count")
        print(marker)
    trace_check.check(log / "rxe.pcap", size, recover)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="CMake build directory")
    parser.add_argument("--bytes", type=int, default=8195, help="bytes per value")
    parser.add_argument(
        "--recover", action="store_true", help="withhold the Store response"
    )
    args = parser.parse_args()
    if not 1 <= args.bytes <= 1048560:
        parser.error("--bytes must be between 1 and 1048560")
    image = args.build.resolve() / "rxe"
    if not all((image / name).is_file() for name in ("vmlinuz", "ramfs")):
        parser.error("missing guest image, run build.sh first")
    log = Path(tempfile.mkdtemp(prefix="run-", dir=image))
    print(f"RXE logs and capture: {log}", flush=True)
    try:
        run(log, args.bytes, args.recover)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        for path in sorted(log.glob("*.log")):
            print(
                path.name,
                *path.read_text(errors="replace").splitlines()[-12:],
                sep="\n",
            )
        sys.exit(f"RXE failed: {error}")


if __name__ == "__main__":
    main()
