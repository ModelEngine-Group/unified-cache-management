# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# SPDX-License-Identifier: MIT
"""Verify the isolated RXE round trip in classic Ethernet PCAP files."""

import argparse
import socket
import struct
import sys
from collections import Counter

CLIENT = socket.inet_aton("192.0.2.10")
PEER = socket.inet_aton("192.0.2.20")

# RC opcodes. The appliance finishes one RDMA operation before starting another.
SEND = 0x04
WRITE_FIRST, WRITE_MIDDLE, WRITE_LAST, WRITE_ONLY = 0x06, 0x07, 0x08, 0x0A
READ = 0x0C
READ_FIRST, READ_MIDDLE, READ_LAST, READ_ONLY = 0x0D, 0x0E, 0x0F, 0x10
ACK = 0x11

STORE, LOAD, DELETE, EXIST = 0x45, 0x46, 0x08, 0x0C
COMMANDS = [STORE, EXIST, LOAD, DELETE, EXIST, LOAD] + [EXIST] * 128 + [DELETE, EXIST]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def packets(path):
    with open(path, "rb") as capture:
        header = capture.read(24)
        require(
            len(header) == 24
            and header[:4] == bytes.fromhex("d4c3b2a1")
            and header[20:] == bytes.fromhex("01000000"),
            "expected little-endian classic Ethernet PCAP",
        )
        while True:
            record = capture.read(16)
            if not record:
                return
            require(len(record) == 16, "truncated PCAP record header")
            _, _, size, total = struct.unpack("<IIII", record)
            require(14 <= size == total <= 65536, "invalid captured frame length")
            frame = capture.read(size)
            require(len(frame) == size, "truncated Ethernet frame")
            if frame[12:14] != b"\x08\x00":
                continue
            ip = frame[14:]
            require(len(ip) >= 20 and ip[0] >> 4 == 4, "invalid IPv4 header")
            ihl = (ip[0] & 15) * 4
            length = int.from_bytes(ip[2:4], "big")
            require(20 <= ihl <= length <= len(ip), "invalid IPv4 length")
            if ip[9] != 17:
                continue
            require(not (int.from_bytes(ip[6:8], "big") & 0x3FFF), "fragmented UDP")
            udp = ip[ihl:length]
            require(len(udp) >= 8, "truncated UDP header")
            port, length = struct.unpack_from(">HH", udp, 2)
            if port != 4791:
                continue
            require(length == len(udp) and length >= 24, "invalid RoCEv2 length")
            yield ip[12:16], ip[16:20], udp[8:-4]  # Exclude the invariant CRC.


def unique_packets(path, raw, repeated, recover):
    seen = {}
    qp = {}
    for src, dst, bth in packets(path):
        op = bth[0]
        qpn = int.from_bytes(bth[5:8], "big")
        psn = int.from_bytes(bth[9:12], "big")
        raw[op] += 1
        require((src, dst) in ((CLIENT, PEER), (PEER, CLIENT)), "unexpected host")
        pad = (bth[1] >> 4) & 3
        require(len(bth) >= 12 + pad and len(bth) % 4 == 0, "invalid BTH padding")
        payload = bth[12 : len(bth) - pad]
        if recover and op == SEND and payload and payload[0] == EXIST:
            # The first query starts a new RC session. QPN and PSN may be reused.
            qp.clear()
            seen.clear()
            recover = False
        require(qpn and qp.setdefault(dst, qpn) == qpn, "unexpected destination QP")
        index = src, dst, qpn, op, psn
        if index in seen:
            # ACKs can advertise new credits when acknowledging the same PSN.
            require(op == ACK or seen[index] == payload, "conflicting retransmission")
            repeated[op] += 1
            continue
        seen[index] = payload
        if op == ACK:
            continue
        from_client = op in (SEND, READ_FIRST, READ_MIDDLE, READ_LAST, READ_ONLY)
        require((src == CLIENT) == from_client, "unexpected RDMA direction")
        yield op, psn, payload


def take(stream, *allowed):
    item = next(stream, None)
    require(item is not None, "missing RDMA packet")
    op, psn, payload = item
    require(op in allowed, f"unexpected RC opcode {op:#x}, expected {allowed}")
    return op, psn, payload


def transfer(stream, descriptor, read):
    """Check the RETH and reassemble one value, including non-word-aligned tails."""
    if read:
        _, psn, request = take(stream, READ)
        require(len(request) == 16, "bad READ request")
        op, first_psn, data = take(stream, READ_FIRST, READ_ONLY)
        require(first_psn == psn and len(data) >= 4, "bad READ response")
        data = data[4:]  # AETH
        middle, last = READ_MIDDLE, READ_LAST
    else:
        op, psn, request = take(stream, WRITE_FIRST, WRITE_ONLY)
        require(len(request) >= 16, "missing WRITE descriptor")
        data = request[16:]
        middle, last = WRITE_MIDDLE, WRITE_LAST
    actual = struct.unpack_from(">QII", request)
    require(actual == descriptor, f"RETH expected {descriptor}, got {actual}")
    value = bytearray(data)
    size = descriptor[2]
    while op not in (WRITE_ONLY, READ_ONLY, last):
        require(len(value) < size, "overlong segmented value")
        op, seq, data = take(stream, middle, last)
        require(seq == ((psn + 1) & 0xFFFFFF), "missing RDMA segment")
        psn = seq
        if read and op == last:
            require(len(data) >= 4, "missing READ response AETH")
            data = data[4:]
        value.extend(data)
    require(len(value) == size, "RDMA payload length mismatch")
    return value


def check(path, expected, recover=False):
    raw, repeated = Counter(), Counter()
    stream = unique_packets(path, raw, repeated, recover)
    values = {}
    reads = writes = 0
    replies = len(COMMANDS) - int(recover)
    for ordinal, command in enumerate(COMMANDS, 1):
        cid = ordinal - int(recover and ordinal > 1)
        try:
            _, _, sqe = take(stream, SEND)
            count = 2 if command == DELETE else 4
            stride = 36 if command in (STORE, LOAD) else 16
            require(len(sqe) == 64 + count * stride, "bad SQE size")
            require(int.from_bytes(sqe[40:42], "little") == count, "bad entry count")
            for index in range(count):
                pos = 64 + index * stride + (4 if command in (STORE, LOAD) else 0)
                require(
                    sqe[pos + 8 : pos + 16] == bytes(8), "nonzero reserved key bytes"
                )
            dw0 = struct.unpack_from("<I", sqe)[0]
            require(dw0 == ((cid << 16) | 0x6000 | command), "wrong CID/rflag/opcode")
            base, key = struct.unpack_from("<QI", sqe, 12)
            require(base and key and base % 4 == 0, "invalid response descriptor")
            if command in (STORE, LOAD):
                for index in range(count):
                    pos = 64 + index * stride
                    addr, length, high = struct.unpack_from("<QII", sqe, pos + 20)
                    rkey = ((high & 0xFFFFFF) << 8) | (length >> 24)
                    size = length & 0xFFFFFF
                    if expected is None:
                        expected = size
                    require(0 < size == expected, f"expected {expected} B, got {size}")
                    require(addr and rkey != key, "invalid value descriptor")
                    descriptor = addr, rkey, size
                    if command == STORE:
                        values[index] = transfer(stream, descriptor, True)
                        reads += 1
                    elif ordinal == 3 or index % 2 == 0:
                        value = transfer(stream, descriptor, False)
                        require(value == values[index], "value differs from Store")
                        writes += 1

            # Identify both response WRITEs by the SQE address and registration,
            # even when a data value is exactly the size of the body or marker.
            if recover and ordinal == 1:
                continue  # All four data reads completed, both response writes are absent.
            mixed = command in (EXIST, LOAD) and ordinal >= 5
            body = b""
            if mixed:
                body = b"\x30\x30" if command == LOAD else b"\x05"
                if ordinal == len(COMMANDS):
                    body = b"\0"
            reply = transfer(stream, (base, key, 16 + len(body)), False)
            require(reply[12:16] == bytes(4), "premature CID publication")
            require(reply[16:] == body, "bad per-entry results")
            marker = transfer(stream, (base + 12, key, 4), False)
            status = 0x732 if mixed else 0
            require(struct.unpack("<I", marker)[0] == ((status << 17) | cid), "bad DW3")
        except ValueError as error:
            raise ValueError(f"CID {cid}: {error}") from error

    require(next(stream, None) is None, "unexpected extra RDMA traffic")
    require((reads, writes) == (4, 6), "incorrect data operation counts")
    print(
        f"{path} PASS   value={expected} B   {len(COMMANDS)} SEND rflag=1, "
        f"{reads} READ requests, {writes} data WRITEs, "
        f"{replies} response bodies, {replies} matching CID WRITEs"
    )
    for label, counts in (("Raw RoCEv2", raw), ("Repeated", repeated)):
        formatted = {hex(k): v for k, v in sorted(counts.items())}
        print(f"  {label} frames by BTH opcode", formatted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, metavar="N", help="bytes per value")
    parser.add_argument("captures", nargs="+", metavar="capture.pcap")
    parser.add_argument(
        "--recover", action="store_true", help="expect a lost Store reply"
    )
    args = parser.parse_args()
    if args.bytes is not None and args.bytes <= 0:
        parser.error("--bytes must be positive")
    for path in args.captures:
        try:
            check(path, args.bytes, args.recover)
        except (OSError, ValueError) as error:
            sys.exit(f"{path} FAIL: {error}")


if __name__ == "__main__":
    main()
