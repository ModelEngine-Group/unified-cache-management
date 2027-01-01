// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cstring>
#include "buffer/host_wire.h"
#include "buffer/kv_codec.h"
#include "buffer/kv_protocol.h"
#include "test_check.h"

using namespace kvclient;
using namespace kvclient::hostwire;

namespace {

constexpr std::uint16_t kCid = 0xe293;
constexpr std::uintptr_t kReply = 0x1122334455667788ULL;
constexpr std::uint32_t kRkey = 0x87654321;

void Header(std::byte* meta, Command command, std::uint16_t count)
{
    Write(meta, kConnection, ConnectionId{33});
    Write(meta, kQp, QpId{4});
    Write(meta, kCommand, static_cast<std::uint8_t>(command));
    Write(meta, kCount, count);
}

void CheckBatch()
{
    SGEBuffer slot{};
    ResolvedIo ios[2]{};
    const ResolvedIo* refs[] = {&ios[0], &ios[1]};
    SubBatch batch{};
    batch.io = {refs, 2};
    batch.realIoNum = 2;
    batch.kvns = 0x10203040;
    ios[0].key.back() = std::byte{0x97};
    ios[1].key[0] = std::byte{0x41};
    ios[0].offset = 0x11223344;
    // Device memory is encoded as the caller supplied address. CPU RoCE submits
    // this address directly after the provider registers the HBM region.
    ios[0].buffer.region.memoryType = kv::MemoryType::DEVICE;
    ios[0].buffer.region.deviceId = 0;
    ios[0].buffer.region.addr = 0x1122334487654321ULL;
    ios[0].buffer.region.size = 0xffffff;
    ios[1].buffer.region.addr = 0x55;
    ios[1].buffer.region.size = 1;
    std::uint32_t keys[] = {0xabcdef01, 0x12345678};
    for (auto cmd : {Command::Store, Command::Load}) {
        std::memset(slot.payload, 0xee, sizeof(slot.payload));
        batch.request.command = cmd;
        REQUIRE(Encode(batch, kReply,
                       {
                           kCid, kRkey, {keys, 2}
        },
                       slot) == StatusCode::OK);
        REQUIRE(Cid(slot) == kCid && SqeSize(slot) == 136);
        // Little-endian SQE words, including all reserved fields and both split rkeys.
        const std::uint32_t expected[] = {cmd == Command::Store ? 0xe2936045U : 0xe2936046U,
                                          0x10203040,
                                          0,
                                          0x55667788,
                                          0x11223344,
                                          0x87654321,
                                          0,
                                          0,
                                          72,
                                          0x01000000,
                                          2,
                                          0,
                                          0,
                                          0,
                                          0,
                                          0,
                                          0x11223344,
                                          0,
                                          0x97000000,
                                          0,
                                          0,
                                          0x87654321,
                                          0x11223344,
                                          0x01ffffff,
                                          0x40abcdef,
                                          0,
                                          0x41,
                                          0,
                                          0,
                                          0,
                                          0x55,
                                          0,
                                          0x78000001,
                                          0x40123456};
        static_assert(sizeof(expected) == 136);
        for (std::size_t i = 0; i < SqeSize(slot); ++i) {
            REQUIRE(slot.payload[i] == static_cast<std::byte>(expected[i / 4] >> (8 * (i % 4))));
        }
    }
    auto reject = [&](Range<std::uint32_t> rkeys) {
        REQUIRE(Encode(batch, kReply, {kCid, kRkey, rkeys}, slot) == StatusCode::INVALID_ARGUMENT);
    };
    reject({keys, 1});
    reject({nullptr, 2});
    for (auto length : {0ULL, 0x1000000ULL, 0x100000001ULL}) {
        ios[1].buffer.region.size = length;
        reject({keys, 2});
    }
    ios[1].buffer.region.size = 1;
    ios[1].buffer.region.addr = 0;
    reject({keys, 2});
    batch.realIoNum = 111;
    std::uint32_t oversized[111]{};
    reject({oversized, 111});
}

void CheckKeyCommands()
{
    SGEBuffer slot{};
    ResolvedIo ios[256]{};
    const ResolvedIo* refs[256]{};
    SubBatch batch{};
    batch.io = {refs, 256};
    auto encode = [&](Command cmd, std::uint16_t n, bool allowZero = false) {
        batch.request.command = cmd;
        batch.realIoNum = n;
        return Encode(batch, kReply, {kCid, kRkey, {}, allowZero}, slot);
    };
    refs[0] = &ios[0];
    REQUIRE(encode(Command::Exist, 1) == StatusCode::INVALID_ARGUMENT);
    REQUIRE(encode(Command::Exist, 1, true) == StatusCode::OK);
    REQUIRE(encode(Command::Exist, 1) == StatusCode::INVALID_ARGUMENT);
    BinaryKey keys[256]{};
    auto checkKeys = [&](std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto* entry = slot.payload + 64 + i * kv::kKeyEntrySizeBytes;
            REQUIRE(!std::memcmp(entry, keys[i].data(), keys[i].size()));
            for (std::size_t j = keys[i].size(); j < kv::kKeyEntrySizeBytes; ++j) {
                REQUIRE(entry[j] == std::byte{});
            }
        }
    };
    for (std::size_t i = 0; i < 256; ++i) {
        keys[i][0] = static_cast<std::byte>(i);
        keys[i].back() = std::byte{0xf0};
        ios[i].key = keys[i];
        refs[i] = &ios[i];
    }
    std::memset(slot.payload, 0xee, sizeof(slot.payload));
    REQUIRE(encode(Command::Exist, 256) == StatusCode::OK);
    REQUIRE(SqeSize(slot) == 4160 && slot.payload[0] == std::byte{0x0c});
    REQUIRE(slot.payload[41] == std::byte{1} && slot.payload[42] == std::byte{1});
    checkKeys(256);
    REQUIRE(encode(Command::Exist, 257) == StatusCode::INVALID_ARGUMENT);
    std::memset(slot.payload, 0xee, sizeof(slot.payload));
    REQUIRE(encode(Command::Delete, 254) == StatusCode::OK);
    REQUIRE(SqeSize(slot) == 4128 && slot.payload[0] == std::byte{8});
    REQUIRE(slot.payload[40] == std::byte{254} && slot.payload[42] == std::byte{});
    checkKeys(254);
    REQUIRE(encode(Command::Delete, 255) == StatusCode::INVALID_ARGUMENT);
    REQUIRE(encode(Command::KeepAlive, 1) == StatusCode::OK);
    REQUIRE(SqeSize(slot) == 64 && slot.payload[0] == std::byte{0xf4});
    REQUIRE(slot.payload[1] == std::byte{0x20} && slot.payload[12] == std::byte{0x88});
    REQUIRE(slot.payload[20] == std::byte{0x21});
    for (std::size_t i = 24; i < 64; ++i) { REQUIRE(slot.payload[i] == std::byte{}); }
    REQUIRE(Encode(batch, 0, {kCid, kRkey, {}}, slot) == StatusCode::INVALID_ARGUMENT);
    REQUIRE(Encode(batch, kReply, {kCid, 0, {}}, slot) == StatusCode::INVALID_ARGUMENT);
    REQUIRE(Encode(batch, kReply, {0, kRkey, {}}, slot) == StatusCode::INVALID_ARGUMENT);
    std::uint32_t unused{};
    REQUIRE(Encode(batch, kReply,
                   {
                       kCid, kRkey, {&unused, 1}
    },
                   slot) == StatusCode::INVALID_ARGUMENT);
    REQUIRE(encode(Command::KeepAlive, 2) == StatusCode::INVALID_ARGUMENT);
    REQUIRE(encode(Command::Load, 0) == StatusCode::INVALID_ARGUMENT);
    REQUIRE(encode(Command::GetCustomInfo, 1) == StatusCode::UNSUPPORTED);
}

void CqeStatus(std::byte* data, unsigned code)
{
    data[12] = std::byte{0x93};
    data[13] = std::byte{0xe2};
    data[14] = static_cast<std::byte>((code << 1) | 1);  // Include phase.
    data[15] = static_cast<std::byte>(code >> 7);
}

void CheckWriteback()
{
    IoResult results[256]{};
    for (auto cmd : {Command::Load, Command::Store}) {
        alignas(8) WriteRsp out{};
        Header(out.meta, cmd, 110);
        auto* cqe = Reply(out);
        CqeStatus(cqe, 0x732);
        cqe[16] = std::byte{0x10};
        cqe[17] = std::byte{0x32};
        cqe[18] = std::byte{0xf4};
        cqe[70] = std::byte{0x40};
        PublishReply(out);
        const auto before = out;
        REQUIRE(Decode(out, {results, 110}) == StatusCode::CQE_CHECK_RESULT_BUFFER);
        REQUIRE(std::memcmp(&out, &before, sizeof(out)) == 0);
        REQUIRE(results[0].code == StatusCode::OK);
        REQUIRE(results[1].code == StatusCode::ENTRY_RETRY_ADVISED);
        REQUIRE(results[2].code == StatusCode::ENTRY_NO_RETRY_ADVISED);
        REQUIRE(results[3].code == StatusCode::ENTRY_KEY_NOT_FOUND);
        REQUIRE(results[4].code == StatusCode::ENTRY_DATA_NOT_EXIST);
        REQUIRE(results[5].code == StatusCode::IO_ERROR);
        REQUIRE(results[109].code == StatusCode::ENTRY_DATA_NOT_EXIST);
    }
    for (auto cmd : {Command::Exist, Command::Delete}) {
        WriteRsp out{};
        Header(out.meta, cmd, 254);
        CqeStatus(Reply(out), 0x732);
        Reply(out)[16] = std::byte{0x80};
        Reply(out)[47] = std::byte{0x20};
        REQUIRE(Decode(out, {results, 254}) == StatusCode::CQE_CHECK_RESULT_BUFFER);
        for (std::size_t i = 0; i < 254; ++i) {
            const bool bit = i == 7 || i == 253;
            if (cmd == Command::Exist) {
                REQUIRE(results[i].exists == bit);
            } else {
                REQUIRE(results[i].code ==
                        (bit ? StatusCode::ENTRY_DELETE_FAILED : StatusCode::OK));
            }
        }
        CqeStatus(Reply(out), 0);
        REQUIRE(Decode(out, {results, 254}) == StatusCode::OK);
        for (std::size_t i = 0; i < 254; ++i) {
            REQUIRE(results[i].code == StatusCode::OK);
            if (cmd == Command::Exist) { REQUIRE(results[i].exists == true); }
        }
    }
    for (auto error : {StatusCode::CQE_RESOURCE_BUSY, StatusCode::CQE_KEY_NOT_EXIST,
                       StatusCode::CQE_IO_TIMEOUT, StatusCode::CQE_INTERNAL_ERROR}) {
        WriteRsp out{};
        Header(out.meta, Command::Store, 1);
        CqeStatus(Reply(out), static_cast<unsigned>(error) & 0x7fffU);
        REQUIRE(Decode(out, {results, 1}) == error && results[0].code == error);
    }
    // KeepAlive carries only the common header, even after a batch on the same thread.
    for (auto status :
         {StatusCode::OK, StatusCode::CQE_RESOURCE_BUSY, StatusCode::CQE_IO_TIMEOUT}) {
        WriteRsp out{};
        Header(out.meta, Command::KeepAlive, 1);
        CqeStatus(Reply(out), static_cast<unsigned>(status) & 0x7fffU);
        REQUIRE(Decode(out, {}) == status);
    }
    WriteRsp invalid{};
    Header(invalid.meta, Command::Load, 111);
    REQUIRE(Decode(invalid, {results, 111}) == StatusCode::IO_ERROR);
    WriteRsp unknown{};
    Header(unknown.meta, Command::Exist, 1);
    CqeStatus(Reply(unknown), 0x7fff);
    REQUIRE(Decode(unknown, {results, 1}) == StatusCode::IO_ERROR);
}

}  // namespace

int main()
{
    CheckBatch();
    CheckKeyCommands();
    CheckWriteback();
}
