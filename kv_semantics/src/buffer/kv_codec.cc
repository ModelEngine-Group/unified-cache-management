// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kv_codec.h"
#include <array>
#include <cstring>
#include <endian.h>
#include <iterator>
#include <new>
#include <type_traits>
#include "buffer_manager_impl.h"
#include "kv_protocol.h"

namespace kvclient::hostwire {
namespace {

// RDMA starts at the final spare meta byte. Host status and retry budget stay outside DMA.
constexpr std::size_t kWriteOffset = 8;
static_assert(kRetriesLeft < kWriteOffset &&
              kWriteOffset + sizeof(WriteRsp::payload) <= sizeof(WriteRsp));
static_assert(sizeof(WriteRsp) % 4 == 0 && sizeof(WRGroup) % 4 == 0);

const std::byte* Reply(const WriteRsp& slot) noexcept
{
    return reinterpret_cast<const std::byte*>(&slot) + kWriteOffset;
}

// Local per-entry errors in FakeProvider can include SDK codes with no disk equivalent.
constexpr StatusCode kEntryCodes[] = {StatusCode::OK,
                                      StatusCode::ENTRY_KEY_NOT_FOUND,
                                      StatusCode::BUFFER_NOT_REGISTERED,
                                      StatusCode::INVALID_ARGUMENT,
                                      StatusCode::IO_ERROR,
                                      StatusCode::RESOURCE_BUSY,
                                      StatusCode::BUFFER_NOT_SUPPORTED,
                                      StatusCode::ENTRY_RETRY_ADVISED,
                                      StatusCode::ENTRY_NO_RETRY_ADVISED,
                                      StatusCode::ENTRY_DATA_NOT_EXIST,
                                      StatusCode::INTERNAL_ERROR};
constexpr std::size_t kResults = sizeof(std::uint32_t);
static_assert(kResults + (kv::kMaxBatchNumber + 1) / 2 <= sizeof(WriteRsp::payload));

static_assert(sizeof(ResolvedKey) <= kv::kKeyEntrySizeBytes);
static_assert(kv::kSqeHeaderBytes + kv::kMaxBatchNumber * kv::kBatchEntrySizeBytes <=
              sizeof(SGEBuffer::payload));
static_assert(kv::kMaxDeleteBatchNumber <= kv::kMaxExistBatchNumber);
static_assert(kv::kSqeHeaderBytes + kv::kMaxExistBatchNumber * kv::kKeyEntrySizeBytes <=
              sizeof(SGEBuffer::payload));
static_assert(kv::kCqeHeaderBytes + (kv::kMaxBatchNumber + 1) / 2 <= sizeof(WriteRsp::payload));
static_assert(kv::kCqeHeaderBytes + (kv::kMaxExistBatchNumber + 7) / 8 <=
              sizeof(WriteRsp::payload));

// Each Worker reuses its request vectors. Only the packed SQE survives the call.
template <class Request, class Protocol>
StatusCode Pack(const SubBatch& batch, std::uintptr_t address, const CommandResources& keys,
                SGEBuffer& slot)
{
    thread_local Request request;
    request.cid = keys.token;
    request.rflag = true;
    request.response_buffer_addr = address;
    request.response_mr_key = keys.replyRkey;
    if constexpr (!std::is_same_v<Request, kv::KvKeepAliveRequest>) {
        request.kv_ns_id = batch.kvns;
        request.batch_number = static_cast<std::uint16_t>(batch.realIoNum);
        request.allowZeroKeys = keys.allowZeroKeys;
        if constexpr (std::is_same_v<Request, kv::KvExistRequest> ||
                      std::is_same_v<Request, kv::KvDeleteRequest>) {
            if constexpr (std::is_same_v<Request, kv::KvExistRequest>) { request.sc = true; }
            request.keys.resize(batch.realIoNum);
            for (std::size_t i = 0; i < batch.realIoNum; ++i) {
                request.keys[i] = batch.io.data[i]->key;
            }
        } else {
            request.entries.resize(batch.realIoNum);
            for (std::size_t i = 0; i < batch.realIoNum; ++i) {
                auto& entry = request.entries[i];
                const auto& io = *batch.io.data[i];
                if (io.buffer.region.size > 0xffffffU) { return StatusCode::INVALID_ARGUMENT; }
                entry.key = io.key;
                entry.offset = io.offset;
                entry.buffer_addr = io.buffer.region.addr;
                entry.length = static_cast<std::uint32_t>(io.buffer.region.size);
                entry.mr_key = keys.dataRkeys.data[i];
            }
        }
    }
    Protocol protocol;
    const auto bytes = protocol.PackedSize(request);
    if (bytes > sizeof(slot.payload)) { return StatusCode::INVALID_ARGUMENT; }
    std::memset(slot.payload, 0, kv::kSqeHeaderBytes);
    const auto status = protocol.PackSqe(request, reinterpret_cast<std::uint32_t*>(slot.payload));
    if (status.ok()) { Write(slot.meta, kSendBytes, static_cast<std::uint16_t>(bytes)); }
    return status.code;
}

StatusCode CommandStatus(unsigned raw) noexcept
{
    if (!raw) { return StatusCode::OK; }
    const auto code = static_cast<StatusCode>(0x10000U | raw);
    switch (code) {
        case StatusCode::CQE_INVALID_COMMAND_OPCODE:
        case StatusCode::CQE_INVALID_FIELD_IN_COMMAND:
        case StatusCode::CQE_INTERNAL_ERROR:
        case StatusCode::CQE_WRITE_FAULT:
        case StatusCode::CQE_UNRECOVERED_READ_ERROR:
        case StatusCode::CQE_KEY_NOT_EXIST:
        case StatusCode::CQE_OUT_OF_CREATE_SIZE:
        case StatusCode::CQE_IO_TIMEOUT:
        case StatusCode::CQE_KEY_ALREADY_EXISTED:
        case StatusCode::CQE_RESOURCE_BUSY:
        case StatusCode::CQE_CHECK_RESULT_BUFFER: return code;
        default: return StatusCode::IO_ERROR;
    }
}

StatusCode DataStatus(unsigned raw) noexcept
{
    switch (raw) {
        case 0: return StatusCode::OK;
        case 1: return StatusCode::ENTRY_RETRY_ADVISED;
        case 2: return StatusCode::ENTRY_NO_RETRY_ADVISED;
        case 3: return StatusCode::ENTRY_KEY_NOT_FOUND;
        case 4: return StatusCode::ENTRY_DATA_NOT_EXIST;
        default: return StatusCode::IO_ERROR;
    }
}

}  // namespace

std::byte* Reply(WriteRsp& slot) noexcept
{
    return reinterpret_cast<std::byte*>(&slot) + kWriteOffset;
}
bool Received(const WriteRsp& slot, std::uint16_t cid) noexcept
{
    // The peer publishes DWORD 3 (status + CID) last. A submitted CID is never zero.
    auto* marker = reinterpret_cast<const std::uint32_t*>(Reply(slot) + 12);
    return (le32toh(__atomic_load_n(marker, __ATOMIC_ACQUIRE)) & 0xffffU) == cid;
}

std::uint16_t Cid(const SGEBuffer& slot) noexcept
{
    return Read<std::uint32_t>(slot.payload, 0) >> 16;
}
std::size_t SqeSize(const SGEBuffer& slot) noexcept
{
    return kv::kSqeHeaderBytes + Read<std::uint32_t>(slot.payload, 32);
}

std::size_t Limit(Command command, std::size_t mtu) noexcept
{
    const auto capacity = std::min(mtu, sizeof(SGEBuffer::payload));
    if (capacity < kv::kSqeHeaderBytes) { return 0; }
    if (command == Command::KeepAlive || command == Command::GetCustomInfo) { return 1; }
    const auto bytes = capacity - kv::kSqeHeaderBytes;
    if (Data(command)) { return std::min(kv::kMaxBatchNumber, bytes / kv::kBatchEntrySizeBytes); }
    const auto limit =
        command == Command::Exist ? kv::kMaxExistBatchNumber : kv::kMaxDeleteBatchNumber;
    return std::min(limit, bytes / kv::kKeyEntrySizeBytes);
}

void SetEntry(WriteRsp& rsp, std::size_t i, StatusCode status) noexcept
{
    std::size_t code = 0;
    while (code + 1 < std::size(kEntryCodes) && kEntryCodes[code] != status) { ++code; }
    rsp.payload[kResults + i / 2] |= static_cast<std::byte>(code << (4 * (i % 2)));
}
StatusCode Entry(const WriteRsp& rsp, std::size_t i) noexcept
{
    auto code = std::to_integer<unsigned>(rsp.payload[kResults + i / 2]) >> (4 * (i % 2)) & 15U;
    return code < std::size(kEntryCodes) ? kEntryCodes[code] : StatusCode::INTERNAL_ERROR;
}

StatusCode Encode(const SubBatch& batch, std::uintptr_t replyAddress, const CommandResources& keys,
                  SGEBuffer& slot) noexcept
{
    const auto command = batch.request.command;
    const auto count = batch.realIoNum;
    if (!keys.token || !count || count > Limit(command, sizeof(slot.payload)) ||
        (command != Command::KeepAlive && (!batch.io.data || batch.io.size < count)) ||
        (Data(command) ? !keys.dataRkeys.data || keys.dataRkeys.size != count
                       : keys.dataRkeys.size != 0)) {
        return StatusCode::INVALID_ARGUMENT;
    }
    try {
        switch (command) {
            case Command::Store:
                return Pack<kv::KvBatchStoreRequest, kv::KvBatchStoreProtocol>(batch, replyAddress,
                                                                               keys, slot);
            case Command::Load:
                return Pack<kv::KvBatchRetrieveRequest, kv::KvBatchRetrieveProtocol>(
                    batch, replyAddress, keys, slot);
            case Command::Delete:
                return Pack<kv::KvDeleteRequest, kv::KvDeleteProtocol>(batch, replyAddress, keys,
                                                                       slot);
            case Command::Exist:
                return Pack<kv::KvExistRequest, kv::KvExistProtocol>(batch, replyAddress, keys,
                                                                     slot);
            case Command::KeepAlive:
                return Pack<kv::KvKeepAliveRequest, kv::KvKeepAliveProtocol>(batch, replyAddress,
                                                                             keys, slot);
            default: return StatusCode::UNSUPPORTED;
        }
    } catch (const std::bad_alloc&) {
        return StatusCode::RESOURCE_BUSY;
    }
}

StatusCode Decode(const WriteRsp& slot, Range<IoResult> out) noexcept
{
    const auto command = Op(slot.meta);
    const auto count = Read<std::uint16_t>(slot.meta, kCount);
    // The last 4-bit result may require a DWORD read. Never read past the 71-byte reply.
    std::uint32_t raw[(sizeof(slot.payload) + 3) / 4]{};
    std::memcpy(raw, Reply(slot), sizeof(slot.payload));
    StatusCode code = StatusCode::IO_ERROR;
    thread_local kv::KvResponse response;
    try {
        auto unpack = [&](auto protocol, std::size_t limit) {
            return count <= limit && protocol.UnpackCqe(raw, count, response).ok();
        };
        bool ok = false;
        switch (command) {
            case Command::Store:
                ok = unpack(kv::KvBatchStoreProtocol{}, kv::kMaxBatchNumber);
                break;
            case Command::Load:
                ok = unpack(kv::KvBatchRetrieveProtocol{}, kv::kMaxBatchNumber);
                break;
            case Command::Delete:
                ok = unpack(kv::KvDeleteProtocol{}, kv::kMaxDeleteBatchNumber);
                break;
            case Command::Exist:
                ok = unpack(kv::KvExistProtocol{}, kv::kMaxExistBatchNumber);
                break;
            case Command::KeepAlive: ok = unpack(kv::KvKeepAliveProtocol{}, 1); break;
            default: break;
        }
        if (ok) { code = CommandStatus(response.status); }
    } catch (const std::bad_alloc&) {
        code = StatusCode::RESOURCE_BUSY;
    }
    if (command == Command::KeepAlive) { return code; }
    if (!out.data || out.size < count) { return StatusCode::INVALID_ARGUMENT; }
    for (std::size_t i = 0; i < count; ++i) {
        auto& result = out.data[i];
        result = {};
        result.code = code;
        if (code == StatusCode::CQE_CHECK_RESULT_BUFFER) {
            const auto entry = response.result_buffer[i];
            if (Data(command)) {
                result.code = DataStatus(entry);
            } else if (command == Command::Exist) {
                result.code = StatusCode::OK;
                result.exists = entry != 0;
            } else {
                result.code = entry ? StatusCode::ENTRY_DELETE_FAILED : StatusCode::OK;
            }
        } else if (code == StatusCode::OK && command == Command::Exist) {
            result.exists = true;
        }
    }
    return code;
}

}  // namespace kvclient::hostwire

namespace kvclient {

// Keep the protocol-sized rkey scratch local to the slot being encoded.
Status BufferManager::Encode(GroupId id, SlotKey key, const SubBatch& batch, PathId path)
{
    using namespace hostwire;
    auto& b = *impl_;
    if (id >= b.layout.groupCount || key.slotId > b.curAllocSlot[id]) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    auto group = Sending(b.layout, id);
    auto command = batch.request.command;
    auto count = batch.realIoNum;
    if (group.meta[kSealed] != std::byte{1} ||
        Read<WRGroupId>(group.meta, kWrGroup) != key.wrGroupId || !count ||
        count > Limit(command, sizeof(SGEBuffer::payload)) ||
        (command != Command::KeepAlive && (!batch.io.data || batch.io.size < count))) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    auto& slot = group.slots[key.slotId];
    if (slot.meta[kEncoded] != std::byte{}) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    Write(slot.meta, kConnection, path.connId);
    Write(slot.meta, kQp, path.qpId);
    Write(slot.meta, kCommand, static_cast<std::uint8_t>(command));
    if (command != Command::KeepAlive) {
        for (std::size_t i = 0; i < count; ++i) {
            if (!batch.io.data[i]) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        }
    }
    const auto address = Read<std::uintptr_t>(group.meta, kWrAddress) + sizeof(WRGroup) +
                         key.slotId * sizeof(WriteRsp) + kWriteOffset;
    std::array<std::uint32_t, kv::kMaxBatchNumber> dataKeys;
    CommandResources keys{};
    if (Data(command)) { keys.dataRkeys = {dataKeys.data(), count}; }
    auto code = b.provider->AcquireCommandResources(path, key, batch, keys);
    if (code == StatusCode::OK) { code = hostwire::Encode(batch, address, keys, slot); }
    auto& response = Receiving(b.layout, key.wrGroupId).slots[key.slotId];
    std::memcpy(response.meta, slot.meta, kSendBytes);
    Write(response.meta, kCount, static_cast<std::uint16_t>(count));
    response.meta[kRetriesLeft] =
        static_cast<std::byte>(command == Command::KeepAlive ? 0 : batch.retriesLeft);
    // The pair already owns WQE credit. Settle failures in send order after Bind and Seal.
    if (code != StatusCode::OK) { Write(response.payload, 0, code); }
    slot.meta[kEncoded] = code == StatusCode::OK ? std::byte{1} : kRejected;
    return Status::OK();
}

}  // namespace kvclient
