/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */

#include "hccp_kv_over_roce/hccp_kv_protocol.h"
#include <algorithm>
#include <cstring>
#include <string>

namespace kv {

namespace {

bool HccpIsCacheKeyAllZero(const BinaryKey& key)
{
    return std::all_of(key.begin(), key.end(), [](std::byte b) { return b == std::byte{0}; });
}

Status HccpValidateStore(const KvStoreRequest& r)
{
    if (r.buffer_addr == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "buffer_addr is zero");
    }
    if (r.buffer_length == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "buffer_length is zero");
    }
    if (r.buffer_length % kAlignmentBytes != 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "buffer_length (" + std::to_string(r.buffer_length) + ") must be 512B aligned");
    }
    if (r.buffer_length > 0xFFFFFF) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "buffer_length (" + std::to_string(r.buffer_length) + ") exceeds 24-bit limit");
    }
    if (r.offset % kAlignmentBytes != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "offset (" + std::to_string(r.offset) + ") must be 512B aligned");
    }
    if (r.length == 0) { return Status::Error(StatusCode::INVALID_ARGUMENT, "length is zero"); }
    if (r.length > 0xFFFFFF) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "length (" + std::to_string(r.length) + ") exceeds 24-bit limit");
    }
    if (HccpIsCacheKeyAllZero(r.key)) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "key is all zero");
    }
    if (r.dtype > 0x7) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "dtype (" + std::to_string(r.dtype) + ") exceeds 3-bit limit");
    }
    if (r.dspec > 0x1F) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "dspec (" + std::to_string(r.dspec) + ") exceeds 5-bit limit");
    }
    return Status::OK();
}

Status HccpValidateRetrieve(const KvRetrieveRequest& r)
{
    if (r.buffer_addr == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "buffer_addr is zero");
    }
    if (r.buffer_length == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "buffer_length is zero");
    }
    if (r.buffer_length % kAlignmentBytes != 0) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "buffer_length (" + std::to_string(r.buffer_length) + ") must be 512B aligned");
    }
    if (r.buffer_length > 0xFFFFFF) {
        return Status::Error(
            StatusCode::INVALID_ARGUMENT,
            "buffer_length (" + std::to_string(r.buffer_length) + ") exceeds 24-bit limit");
    }
    if (r.offset % kAlignmentBytes != 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "offset (" + std::to_string(r.offset) + ") must be 512B aligned");
    }
    if (r.length == 0) { return Status::Error(StatusCode::INVALID_ARGUMENT, "length is zero"); }
    if (r.length > 0xFFFFFF) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "length (" + std::to_string(r.length) + ") exceeds 24-bit limit");
    }
    if (HccpIsCacheKeyAllZero(r.key)) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "key is all zero");
    }
    return Status::OK();
}

Status HccpValidateBatchStore(const KvBatchStoreRequest& r)
{
    if (r.batch_number == 0 || r.batch_number > kMaxBatchNumber) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "batch_number out of range");
    }
    if (r.entries.size() != r.batch_number) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "entries size (" + std::to_string(r.entries.size()) +
                                 ") does not match batch_number (" +
                                 std::to_string(r.batch_number) + ")");
    }
    if (r.dtype > 0x7) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "dtype (" + std::to_string(r.dtype) + ") exceeds 3-bit limit");
    }
    if (r.dspec > 0x1F) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "dspec (" + std::to_string(r.dspec) + ") exceeds 5-bit limit");
    }
    for (std::size_t i = 0; i < r.batch_number; ++i) {
        const auto& entry = r.entries[i];
        if (entry.buffer_addr == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] buffer_addr is zero");
        }
        if (entry.length == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] length is zero");
        }
        if (entry.length % kAlignmentBytes != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] length (" +
                                     std::to_string(entry.length) + ") must be 512B aligned");
        }
        if (entry.offset % kAlignmentBytes != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] offset (" +
                                     std::to_string(entry.offset) + ") must be 512B aligned");
        }
        if (entry.length > 0xFFFFFF) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] length (" +
                                     std::to_string(entry.length) + ") exceeds 24-bit limit");
        }
        if (HccpIsCacheKeyAllZero(entry.key)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] key is all zero");
        }
    }
    return Status::OK();
}

Status HccpValidateBatchRetrieve(const KvBatchRetrieveRequest& r)
{
    if (r.batch_number == 0 || r.batch_number > kMaxBatchNumber) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "batch_number out of range");
    }
    if (r.entries.size() != r.batch_number) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "entries size (" + std::to_string(r.entries.size()) +
                                 ") does not match batch_number (" +
                                 std::to_string(r.batch_number) + ")");
    }
    for (std::size_t i = 0; i < r.batch_number; ++i) {
        const auto& entry = r.entries[i];
        if (entry.buffer_addr == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] buffer_addr is zero");
        }
        if (entry.length == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] length is zero");
        }
        if (entry.offset % kAlignmentBytes != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] offset (" +
                                     std::to_string(entry.offset) + ") must be 512B aligned");
        }
        if (entry.length % kAlignmentBytes != 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] length (" +
                                     std::to_string(entry.length) + ") must be 512B aligned");
        }
        if (entry.length > 0xFFFFFF) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] length (" +
                                     std::to_string(entry.length) + ") exceeds 24-bit limit");
        }
        if (HccpIsCacheKeyAllZero(entry.key)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "entry[" + std::to_string(i) + "] key is all zero");
        }
    }
    return Status::OK();
}

Status HccpValidateDelete(const KvDeleteRequest& r)
{
    if (r.batch_number == 0 || r.batch_number > kMaxDeleteBatchNumber) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "batch_number out of range");
    }
    if (r.keys.size() != r.batch_number) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "keys size (" + std::to_string(r.keys.size()) +
                                 ") does not match batch_number (" +
                                 std::to_string(r.batch_number) + ")");
    }
    for (std::size_t i = 0; i < r.batch_number; ++i) {
        const auto& key = r.keys[i];
        if (HccpIsCacheKeyAllZero(key)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "key[" + std::to_string(i) + "] is all zero");
        }
    }
    return Status::OK();
}

Status HccpValidateExist(const KvExistRequest& r)
{
    if (r.batch_number == 0 || r.batch_number > kMaxExistBatchNumber) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "batch_number out of range");
    }
    if (r.keys.size() != r.batch_number) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "keys size (" + std::to_string(r.keys.size()) +
                                 ") does not match batch_number (" +
                                 std::to_string(r.batch_number) + ")");
    }
    for (std::size_t i = 0; i < r.batch_number; ++i) {
        const auto& key = r.keys[i];
        if (HccpIsCacheKeyAllZero(key)) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "key[" + std::to_string(i) + "] is all zero");
        }
    }
    return Status::OK();
}

Status HccpValidateKeepAlive(const KvKeepAliveRequest& r)
{
    (void)r;  // No specific validation for keep-alive request
    return Status::OK();
}

void HccpPackBatchStoreEntry(const KvBatchStoreEntry& entry, std::uint32_t* base)
{
    base[0] = entry.offset;
    std::memcpy(&base[1], entry.key.data(), kCacheKeySizeBytes);
    base[5] = entry.buffer_addr & 0xFFFFFFFFULL;
    base[6] = (entry.buffer_addr >> 32) & 0xFFFFFFFFULL;
    base[7] = ((entry.mr_key & 0xFF) << 24) | (entry.length & 0xFFFFFF);
    base[8] =
        (static_cast<std::uint32_t>(DptrType::Standard) << 24) | ((entry.mr_key >> 8) & 0xFFFFFF);
}

void HccpPackBatchRetrieveEntry(const KvBatchRetrieveEntry& entry, std::uint32_t* base)
{
    base[0] = entry.offset;
    std::memcpy(&base[1], entry.key.data(), kCacheKeySizeBytes);
    base[5] = entry.buffer_addr & 0xFFFFFFFFULL;
    base[6] = (entry.buffer_addr >> 32) & 0xFFFFFFFFULL;
    base[7] = ((entry.mr_key & 0xFF) << 24) | (entry.length & 0xFFFFFF);
    base[8] =
        (static_cast<std::uint32_t>(DptrType::Standard) << 24) | ((entry.mr_key >> 8) & 0xFFFFFF);
}

void HccpPackKeyEntry(const BinaryKey& key, std::uint32_t* base)
{
    std::memset(base, 0, kKeyEntrySizeBytes);
    std::memcpy(base, key.data(), kCacheKeySizeBytes);
}

}  // namespace

Status HccpKvStoreProtocol::PackSqe(const SqeRequest& req, std::uint32_t* target)
{
    auto& r = static_cast<const KvStoreRequest&>(req);
    Status status = HccpValidateStore(r);
    if (!status.ok()) { return status; }

    target[0] = (r.cid << 16) | (kHccpFixedBits << 14) | (r.rflag ? (1U << 13) : 0) |
                static_cast<std::uint32_t>(KvOpcode::Store);
    target[1] = r.kv_ns_id;
    target[2] = ((r.dtype & 0x7) << 13) | ((r.dspec & 0x1F) << 8);
    target[3] = r.response_buffer_addr & 0xFFFFFFFFULL;
    target[4] = (r.response_buffer_addr >> 32) & 0xFFFFFFFFULL;
    target[5] = r.response_mr_key;
    target[6] = r.buffer_addr & 0xFFFFFFFFULL;
    target[7] = (r.buffer_addr >> 32) & 0xFFFFFFFFULL;
    target[8] = ((r.mr_key & 0xFF) << 24) | (r.buffer_length & 0xFFFFFF);
    target[9] =
        (static_cast<std::uint32_t>(DptrType::Standard) << 24) | ((r.mr_key >> 8) & 0xFFFFFF);
    target[10] = r.offset;
    target[11] = (r.lr ? (1U << 31) : 0) | (r.length & 0xFFFFFF);

    std::memset(&target[12], 0, 4 * sizeof(std::uint32_t));
    std::memcpy(&target[12], r.key.data(), kCacheKeySizeBytes);
    return Status::OK();
}

Status HccpKvRetrieveProtocol::PackSqe(const SqeRequest& req, std::uint32_t* target)
{
    auto& r = static_cast<const KvRetrieveRequest&>(req);
    Status status = HccpValidateRetrieve(r);
    if (!status.ok()) { return status; }

    target[0] = (r.cid << 16) | (kHccpFixedBits << 14) | (r.rflag ? (1U << 13) : 0) |
                static_cast<std::uint32_t>(KvOpcode::Retrieve);
    target[1] = r.kv_ns_id;
    target[2] = 0;  // dtype and dspec are not used for retrieve
    target[3] = r.response_buffer_addr & 0xFFFFFFFFULL;
    target[4] = (r.response_buffer_addr >> 32) & 0xFFFFFFFFULL;
    target[5] = r.response_mr_key;
    target[6] = r.buffer_addr & 0xFFFFFFFFULL;
    target[7] = (r.buffer_addr >> 32) & 0xFFFFFFFFULL;
    target[8] = ((r.mr_key & 0xFF) << 24) | (r.buffer_length & 0xFFFFFF);
    target[9] =
        (static_cast<std::uint32_t>(DptrType::Standard) << 24) | ((r.mr_key >> 8) & 0xFFFFFF);
    target[10] = r.offset;
    target[11] = (r.lr ? (1U << 31) : 0) | (r.length & 0xFFFFFF);

    std::memset(&target[12], 0, 4 * sizeof(std::uint32_t));
    std::memcpy(&target[12], r.key.data(), kCacheKeySizeBytes);
    return Status::OK();
}

Status HccpKvBatchStoreProtocol::PackSqe(const SqeRequest& req, std::uint32_t* target)
{
    auto& r = static_cast<const KvBatchStoreRequest&>(req);
    Status status = HccpValidateBatchStore(r);
    if (!status.ok()) { return status; }

    target[0] = (r.cid << 16) | (kHccpFixedBits << 14) | (r.rflag ? (1U << 13) : 0) |
                static_cast<std::uint32_t>(KvOpcode::BatchStore);
    target[1] = r.kv_ns_id;
    target[2] = ((r.dtype & 0x7) << 13) | ((r.dspec & 0x1F) << 8);
    target[3] = r.response_buffer_addr & 0xFFFFFFFFULL;
    target[4] = (r.response_buffer_addr >> 32) & 0xFFFFFFFFULL;
    target[5] = r.response_mr_key;
    target[6] = 0;
    target[7] = 0;
    target[8] = r.batch_number * kBatchEntrySizeBytes;
    target[9] = static_cast<std::uint32_t>(DptrType::Batch) << 24;
    target[10] = r.batch_number;
    if (r.lr) { target[11] |= 1U << 31; }

    for (std::size_t i = 0; i < r.batch_number; ++i) {
        HccpPackBatchStoreEntry(r.entries[i], target + kSqeDwordCount + i * kBatchEntryDwordCount);
    }
    return Status::OK();
}

Status HccpKvBatchRetrieveProtocol::PackSqe(const SqeRequest& req, std::uint32_t* target)
{
    auto& r = static_cast<const KvBatchRetrieveRequest&>(req);
    Status status = HccpValidateBatchRetrieve(r);
    if (!status.ok()) { return status; }

    target[0] = (r.cid << 16) | (kHccpFixedBits << 14) | (r.rflag ? (1U << 13) : 0) |
                static_cast<std::uint32_t>(KvOpcode::BatchRetrieve);
    target[1] = r.kv_ns_id;
    target[2] = 0;
    target[3] = r.response_buffer_addr & 0xFFFFFFFFULL;
    target[4] = (r.response_buffer_addr >> 32) & 0xFFFFFFFFULL;
    target[5] = r.response_mr_key;
    target[6] = 0;
    target[7] = 0;
    target[8] = r.batch_number * kBatchEntrySizeBytes;
    target[9] = static_cast<std::uint32_t>(DptrType::Batch) << 24;
    target[10] = r.batch_number;
    if (r.lr) { target[11] |= 1U << 31; }

    for (std::size_t i = 0; i < r.batch_number; ++i) {
        HccpPackBatchRetrieveEntry(r.entries[i],
                                   target + kSqeDwordCount + i * kBatchEntryDwordCount);
    }
    return Status::OK();
}

Status HccpKvDeleteProtocol::PackSqe(const SqeRequest& req, std::uint32_t* target)
{
    auto& r = static_cast<const KvDeleteRequest&>(req);
    Status status = HccpValidateDelete(r);
    if (!status.ok()) { return status; }

    target[0] = (r.cid << 16) | (kHccpFixedBits << 14) | (r.rflag ? (1U << 13) : 0) |
                static_cast<std::uint32_t>(KvOpcode::Delete);
    target[1] = r.kv_ns_id;
    target[2] = 0;
    target[3] = r.response_buffer_addr & 0xFFFFFFFFULL;
    target[4] = (r.response_buffer_addr >> 32) & 0xFFFFFFFFULL;
    target[5] = r.response_mr_key;
    target[6] = 0;
    target[7] = 0;
    target[8] = r.batch_number * kKeyEntrySizeBytes;
    target[9] = static_cast<std::uint32_t>(DptrType::Batch) << 24;
    target[10] = r.batch_number;

    for (std::size_t i = 0; i < r.batch_number; ++i) {
        HccpPackKeyEntry(r.keys[i], target + kSqeDwordCount + i * kKeyEntryDwordCount);
    }
    return Status::OK();
}

Status HccpKvExistProtocol::PackSqe(const SqeRequest& req, std::uint32_t* target)
{
    auto& r = static_cast<const KvExistRequest&>(req);
    Status status = HccpValidateExist(r);
    if (!status.ok()) { return status; }

    target[0] = (r.cid << 16) | (kHccpFixedBits << 14) | (r.rflag ? (1U << 13) : 0) |
                static_cast<std::uint32_t>(KvOpcode::Exist);
    target[1] = r.kv_ns_id;
    target[2] = 0;
    target[3] = r.response_buffer_addr & 0xFFFFFFFFULL;
    target[4] = (r.response_buffer_addr >> 32) & 0xFFFFFFFFULL;
    target[5] = r.response_mr_key;
    target[6] = 0;
    target[7] = 0;
    target[8] = r.batch_number * kKeyEntrySizeBytes;
    target[9] = static_cast<std::uint32_t>(DptrType::Batch) << 24;
    target[10] = r.batch_number;
    if (r.sc) { target[10] |= (1U << 16); }

    for (std::size_t i = 0; i < r.batch_number; ++i) {
        HccpPackKeyEntry(r.keys[i], target + kSqeDwordCount + i * kKeyEntryDwordCount);
    }
    return Status::OK();
}

Status HccpKvKeepAliveProtocol::PackSqe(const SqeRequest& req, std::uint32_t* target)
{
    auto& r = static_cast<const KvKeepAliveRequest&>(req);
    Status status = HccpValidateKeepAlive(r);
    if (!status.ok()) { return status; }

    target[0] = (r.cid << 16) | (kHccpFixedBits << 14) | (r.rflag ? (1U << 13) : 0) |
                static_cast<std::uint32_t>(KvOpcode::KeepAlive);
    target[1] = 0;
    target[2] = 0;
    target[3] = r.response_buffer_addr & 0xFFFFFFFFULL;
    target[4] = (r.response_buffer_addr >> 32) & 0xFFFFFFFFULL;
    target[5] = r.response_mr_key;
    target[6] = 0;
    target[7] = 0;
    target[8] = 0;
    target[9] = 0;
    target[10] = 0;
    target[11] = 0;
    return Status::OK();
}

HccpProtocolManager::HccpProtocolManager()
{
    protocols_[KvOpcode::Store] = std::make_unique<HccpKvStoreProtocol>();
    protocols_[KvOpcode::Retrieve] = std::make_unique<HccpKvRetrieveProtocol>();
    protocols_[KvOpcode::BatchStore] = std::make_unique<HccpKvBatchStoreProtocol>();
    protocols_[KvOpcode::BatchRetrieve] = std::make_unique<HccpKvBatchRetrieveProtocol>();
    protocols_[KvOpcode::Delete] = std::make_unique<HccpKvDeleteProtocol>();
    protocols_[KvOpcode::Exist] = std::make_unique<HccpKvExistProtocol>();
    protocols_[KvOpcode::KeepAlive] = std::make_unique<HccpKvKeepAliveProtocol>();
}

std::size_t HccpProtocolManager::GetPackedSize(KvOpcode opcode, const SqeRequest& req) const
{
    KvProtocol* proto = GetProtocol(opcode);
    if (!proto) { return 0; }
    return proto->PackedSize(req);
}

Status HccpProtocolManager::PackRequest(void* data_ptr, KvOpcode opcode, const SqeRequest& req)
{
    KvProtocol* proto = GetProtocol(opcode);
    if (!proto) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "unknown opcode in HccpPackRequest");
    }
    return proto->PackSqe(req, static_cast<std::uint32_t*>(data_ptr));
}

Status HccpProtocolManager::UnpackResponse(const void* data_ptr, KvOpcode opcode,
                                           std::uint16_t batch_number, KvResponse& out)
{
    KvProtocol* proto = GetProtocol(opcode);
    if (!proto) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "unknown opcode in HccpUnpackResponse");
    }
    auto* data = static_cast<const std::uint32_t*>(data_ptr);
    return proto->UnpackCqe(data, batch_number, out);
}

Status HccpProtocolManager::PollResponseCid(const void* data_ptr, std::uint16_t& cid) const
{
    auto* data = static_cast<const std::uint32_t*>(data_ptr);
    cid = __atomic_load_n(data + 3, __ATOMIC_ACQUIRE) & 0xFFFF;
    return Status::OK();
}

KvProtocol* HccpProtocolManager::GetProtocol(KvOpcode opcode) const
{
    auto it = protocols_.find(opcode);
    return it != protocols_.end() ? it->second.get() : nullptr;
}

std::unique_ptr<HccpProtocolManager> CreateHccpProtocolManager()
{
    return std::make_unique<HccpProtocolManager>();
}

}  // namespace kv