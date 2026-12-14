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
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include "proto/kv_protocol.h"

namespace kv {

constexpr std::uint32_t kHccpFixedBits = 0x3;

class HccpKvStoreProtocol : public KvStoreProtocol {
public:
    Status PackSqe(const SqeRequest& req, std::uint32_t* target) override;
};

class HccpKvRetrieveProtocol : public KvRetrieveProtocol {
public:
    Status PackSqe(const SqeRequest& req, std::uint32_t* target) override;
};

class HccpKvBatchStoreProtocol : public KvBatchStoreProtocol {
public:
    Status PackSqe(const SqeRequest& req, std::uint32_t* target) override;
};

class HccpKvBatchRetrieveProtocol : public KvBatchRetrieveProtocol {
public:
    Status PackSqe(const SqeRequest& req, std::uint32_t* target) override;
};

class HccpKvDeleteProtocol : public KvDeleteProtocol {
public:
    Status PackSqe(const SqeRequest& req, std::uint32_t* target) override;
};

class HccpKvExistProtocol : public KvExistProtocol {
public:
    Status PackSqe(const SqeRequest& req, std::uint32_t* target) override;
};

class HccpKvKeepAliveProtocol : public KvKeepAliveProtocol {
public:
    Status PackSqe(const SqeRequest& req, std::uint32_t* target) override;
};

class HccpProtocolManager : public IProtocolManager {
public:
    HccpProtocolManager();
    ~HccpProtocolManager() = default;

    HccpProtocolManager(const HccpProtocolManager&) = delete;
    HccpProtocolManager& operator=(const HccpProtocolManager&) = delete;

    std::size_t GetPackedSize(KvOpcode opcode, const SqeRequest& req) const override;
    Status PackRequest(void* data_ptr, KvOpcode opcode, const SqeRequest& req) override;
    Status UnpackResponse(const void* data_ptr, KvOpcode opcode, std::uint16_t batch_number,
                          KvResponse& out) override;
    Status PollResponseCid(const void* data_ptr, std::uint16_t& cid) const override;

private:
    std::unordered_map<KvOpcode, std::unique_ptr<KvProtocol>> protocols_;

    KvProtocol* GetProtocol(KvOpcode opcode) const;
};

std::unique_ptr<HccpProtocolManager> CreateHccpProtocolManager();

}  // namespace kv