/**
 * MIT License
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "kv_client.h"
#include "kv_types.h"

namespace kv {

#ifndef UCM_KV_CLIENT_NIDS

namespace {

// Placeholder used when the NIDS backend is compiled out, so configuration
// selection keeps linking and reports an actionable status at Init.
class UnsupportedKvClient final : public KvClient {
public:
    explicit UnsupportedKvClient(std::string message) : message_(std::move(message)) {}

    Status Init(const KvClientConfig&) override { return Unsupported(); }
    Status Shutdown() override { return Status::OK(); }
    Status QueryAsync(std::string, const std::vector<CacheKey>&, TaskId& taskId, const IoContext&,
                      QueryMode) override
    {
        taskId = kInvalidTaskId;
        return Unsupported();
    }
    Status LoadAsync(std::string, const std::vector<KVBuffer>&, TaskId& taskId,
                     const IoContext&) override
    {
        taskId = kInvalidTaskId;
        return Unsupported();
    }
    Status LoadAsyncWithConsistence(std::string, const std::vector<KVBuffer>&, TaskId& taskId,
                                    const IoContext&) override
    {
        taskId = kInvalidTaskId;
        return Unsupported();
    }
    Status StoreAsync(std::string, const std::vector<KVBuffer>&, TaskId& taskId,
                      const IoContext&) override
    {
        taskId = kInvalidTaskId;
        return Unsupported();
    }
    Status DeleteAsync(std::string, const std::vector<CacheKey>&, TaskId& taskId,
                       const IoContext&) override
    {
        taskId = kInvalidTaskId;
        return Unsupported();
    }
    bool Check(TaskId) override { return true; }
    Status Wait(TaskId, std::uint64_t, TaskResult&) override { return Unsupported(); }
    Status GetFinished(const std::vector<TaskId>&, std::vector<TaskResult>&) override
    {
        return Unsupported();
    }
    Status RegisterRegions(const std::vector<MemoryRegion>&,
                           std::vector<RegisteredMemory>&) override
    {
        return Unsupported();
    }
    Status UnregisterRegions(const std::vector<RegisteredMemory>&) override
    {
        return Unsupported();
    }

private:
    Status Unsupported() const { return Status::Error(StatusCode::UNSUPPORTED, message_); }

    std::string message_;
};

}  // namespace

std::unique_ptr<KvClient> CreateKvClientNids()
{
    return std::make_unique<UnsupportedKvClient>(
        "this kv_client build does not include the NIDS backend (BUILD_KV_CLIENT_NIDS=OFF)");
}

#endif  // UCM_KV_CLIENT_NIDS

std::unique_ptr<KvClient> CreateKvClient(const KvClientConfig& config)
{
    switch (config.backend) {
        case KvClientBackend::NIDS: return CreateKvClientNids();
        case KvClientBackend::ASU_TRANSPORT: break;
        default: break;
    }
    return CreateKvClient();
}

extern "C" std::unique_ptr<KvClient> UcmAsuCreateKvClientNids() { return CreateKvClientNids(); }

}  // namespace kv
