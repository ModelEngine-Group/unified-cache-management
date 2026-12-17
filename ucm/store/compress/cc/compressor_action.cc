// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "compressor_action.h"
#include <algorithm>
#include <chrono>
#include <exception>
#include <pthread.h>
#include <queue>
#include "logger/logger.h"

namespace UC::Compressor {

CompressorAction::~CompressorAction()
{
    // 后续改多线程需要在这销毁线程
}

Status CompressorAction::Setup(const Config& config, HashSet<Detail::TaskHandle>* failures)
{
    backend_ = config.storeBackend;
    failures_ = failures;
    shardSize_ = config.shardSize;
    decompressThreadNum = config.decompressThreadNum;

    switch (config.compressRatio) {
        case 32: ratio = R1; break;
        case 16: ratio = R200; break;
        default: return Status::InvalidParam("Invalid compressRatio({})", config.compressRatio);
    }

    switch (config.dataType) {
        case 0: dataType = DT_BF16; break;
        default: return Status::InvalidParam("Invalid compress dataType({})", config.dataType);
    }

    // init thread pool
    if (!dump_pool_.SetNWorker(std::max<size_t>(1, config.streamNumber / 2))
             .SetWorkerFn([this](auto& ct, auto&) { Execute(ct, true); })
             .Run() ||
        !load_pool_.SetNWorker(std::max<size_t>(1, decompressThreadNum))
             .SetWorkerFn([this](auto& ct, auto&) { Execute(ct, false); })
             .Run()) {
        return Status::Error("Failed to start compressor workers.");
    }

    UC_DEBUG("Compressor Setup OK | load_threads: {}, shard_size: {} B", decompressThreadNum,
             shardSize_);

    threadBuf_ = std::make_unique<uint8_t[]>(shardSize_);
    return Status::OK();
}

void CompressorAction::Push(TaskPtr task, WaiterPtr waiter)
{
    const char* type = (task->type == TransTask::Type::DUMP) ? "DUMP" : "LOAD";
    UC_DEBUG("Task Pushed | id: {}, type: {}, shards: {}", task->id, type, task->desc.size());

    waiter->Set(1);
    if (task->type == TransTask::Type::DUMP) {
        dump_pool_.Push(CompressTask{task, waiter});
    } else if (task->type == TransTask::Type::LOAD) {
        load_pool_.Push(CompressTask{task, waiter});
    }
}

void CompressorAction::Execute(CompressTask& ct, bool dump)
{
    try {
        ct.task->status = dump ? Compress_Dump(ct) : Compress_Load(ct);
    } catch (const std::exception& error) {
        ct.task->status = Status::Error(error.what());
    }
    if (ct.task->status.Failure()) { failures_->Insert(ct.task->id); }
    ct.waiter->Done();
}

Status CompressorAction::Compress_Load(CompressTask& ct)
{
    auto result = backend_->Load(ct.task->desc);
    if (!result) { return result.Error(); }
    const auto status = backend_->Wait(result.Value());
    if (status.Failure() || ratio == R1) { return status; }
    for (const auto& shard : ct.task->desc) {
        const auto error =
            TunstallDecompressBF16Inplace(static_cast<uint8_t*>(shard.addrs[0]), shardSize_ / 2);
        if (error != 0) {
            UC_ERROR("Failed to decompress cache shard({}): {}.", shard.index, error);
            return Status::NotFound();
        }
    }
    return Status::OK();
}

Status CompressorAction::Compress_Dump(CompressTask& ct)
{
    if (ct.task->desc.empty()) { return Status::OK(); }
    if (ratio == R1) {
        auto result = backend_->Dump(std::move(ct.task->desc));
        return result ? backend_->Wait(result.Value()) : result.Error();
    }

    const auto& desc = ct.task->desc;
    MemoryPool buffers(shardSize_ + 4096, desc.size());
    Detail::TaskDesc backendDesc;
    backendDesc.brief = desc.brief;
    backendDesc.memoryType = Detail::TaskDesc::MemoryType::DDR;
    backendDesc.reserve(desc.size());
    for (const auto& shard : desc) {
        auto* compressed = static_cast<uint8_t*>(buffers.allocate());
        auto* input = static_cast<const uint16_t*>(shard.addrs[0]);
        const auto error = TunstallCompressBF16(compressed, input, shardSize_ / 2);
        if (error != 0) {
            UC_ERROR("Failed to compress cache shard({}): {}.", shard.index, error);
            return Status::Error();
        }
        backendDesc.push_back({shard.owner, shard.index, {compressed}, shard.generation});
    }
    auto result = backend_->Dump(std::move(backendDesc));
    return result ? backend_->Wait(result.Value()) : result.Error();
}

}  // namespace UC::Compressor
