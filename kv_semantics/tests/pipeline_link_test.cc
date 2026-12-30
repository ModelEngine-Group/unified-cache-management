// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/buffer_manager.h"
#include "kvclient/send_pipeline.h"
#include "kvclient/transport.h"
#include "stubs/provider.h"
#include "transport/inflight_nodes.h"
#include "transport/write_rsp_looper.h"

using namespace kvclient;

namespace {

struct RejectSend : test::Provider {
    unsigned sends{};
    SealedGroup last;

    Status AsyncSend(const SealedGroup& group, const MemAddr&, const MemAddr&) noexcept override
    {
        ++sends;
        last = group;
        return {StatusCode::IO_ERROR, {}};
    }
};

}  // namespace

int main()
{
    RejectSend provider;
    IoLimits limits;
    limits.batchIo = 2;
    limits.maxInflightWqe = 1;
    Transport transport;
    ConnectionManager cm(transport);
    BufferManager buffers;
    InflightNodes nodes{};
    nodes.partitions.resize(1);
    bool seal{};
    if (!nodes.Allocate(10, 0, false, seal).ok()) { return 1; }
    WriteRspLooper responses(cm, buffers, nodes, provider);
    if (!buffers.Init(limits, provider).ok() || !responses.Start(1).ok()) { return 1; }
    SendPipeline pipeline(0, limits, cm, buffers, responses, provider, nodes);

    ResolvedIo data[2]{};
    const ResolvedIo* const io[] = {&data[0], &data[1]};
    SubBatch batch{};
    batch.request = {10, Command::Load, std::nullopt};
    batch.io = {io, 2};
    batch.realIoNum = 2;
    SendPipeline::Selection path;
    if (pipeline.HasAvailableConnection({11, Command::Load, std::nullopt}) ||
        !pipeline.SelectConnection(batch.request, path) ||
        pipeline.GetBatchLimit(batch.request, path) != 2) {
        return 2;
    }
    if (pipeline.SubmitBatch(batch, {}, path).code != StatusCode::INVALID_ARGUMENT ||
        provider.sends) {
        return 3;
    }

    // The only slot exhausts WQE credit. Even on immediate send failure the scanner
    // still owns both the binding and the credits, so Worker cannot complete this locally.
    auto context = std::make_shared<SubBatchContext>();
    context->results.resize(2);
    if (pipeline.SubmitBatch(batch, context, path).code != StatusCode::IO_ERROR) { return 4; }
    if (!context->response || context->completed || provider.last.SlotCount() != 1 ||
        context->response->wrGroupId != provider.last.ResponseGroupId()) {
        return 5;
    }
    if (!pipeline.Flush().ok() || provider.sends != 1) { return 6; }
    std::weak_ptr<SubBatchContext> bound = context;
    context.reset();
    if (bound.expired()) { return 7; }
    if (!cm.ReleaseQPInflight({7, 2}, 2).ok() || !nodes.ReduceNodeWQE(10, 1).ok()) { return 8; }
    if (!responses.Stop().ok() || !bound.expired()) { return 9; }
    return 0;
}
