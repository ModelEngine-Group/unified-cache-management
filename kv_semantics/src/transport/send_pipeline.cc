// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include "inflight_nodes.h"
#include "kvclient/buffer_manager.h"
#include "send_pipeline_impl.h"
#include "write_rsp_looper.h"

namespace kvclient {

SendPipeline::SendPipeline(WorkerId worker, const IoLimits& limits, ConnectionManager& connections,
                           BufferManager& buffers, WriteRspLooper& responses,
                           TransportProvider& provider, InflightNodes& nodes)
    : impl_(new SendPipelineImpl{
          worker, limits, connections, buffers, responses, provider, nodes, {}})
{
}
SendPipeline::~SendPipeline() = default;

bool SendPipeline::HasAvailableConnection(const PathRequest& request) const
{
    return impl_->connections.HasAvailableConnection(request);
}

bool SendPipeline::SelectConnection(const PathRequest& request, Selection& selection)
{
    return impl_->connections.SelectConnection(request, selection);
}

std::size_t SendPipeline::GetBatchLimit(const PathRequest& request, Selection& selection)
{
    const auto batch = impl_->limits.batchIo;
    std::size_t ioLimit{}, mtuBytes{}, payload{};
    if (!impl_->connections.SelectQP(selection, request, batch, ioLimit, mtuBytes) ||
        !impl_->buffers.PayloadLimit(request.command, mtuBytes, payload).ok()) {
        return 0;
    }
    selection.batchLimit = std::min({batch, ioLimit, payload});
    return selection.batchLimit;
}

bool SendPipelineImpl::IsLastSlot(SlotId slot, const IoLimits& limits) noexcept
{
    return static_cast<std::size_t>(slot) + 1 == limits.sgesPerGroup;
}

Status SendPipeline::SubmitBatch(const SubBatch& batch, const BatchRef& context,
                                 const Selection& selection)
{
    const bool probe = batch.request.command == Command::KeepAlive;
    if (!selection.connection || !batch.realIoNum || batch.realIoNum > selection.batchLimit ||
        (probe && (batch.realIoNum != 1 || context || !batch.request.keepAliveTarget)) ||
        (!probe && (!context || context->results.size() != batch.realIoNum || !batch.io.data ||
                    batch.io.size != batch.realIoNum || context->response))) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    return impl_->PrepareCommand(selection.id, batch, context);
}

Status SendPipelineImpl::PrepareCommand(PathId path, const SubBatch& batch, const BatchRef& context)
{
    SlotKey key{};
    Allocation allocation{};
    for (;;) {
        if (!curSGEGroup) {
            GroupId id{};
            auto status = buffers.AllocateSGEGroup(worker, id);
            if (!status.ok()) { return status; }
            curSGEGroup = id;
        }
        allocation = buffers.AllocateSGEBuffer(*curSGEGroup, {&key, 1});
        if (allocation.allocated == 1) { break; }
        if (!nonempty || !allocation.exhaustedWqe ||
            allocation.status.code != StatusCode::RESOURCE_BUSY) {
            return allocation.status.ok() ? Status{StatusCode::INTERNAL_ERROR, {}}
                                          : allocation.status;
        }
        // A different Worker may have claimed the last WQE after our previous slot.
        // Its response must not be required to make our own prefix visible.
        auto status = Flush();
        if (!status.ok() && curSGEGroup) { return status; }
    }

    auto status = buffers.Encode(*curSGEGroup, key, batch, path);
    if (!status.ok()) { return status; }
    if (context) {
        status = responses.Bind(key, context);
        if (!status.ok()) { return status; }
    }
    // This worker is the sole submitter on this Node. The captured selection
    // pins the original QP even if it changed to Draining while admission waited.
    bool signaled = false;
    status = connections.ConsumeQPInflight(path, batch.realIoNum, signaled);
    if (!status.ok()) { return status; }
    if (signaled) { buffers.MarkSignaled(*curSGEGroup, key.slotId); }
    status = inflightNodes.AddNodeWQE(batch.request.node, *curSGEGroup, 1);
    if (!status.ok()) { return status; }
    nonempty = true;
    if (allocation.exhaustedWqe || IsLastSlot(key.slotId, limits)) { return Flush(); }
    return Status::OK();
}

Status SendPipelineImpl::Flush()
{
    if (!nonempty) { return Status::OK(); }
    SealedGroup group;
    auto status = buffers.SealSGEGroup(*curSGEGroup, group);
    if (!status.ok()) { return status; }
    inflightNodes.GroupSealed(worker, *curSGEGroup);
    curSGEGroup.reset();
    nonempty = false;
    const auto& layout = buffers.Layout();
    // Even on immediate submission errors the provider writes the affected
    // response slots. Only the scanner may complete already bound batches.
    status = provider.AsyncSend(group, layout.mirrorAddr, layout.shareAddr);
    responses.NotifySend(group.ResponseGroupId());
    return status;
}

Status SendPipeline::Flush() { return impl_->Flush(); }

}  // namespace kvclient
