// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/send_pipeline.h"

namespace kvclient {

struct SendPipelineImpl {
    std::size_t batchIo;
};

SendPipeline::SendPipeline(WorkerId, const IoLimits& limits, ConnectionManager&, BufferManager&,
                           WriteRspLooper&, TransportProvider&, InflightNodes&)
    : impl_(new SendPipelineImpl{limits.batchIo})
{
}
SendPipeline::~SendPipeline() = default;

bool SendPipeline::HasAvailableConnection(const PathRequest& request) const
{
    return request.node == 10;
}

bool SendPipeline::SelectConnection(const PathRequest& request, Selection& selection)
{
    selection = {};
    return HasAvailableConnection(request);
}

std::size_t SendPipeline::GetBatchLimit(const PathRequest& request, Selection& selection)
{
    selection.batchLimit = HasAvailableConnection(request) ? impl_->batchIo : 0;
    return selection.batchLimit;
}

Status SendPipeline::SubmitBatch(const SubBatch&, const BatchRef&, const Selection&)
{
    // Reject before binding so Worker must complete the failed slices locally.
    return {StatusCode::IO_ERROR, {}};
}

Status SendPipeline::Flush() { return Status::OK(); }

}  // namespace kvclient
