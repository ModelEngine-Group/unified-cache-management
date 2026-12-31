// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#include "transport/write_rsp_looper.h"

namespace kvclient {

struct WriteRspLooperImpl {
    BatchRef bound;
};

WriteRspLooper::WriteRspLooper(ConnectionManager&, BufferManager&, InflightNodes&,
                               TransportProvider&, RetryBusy)
    : impl_(std::make_unique<WriteRspLooperImpl>())
{
}

WriteRspLooper::~WriteRspLooper() = default;

Status WriteRspLooper::Start(std::size_t scanners)
{
    if (!scanners) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    return Status::OK();
}

Status WriteRspLooper::Stop()
{
    impl_->bound.reset();
    return Status::OK();
}

// Match the BufferManager stub's single slot. No scanner settles the binding.
Status WriteRspLooper::Bind(SlotKey key, const BatchRef& batch)
{
    if (!batch || batch->response || key.wrGroupId || key.slotId) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    if (impl_->bound) { return {StatusCode::RESOURCE_BUSY, {}}; }
    batch->response = key;
    impl_->bound = batch;
    return Status::OK();
}

void WriteRspLooper::NotifySend(WRGroupId) {}

}  // namespace kvclient
