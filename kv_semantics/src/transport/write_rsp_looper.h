// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// WriteRspLooper owns the response slot bindings. Scanners settle device responses and provider
// errors in the same slots, then publish batch results for CompletionLooper.

#include <functional>
#include "kvclient/dispatch.h"

namespace kvclient {

class BufferManager;
struct InflightNodes;
struct WriteRspLooperImpl;

class WriteRspLooper final {
public:
    // Transport queues a rejected command on its original Worker after credit return.
    // The receiver must publish a final result even if enqueueing fails.
    using RetryBusy = std::function<void(NodeId, const BatchRef&)>;
    // Borrow the shared Node budget for settlement and the provider for timeout handling.
    WriteRspLooper(ConnectionManager&, BufferManager&, InflightNodes&, TransportProvider&,
                   RetryBusy = {});
    // Release the bindings after scanning stops.
    ~WriteRspLooper();
    // Assign each WRGroup to a single scanner by WRGroupId modulo the scanner count.
    Status Start(std::size_t scanners);
    // Join the scanners before releasing response storage.
    Status Stop();
    // Associate a business command with (wrGroupId, slotId) before submission. KeepAlive needs
    // no batch context.
    Status Bind(SlotKey, const BatchRef&);
    // Wake the scanner assigned to this newly published response group.
    void NotifySend(WRGroupId);

private:
    std::unique_ptr<WriteRspLooperImpl> impl_;
};

}  // namespace kvclient
