// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// The host prepares mapped resources and orders group copies and tail updates on the same
// stream. AIV returns the safe head to the host.

#include <list>
#include "device.h"
#include "kvclient/aiv_roce_provider.h"

namespace kvclient {

struct AivRoceProviderImpl {
    struct Connection;
    struct Stream;
    struct Event;
    std::unordered_map<ConnectionId, std::shared_ptr<Connection>> conns;
    std::vector<std::shared_ptr<Stream>> streams;
    std::shared_ptr<Stream> operatorStream;
    std::list<std::shared_ptr<Event>> pendingEvents;
    std::vector<std::size_t> workerToCore;
    BufferLayout layout;

    // Copy doorbell, QP and MR information into the device region used for this connection.
    Status MapCommunicationResources(Connection&);

    // Queue a sealed group for transfer to its HBM position. Keep the host image valid
    // until the asynchronous copy finishes.
    Status CopyGroupAsync(Stream&, const SealedGroup&);

    // Use the same stream to publish this group ID after the data copy. The source ID must
    // remain stable until copied. Never advance the device tail past a failed group.
    Status CopyTailAfterGroup(Stream&, const SealedGroup&);

    // After queuing the copies, launch on the operator stream if at most one kernel event
    // is outstanding. Track an event for each launch to cover an idle kernel exiting.
    Status LaunchKernelIfNeeded();

    // Remove the completed event from the set of outstanding kernel launches.
    void OnKernelComplete(const Event&);

    // Schedule a device QP error transition for the selected connection and QP.
    Status EnqueueQPError(PathId);

    // Publish a confirmed failure to the original host response slot for WriteRspLooper.
    void WriteFailure(WRGroupId wrGroup, SlotId, StatusCode);
};

}  // namespace kvclient
