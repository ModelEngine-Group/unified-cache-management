// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/buffer_manager.h"
#include "kvclient/transport.h"
#include "stubs/provider.h"
#include "test_check.h"
#include "transport/inflight_nodes.h"
#include "transport/send_pipeline_impl.h"
#include "transport/write_rsp_looper.h"

using namespace kvclient;

namespace {

constexpr PathId kPath{7, 2};

struct Sender : test::Provider {
    unsigned calls{};

    Status AsyncSend(const SealedGroup& group, const MemAddr&, const MemAddr&) noexcept override
    {
        REQUIRE(group.Worker() == 0 && group.Id() == 0 && group.SlotCount() == 1);
        ++calls;
        return Status::OK();  // Accepted for dispatch only. No completion is generated.
    }
};

struct Fixture {
    Sender sender;
    Transport transport;
    ConnectionManager cm{transport};
    BufferManager buffers;
    InflightNodes nodes{};
    WriteRspLooper responses{cm, buffers, nodes, sender};
    IoLimits limits;
    SendPipeline pipeline{0, limits, cm, buffers, responses, sender, nodes};
    SendPipeline::Selection selection;
    ResolvedIo data[3]{};
    const ResolvedIo* const io[3]{&data[0], &data[1], &data[2]};
    SubBatch batch{};
    BatchRef context = std::make_shared<SubBatchContext>();

    Fixture()
    {
        nodes.partitions.resize(1);
        bool seal{};
        REQUIRE(nodes.Allocate(10, 0, false, seal).ok());
        REQUIRE(buffers.Init(limits, sender).ok());
        REQUIRE(responses.Start(1).ok());
        batch.request = {10, Command::Store, {}};
        batch.realIoNum = 3;
        batch.io = {io, 3};
        context->results.resize(3);
    }

    void Select(std::size_t expected)
    {
        REQUIRE(pipeline.SelectConnection(batch.request, selection));
        REQUIRE(pipeline.GetBatchLimit(batch.request, selection) == expected);
    }
};

void CheckLiveCredit()
{
    Fixture f;
    const auto& request = f.batch.request;
    REQUIRE(f.pipeline.GetBatchLimit(request, f.selection) == 0);
    bool signaled{};
    REQUIRE(f.cm.ConsumeQPInflight(kPath, 14, signaled).ok());
    REQUIRE(f.pipeline.HasAvailableConnection(request));
    REQUIRE(f.pipeline.SelectConnection(request, f.selection));
    // While waiting for Node admission an old IO settles, then the QP starts draining.
    // Existing selections use the new credit, but new selections must fail.
    REQUIRE(f.cm.ReleaseQPInflight(kPath, 1).ok());
    REQUIRE(f.cm.UpdateQPState(kPath, ChannelState::Draining).ok());
    REQUIRE(!f.pipeline.HasAvailableConnection(request));
    SendPipeline::Selection next;
    REQUIRE(!f.pipeline.SelectConnection(request, next));
    REQUIRE(f.pipeline.GetBatchLimit(request, f.selection) == 3);
    REQUIRE(f.pipeline.SubmitBatch(f.batch, f.context, f.selection).ok());
    REQUIRE(f.context->response && !f.context->completed && f.sender.calls == 0);
    const auto node = f.nodes.Get(10);
    REQUIRE(node && node->WqeNum() == 1 && node->sgeGroupId == 0);
    REQUIRE(f.pipeline.Flush().ok());
    REQUIRE(node->WqeNum() == 1 && !node->sgeGroupId);
    REQUIRE(f.sender.calls == 1 && !f.context->completed);
    REQUIRE(f.pipeline.Flush().ok());  // The group is empty after the first flush.
    REQUIRE(f.sender.calls == 1);
    REQUIRE(f.cm.ReleaseQPInflight(kPath, 16).ok());
    REQUIRE(!f.nodes.ReduceNodeWQE(10, 2).ok());
    REQUIRE(f.nodes.ReduceNodeWQE(10, 1).ok());
}

void CheckSavedLimit()
{
    Fixture f;
    const auto& request = f.batch.request;
    auto rejected = [&](SendPipeline& pipeline) {
        REQUIRE(pipeline.SubmitBatch(f.batch, f.context, f.selection).code ==
                StatusCode::INVALID_ARGUMENT);
        REQUIRE(!f.context->response && !f.sender.calls);
    };

    REQUIRE(f.pipeline.SelectConnection(request, f.selection));
    rejected(f.pipeline);  // No QP has been chosen yet.
    bool signaled{};
    REQUIRE(f.cm.ConsumeQPInflight(kPath, 14, signaled).ok());
    REQUIRE(f.pipeline.GetBatchLimit(request, f.selection) == 2);
    REQUIRE(f.cm.ReleaseQPInflight(kPath, 14).ok());
    rejected(f.pipeline);  // New credit does not enlarge an already chosen batch.

    REQUIRE(f.pipeline.GetBatchLimit(request, f.selection) == 16);
    REQUIRE(f.cm.ConsumeQPInflight(kPath, 16, signaled).ok());
    REQUIRE(f.pipeline.GetBatchLimit(request, f.selection) == 0);
    REQUIRE(f.cm.ReleaseQPInflight(kPath, 16).ok());
    rejected(f.pipeline);  // A failed selection invalidates the previous limit.

    f.batch.request.command = Command::GetCustomInfo;
    f.Select(1);  // Payload capacity is one IO for this command.
    rejected(f.pipeline);

    f.batch.request.command = Command::Store;
    f.limits.batchIo = 2;
    SendPipeline limited(0, f.limits, f.cm, f.buffers, f.responses, f.sender, f.nodes);
    REQUIRE(limited.SelectConnection(request, f.selection));
    REQUIRE(limited.GetBatchLimit(request, f.selection) == 2);
    rejected(limited);
    REQUIRE(!f.cm.ReleaseQPInflight(kPath, 1).ok());
    REQUIRE(!f.nodes.ReduceNodeWQE(10, 1).ok());
}

void CheckRejections()
{
    Fixture f;
    auto rejected = [&] {
        REQUIRE(f.pipeline.SubmitBatch(f.batch, f.context, f.selection).code ==
                StatusCode::INVALID_ARGUMENT);
    };
    rejected();
    f.Select(16);
    f.batch.realIoNum = 0;
    rejected();
    f.batch.realIoNum = 3;
    f.batch.io = {nullptr, 3};
    rejected();
    f.batch.io = {f.io, 2};
    rejected();
    f.batch.io = {f.io, 3};
    f.context->results.resize(2);
    rejected();
    f.context->results.resize(3);
    f.context->response = SlotKey{};
    rejected();
    f.context->response.reset();

    // A bind failure must propagate before either QP or Node accounting.
    REQUIRE(f.responses.Bind({}, std::make_shared<SubBatchContext>()).ok());
    REQUIRE(f.pipeline.SubmitBatch(f.batch, f.context, f.selection).code ==
            StatusCode::RESOURCE_BUSY);
    REQUIRE(!f.context->response && !f.context->completed);
    REQUIRE(!f.cm.ReleaseQPInflight(kPath, 1).ok());
    REQUIRE(!f.nodes.ReduceNodeWQE(10, 1).ok());
    REQUIRE(f.pipeline.Flush().ok() && !f.sender.calls);
}

void CheckDirectedProbe()
{
    Fixture f;
    f.batch.request = {
        10, Command::KeepAlive, PathId{7, 1}
    };
    REQUIRE(!f.pipeline.SelectConnection(f.batch.request, f.selection));
    f.batch.request.keepAliveTarget = kPath;
    f.Select(1);
    f.batch.io = {};
    auto submit = [&] { return f.pipeline.SubmitBatch(f.batch, {}, f.selection); };
    REQUIRE(submit().code == StatusCode::INVALID_ARGUMENT);
    f.batch.realIoNum = 1;
    f.batch.request.keepAliveTarget.reset();
    REQUIRE(submit().code == StatusCode::INVALID_ARGUMENT);
    f.batch.request.keepAliveTarget = kPath;
    REQUIRE(f.pipeline.SubmitBatch(f.batch, f.context, f.selection).code ==
            StatusCode::INVALID_ARGUMENT);
    REQUIRE(submit().ok() && f.sender.calls == 0);
    // A probe has no business binding. A second command sees the stub's exhausted WQE
    // budget. It must publish the prefix once before trying to open the next group.
    REQUIRE(f.responses.Bind({}, f.context).ok());
    f.Select(1);
    REQUIRE(submit().code == StatusCode::RESOURCE_BUSY);
    REQUIRE(f.sender.calls == 1);
    f.batch.request = {10, Command::Load, {}};
    f.Select(15);
    REQUIRE(f.pipeline.Flush().ok() && f.sender.calls == 1);
}

}  // namespace

int main()
{
    IoLimits limits;
    for (auto capacity : {32, 64, 1024}) {
        limits.sgesPerGroup = capacity;
        REQUIRE(!SendPipelineImpl::IsLastSlot(capacity - 2, limits));
        REQUIRE(SendPipelineImpl::IsLastSlot(capacity - 1, limits));
    }
    CheckLiveCredit();
    CheckSavedLimit();
    CheckRejections();
    CheckDirectedProbe();
}
