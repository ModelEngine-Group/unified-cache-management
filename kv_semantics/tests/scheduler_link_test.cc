// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "key_resolver.h"
#include "kvclient/router.h"
#include "kvclient/scheduler.h"
#include "kvclient/transport.h"
#include "test_check.h"

using namespace kvclient;

int main()
{
    Transport transport;
    ConnectionManager connections(transport);
    Scheduler scheduler(connections, transport);

    auto snapshot = std::make_shared<Snapshot>();
    snapshot->globalEpoch = 41;
    snapshot->view.nodeViews[10].nodeId = 10;
    snapshot->view.kvnsViews[kv::HashNamespace("demo")] = {10};
    REQUIRE(Router::Build(snapshot->view, 1, snapshot->router).ok());
    REQUIRE(connections.NotifyViewUpdate(snapshot).ok());
    REQUIRE(scheduler.Start({}).ok());
    TaskId id{};
    REQUIRE(scheduler.QueryAsync("demo", {CacheKey{}}, id).ok());
    TaskResult result;
    // The entire dispatch is refused by Transport. No task may remain visible to Worker.
    REQUIRE(scheduler.Wait(id, 5000, result).code == StatusCode::RESOURCE_BUSY);
    REQUIRE(result.epoch == 41);
    REQUIRE(result.entryStatus.size() == 1);
    REQUIRE(result.entryStatus[0].code == StatusCode::RESOURCE_BUSY);
    REQUIRE(!scheduler.FrontSendTask());
    REQUIRE(scheduler.Stop().ok());
}
