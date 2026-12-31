// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/router.h"
#include "kvclient/view.h"
#include "test_check.h"

using namespace kvclient;

int main()
{
    GlobalView view;
    view.nodeViews[10].nodeId = 10;
    view.kvnsViews[42] = {10};
    Router router;
    REQUIRE(Router::Build(view, 4, router).ok());
    ResolvedKey key{};
    std::vector<NodeId> nodes;
    REQUIRE(router.RouteKeys(42, {&key, 1}, nodes).ok());
    REQUIRE(nodes == std::vector<NodeId>{10});
    REQUIRE(router.RouteKeys(7, {&key, 1}, nodes).code == StatusCode::NOT_FOUND);
}
