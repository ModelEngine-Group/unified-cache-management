// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <limits>
#include "kvclient/router.h"
#include "kvclient/view.h"
#include "test_check.h"

using namespace kvclient;

int main()
{
    GlobalView view;
    Router router;
    std::vector<NodeId> out;
    REQUIRE(router.RouteKeys(7, {nullptr, 0}, out).code == StatusCode::NOT_INITIALIZED);
    REQUIRE(Router::Build(view, 8, router).code == StatusCode::NOT_FOUND);
    for (NodeId id : {11, 21, 31}) { view.nodeViews[id].nodeId = id; }
    view.kvnsViews[7] = {31, 11, 21, 11};
    view.kvnsViews[9] = {11, 21, 31};
    REQUIRE(Router::Build(view, 8, router).ok());

    // Independent CRC32-IEEE vectors for 8 virtual nodes and a little-endian namespace ID.
    // The last key in KVNS 7 hashes past the final point and wraps around.
    std::array<ResolvedKey, 9> keys{};
    for (std::size_t i = 0; i < keys.size(); ++i) { keys[i].back() = static_cast<std::byte>(i); }
    keys.back().back() = std::byte{149};
    const Range<const ResolvedKey> input{keys.data(), keys.size()};
    const std::vector<NodeId> expected7{11, 31, 21, 11, 31, 31, 31, 31, 31};
    const std::vector<NodeId> expected9{31, 31, 31, 31, 31, 11, 11, 31, 31};
    REQUIRE(router.RouteKeys(7, input, out).ok() && out == expected7);
    REQUIRE(router.RouteKeys(9, input, out).ok() && out == expected9);
    REQUIRE(router.RouteKeys(7, {nullptr, 0}, out).ok() && out.empty());
    REQUIRE(router.RouteKeys(7, {nullptr, 1}, out).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(router.RouteKeys(8, input, out).code == StatusCode::NOT_FOUND);

    // A failed replacement must not disturb the published snapshot's routes.
    REQUIRE(Router::Build(view, 0, router).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(Router::Build(view, std::numeric_limits<std::size_t>::max(), router).code ==
            StatusCode::INVALID_ARGUMENT);
    view.kvnsViews[9].clear();
    REQUIRE(Router::Build(view, 8, router).code == StatusCode::INVALID_ARGUMENT);
    view.kvnsViews[9] = {99};
    REQUIRE(Router::Build(view, 8, router).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(router.RouteKeys(7, input, out).ok() && out == expected7);
    REQUIRE(router.RouteKeys(9, input, out).ok() && out == expected9);

    // A missing membership table cannot replace a valid snapshot.
    view.kvnsViews.clear();
    REQUIRE(Router::Build(view, 8, router).code == StatusCode::INVALID_ARGUMENT);
    REQUIRE(router.RouteKeys(7, input, out).ok() && out == expected7);
    REQUIRE(router.RouteKeys(8, input, out).code == StatusCode::NOT_FOUND);

    // An explicit namespace with ID zero must never match an unrelated ID.
    view.kvnsViews[0] = {11};
    REQUIRE(Router::Build(view, 8, router).ok());
    REQUIRE(router.RouteKeys(0, input, out).ok() && out == std::vector<NodeId>(keys.size(), 11));
    REQUIRE(router.RouteKeys(7, input, out).code == StatusCode::NOT_FOUND);
}
