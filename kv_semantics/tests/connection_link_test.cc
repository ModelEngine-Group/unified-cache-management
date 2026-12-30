// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/transport.h"
#include "stubs/provider.h"
#include "test_check.h"

using namespace kvclient;

int main()
{
    test::Provider provider;
    Transport transport;
    ConnectionManager manager(transport);
    const PathRequest request{10, Command::Load, {}};
    ConnectionSelection selection;
    REQUIRE(manager.Start({}, provider).ok());
    REQUIRE(!manager.SelectConnection(request, selection));
    SnapshotRef snapshot;
    REQUIRE(manager.GetSnapshot(kv::kInvalidEpoch, snapshot).code == StatusCode::NOT_FOUND);
    manager.Quiesce();
    REQUIRE(manager.Stop().ok());
}
