// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kv_client.h"
#include "kvclient/fake_provider.h"
#include "stubs/check_provider.h"

int main()
{
    // This executable links no production source, including the instance factory.
    auto client = kv::CreateKvClient();
    REQUIRE(client && client->Init({}).ok());
    REQUIRE(client->Init({}).code == kv::StatusCode::RESOURCE_BUSY);
    kv::TaskId id = kv::kInvalidTaskId;
    REQUIRE(client->QueryAsync("ns", {}, id).code == kv::StatusCode::UNSUPPORTED);
    REQUIRE(id == kv::kInvalidTaskId);
    REQUIRE(client->Shutdown().ok());
    kvclient::FakeProvider fake;
    kvclient::test::CheckProvider(fake);
    REQUIRE(fake.InjectQPError({}).code == kv::StatusCode::UNSUPPORTED);
    REQUIRE(fake.Stats().commands == 0);
}
