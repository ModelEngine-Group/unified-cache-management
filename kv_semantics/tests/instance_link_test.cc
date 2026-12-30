// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kv_client_instance.h"
#include "stubs/provider.h"
#include "test_check.h"

namespace {
using namespace kvclient;

struct BackendStub final : test::Provider {
    Status Init(const IoLimits&, const ConnectionOptions&, const BufferLayout&) override
    {
        return Status::OK();
    }
    Status Shutdown() override { return Status::OK(); }
};

void CheckForward(const Status& status, const char* method)
{
    REQUIRE(status.code == StatusCode::UNSUPPORTED);
    REQUIRE(status.message == method);
}
}  // namespace

int main()
{
    // Distinct messages catch swapped forwards even though the stubs reject all business IO.
    std::unique_ptr<kv::KvClient> client =
        std::make_unique<KvClientInstance>(std::make_unique<BackendStub>(), nullptr);
    REQUIRE(client->Init({}).ok());
    TaskId id = kv::kInvalidTaskId;
    TaskResult result;
    std::vector<TaskResult> results;
    CheckForward(client->QueryAsync("ns", {}, id), "QueryAsync");
    CheckForward(client->LoadAsync("ns", {}, id), "LoadAsync");
    CheckForward(client->LoadAsyncWithConsistence("ns", {}, id), "LoadAsyncWithConsistence");
    CheckForward(client->StoreAsync("ns", {}, id), "StoreAsync");
    CheckForward(client->DeleteAsync("ns", {}, id), "DeleteAsync");
    REQUIRE(id == kv::kInvalidTaskId && client->Check(id));
    CheckForward(client->Wait(id, 37, result), "Wait");
    CheckForward(client->GetFinished({id}, results), "GetFinished");
    REQUIRE(client->Shutdown().ok());
}
