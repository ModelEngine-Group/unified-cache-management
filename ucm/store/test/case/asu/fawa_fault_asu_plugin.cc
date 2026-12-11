// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#define MakeAsuStore MakeUnusedAsuStore
#include "asu_store.cc"
#undef MakeAsuStore
#include "fake_shared_client.h"

extern "C" UCM_ASU_SHARED_EXPORT UC::StoreV1* MakeAsuStore()
{
    auto store = std::make_unique<UC::AsuStore::AsuStore>();
    store->SetClientFactory([](const UC::AsuStore::Config& config) {
        auto state = std::make_shared<UC::AsuStore::test::FakeSharedState>();
        if (config.clientId == "fawa-failed-init") {
            state->initStatus = UC::AsuStore::test::Failure("injected init failure");
        } else {
            state->failAfterFirstRegion = config.clientId == "fawa-partial-register";
            state->failUnregister = true;
        }
        return UC::AsuStore::test::MakeFakeSharedClient(state);
    });
    return store.release();
}
