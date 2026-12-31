// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kv_client_instance.h"
#include "stubs/provider.h"

namespace kvclient {

// Exercise the inline SDK forwards without bringing up a view or starting any loops.
KvClientInstance::KvClientInstance(std::unique_ptr<TransportProvider> provider,
                                   std::unique_ptr<LocalViewExchange> exchange)
    : injectedProvider_(provider != nullptr),
      provider_(provider ? std::move(provider) : std::make_unique<test::Provider>()),
      connections_(transport_),
      views_(std::move(exchange)),
      scheduler_(connections_, transport_)
{
}
KvClientInstance::~KvClientInstance() { Shutdown(); }

Status KvClientInstance::Init(const kv::KvClientConfig& config)
{
    std::lock_guard guard(lifecycle_);
    if (state_ != State::Stopped) { return {StatusCode::RESOURCE_BUSY, {}}; }
    auto status = scheduler_.Start(config);
    if (status.ok()) { SetState(State::Running); }
    return status;
}

Status KvClientInstance::Shutdown()
{
    std::lock_guard guard(lifecycle_);
    if (state_ != State::Running) { return Status::OK(); }
    SetState(State::Stopped);
    return scheduler_.Stop();
}
}  // namespace kvclient

namespace kv {
std::unique_ptr<KvClient> CreateKvClient()
{
    return std::make_unique<kvclient::KvClientInstance>(nullptr, nullptr);
}
}  // namespace kv
