// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kv_client_instance.h"
#include "config.h"
#ifdef KVCLIENT_ENABLE_AIV_ROCE
#include "kvclient/aiv_roce_provider.h"
#endif
#include "kvclient/cpu_roce_provider.h"
#include "kvclient/fake_provider.h"
#include "logger.h"

namespace kvclient {

KvClientInstance::KvClientInstance(std::unique_ptr<TransportProvider> provider,
                                   std::unique_ptr<LocalViewExchange> exchange)
    : injectedProvider_(provider != nullptr),
      provider_(std::move(provider)),
      connections_(transport_),
      views_(std::move(exchange)),
      scheduler_(connections_, transport_)
{
}

KvClientInstance::~KvClientInstance() { Shutdown(); }

Status KvClientInstance::Init(const kv::KvClientConfig& config)
{
    std::unique_lock guard(lifecycle_, std::try_to_lock);
    if (!guard || state_ != State::Stopped) { return {StatusCode::RESOURCE_BUSY, {}}; }

    RuntimeConfig settings;
    auto status = ParseConfig(config, settings);
    if (!status.ok()) {
        KV_WARN("KVClient configuration rejected (status {})", static_cast<int>(status.code));
        return status;
    }
    bool allocated = false;
    bool initializing = false;
    try {
        if (!injectedProvider_) {
            if (settings.providerType == kv::TransProviderType::FAKE) {
                provider_ = std::make_unique<FakeProvider>();
            } else if (settings.providerType == kv::TransProviderType::CPU_ROCE) {
                provider_ = std::make_unique<CpuRoceProvider>(settings.memoryBackend);
#ifdef KVCLIENT_ENABLE_AIV_ROCE
            } else if (settings.providerType == kv::TransProviderType::AIV_ROCE) {
                provider_.reset(new AivRoceProvider(settings.deviceId));
#endif
            } else {
                return Status::Error(StatusCode::UNSUPPORTED, "unsupported provider.type");
            }
        } else if ((dynamic_cast<FakeProvider*>(provider_.get()) &&
                    settings.providerType != kv::TransProviderType::FAKE) ||
#ifdef KVCLIENT_ENABLE_AIV_ROCE
                   (dynamic_cast<AivRoceProvider*>(provider_.get()) &&
                    settings.providerType != kv::TransProviderType::AIV_ROCE) ||
#endif
                   (dynamic_cast<CpuRoceProvider*>(provider_.get()) &&
                    settings.providerType != kv::TransProviderType::CPU_ROCE)) {
            return Status::Error(StatusCode::UNSUPPORTED,
                                 "injected provider and provider.type disagree");
        }
        status = views_.Init(settings.view);
        if (status.ok()) {
            allocated = true;
            status = buffers_.Init(settings.io, *provider_);
        }
        if (status.ok()) {
            initializing = true;
            status = provider_->Init(settings.io, settings.connection, buffers_.Layout());
        }
        if (status.ok()) { status = connections_.Start(settings.connection, *provider_); }
        if (status.ok()) {
            status = transport_.Start(settings.io, scheduler_, connections_, buffers_, *provider_);
        }
        // An epoch becomes available to TaskLooper only after its Node queues exist.
        if (status.ok()) { status = views_.RegisterViewUpdateListener(transport_); }
        if (status.ok()) { status = views_.RegisterViewUpdateListener(connections_); }
        if (status.ok()) { status = views_.Start(); }
        if (status.ok()) { status = connections_.WaitForInitialPublication(); }
        if (status.ok()) { status = scheduler_.Start(config); }
        if (status.ok()) {
            KV_DEBUG("Starting KVClient with {} and {} send cores",
                     ProviderName(settings.providerType), settings.io.sendCores);
            SetState(State::Running);
            return status;
        }
    } catch (const std::bad_alloc&) {
        status = {StatusCode::RESOURCE_BUSY, {}};
    } catch (...) {
        status = {StatusCode::INTERNAL_ERROR, {}};
    }
    KV_ERROR("KVClient initialization failed for {} (status {})",
             ProviderName(settings.providerType), static_cast<int>(status.code));
    views_.Stop();
    connections_.Quiesce();
    transport_.Stop();
    connections_.Stop();
    if (initializing) { provider_->Shutdown(); }
    if (allocated && !buffers_.Shutdown().ok()) { SetState(State::CleanupPending); }
    return status;
}

Status KvClientInstance::Shutdown()
{
    std::unique_lock guard(lifecycle_, std::try_to_lock);
    if (!guard) { return {StatusCode::RESOURCE_BUSY, {}}; }
    if (state_ == State::CleanupPending) {
        auto status = provider_->Shutdown();
        if (!status.ok()) { return status; }
        status = buffers_.Shutdown();
        if (status.ok()) { SetState(State::Stopped); }
        return status;
    }
    if (state_ == State::Stopped) { return Status::OK(); }
    SetState(State::Stopped);
    // Close registration and drain accepted work with recovery still enabled.
    auto result = scheduler_.Stop();
    if (!result.ok()) {
        SetState(State::Running);
        return result;
    }
    const auto remember = [&](Status s) {
        if (result.ok() && !s.ok()) { result = std::move(s); }
    };
    remember(views_.Stop());
    connections_.Quiesce();
    remember(transport_.Stop());
    remember(connections_.Stop());
    remember(provider_->Shutdown());
    auto freed = buffers_.Shutdown();
    if (!freed.ok()) { SetState(State::CleanupPending); }
    remember(std::move(freed));
    return result;
}

}  // namespace kvclient

namespace kv {

std::unique_ptr<KvClient> CreateKvClient()
{
    return std::make_unique<kvclient::KvClientInstance>(nullptr, nullptr);
}

}  // namespace kv
