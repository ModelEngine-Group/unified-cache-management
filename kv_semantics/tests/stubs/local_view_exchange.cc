// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

// No filesystem or shared memory. Each exchange owns a private copy.
#include <mutex>
#include "view/view_manager_impl.h"

namespace kvclient {

struct LocalViewExchangeImpl {
    std::mutex lock;
    std::optional<SharedView> published;
};

LocalViewExchange::LocalViewExchange() : impl_(std::make_unique<LocalViewExchangeImpl>()) {}
LocalViewExchange::LocalViewExchange(std::string) : LocalViewExchange() {}
LocalViewExchange::~LocalViewExchange() = default;

Status LocalViewExchange::Publish(const SharedView& view)
{
    if (!impl_) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    std::lock_guard guard(impl_->lock);
    impl_->published = view;
    return Status::OK();
}

Status LocalViewExchange::Read(SharedView& out, std::optional<GlobalEpoch> knownEpoch)
{
    if (!impl_) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    std::lock_guard guard(impl_->lock);
    if (!impl_->published) { return {StatusCode::NOT_FOUND, {}}; }
    if (knownEpoch == impl_->published->globalEpoch) {
        out = {*knownEpoch, {}};
    } else {
        out = *impl_->published;
    }
    return Status::OK();
}

// Keep the IO side replaceable when testing the real ViewManager with injected sources.
Status ExportView(const std::string&, const SharedView&) { return {StatusCode::UNSUPPORTED, {}}; }
Status ImportView(const std::string&, SharedView&, std::optional<GlobalEpoch>)
{
    return {StatusCode::UNSUPPORTED, {}};
}
Status DPUViewAdaptor::GetAllView(const NodeEndpoint&, std::optional<std::uint64_t>, SourceView&)
{
    return {StatusCode::UNSUPPORTED, {}};
}
Status ASUViewAdaptor::GetAllView(const NodeEndpoint&, std::optional<std::uint64_t>, SourceView&)
{
    return {StatusCode::UNSUPPORTED, {}};
}

}  // namespace kvclient
