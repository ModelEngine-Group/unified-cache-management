// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include "cpu_roce_provider_impl.h"
#include "provider/roce_connect.h"

namespace kvclient {
using namespace roce;

Status CpuRoceProviderImpl::Connect(const ConnectionSpec& spec, Connection& connection)
{
    return roce::Connect(spec, options, ports, spec.source.endpoint.ip, connection);
}

std::shared_ptr<CpuRoceProviderImpl::Connection> CpuRoceProviderImpl::Find(ConnectionId id)
{
    std::lock_guard guard(registry);
    auto it = conns.find(id);
    return it == conns.end() ? nullptr : it->second;
}

Status CpuRoceProvider::CreateConnection(const ConnectionSpec& spec, NegotiatedPath& out)
{
    auto& state = *impl_;
    std::shared_lock guard(state.lifetime);
    if (!state.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    try {
        if (state.Find(spec.id)) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        auto connection = std::make_shared<CpuRoceProviderImpl::Connection>();
        auto status = state.Connect(spec, *connection);
        if (!status.ok()) { return status; }
        auto negotiated = connection->limits;
        std::lock_guard lock(state.registry);
        auto& worker = state.workers.at(spec.node % state.workers.size());
        worker.reserve(worker.size() + 1);
        if (!state.conns.emplace(spec.id, connection).second) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        worker.push_back(std::move(connection));
        out = std::move(negotiated);
        return Status::OK();
    } catch (const std::bad_alloc&) {
        return {StatusCode::RESOURCE_BUSY, {}};
    } catch (const std::exception& error) {
        return Status::Error(StatusCode::CONNECTION_ERROR, error.what());
    }
}

Status CpuRoceProvider::DeleteConnection(ConnectionId id)
{
    auto& state = *impl_;
    std::shared_lock guard(state.lifetime);
    const auto connection = state.Find(id);
    if (!connection) { return {StatusCode::NOT_FOUND, {}}; }
    std::lock_guard lock(connection->lock);
    for (auto& path : connection->paths) {
        if (!state.Close(path)) { return {StatusCode::RESOURCE_BUSY, {}}; }
    }
    {
        std::lock_guard table(state.registry);
        auto it = state.conns.find(id);
        if (it == state.conns.end() || it->second != connection) {
            return {StatusCode::NOT_FOUND, {}};
        }
        auto& worker = state.workers[connection->node % state.workers.size()];
        worker.erase(std::remove(worker.begin(), worker.end(), connection), worker.end());
        state.conns.erase(it);
    }
    // FIN is best effort. A dead peer cannot prevent local resource reclamation.
    try {
        std::vector<std::uint8_t> frame;
        std::string error;
        if (EncodeDisconnect(frame).ok()) {
            connection->channel.SendAll(frame.data(), frame.size(), 100, error);
        }
    } catch (const std::bad_alloc&) {
    }
    connection->channel.Close();
    return Status::OK();
}

}  // namespace kvclient
