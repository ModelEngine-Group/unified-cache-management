// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <random>
#include "cpu_roce_provider_impl.h"

namespace kvclient {
namespace {

using namespace roce;

Status Exchange(TcpChannel& channel, std::uint32_t timeout, const std::vector<std::uint8_t>& frame,
                std::uint8_t expected, Message& message)
{
    std::string error;
    auto status = channel.SendAll(frame.data(), frame.size(), timeout, error);
    if (!status.ok()) { return status; }
    std::array<std::uint8_t, kWireMaxFrameBytes> reply{};
    status = channel.RecvAll(reply.data(), kWireHeaderBytes, timeout, error);
    if (!status.ok()) { return status; }
    std::uint32_t length{};
    if (!PeekBodyLength(reply.data(), kWireHeaderBytes, length) || length > kWireBodyBytes) {
        return Status::Error(StatusCode::CONNECTION_ERROR, "invalid RoCE control frame size");
    }
    if (length) {
        status = channel.RecvAll(reply.data() + kWireHeaderBytes, length, timeout, error);
        if (!status.ok()) { return status; }
    }
    status = DecodeMessage(reply.data(), kWireHeaderBytes + length, message, error);
    if (!status.ok()) { return status; }
    if (message.cmd != expected) {
        return Status::Error(StatusCode::CONNECTION_ERROR, "unexpected RoCE control message");
    }
    return Status::OK();
}

bool SamePort(const SourceEndpoint& a, const SourceEndpoint& b)
{
    return a.endpoint.ip == b.endpoint.ip && a.endpoint.port == b.endpoint.port &&
           a.endpoint.hcaName == b.endpoint.hcaName && a.endpoint.hcaPort == b.endpoint.hcaPort &&
           a.gidIndex == b.gidIndex;
}

Status Negotiate(const Capabilities& cap, std::size_t mtu, bool admin, std::size_t count,
                 NegotiatedPath& path)
{
    if (count <= std::size_t(admin) || mtu < 256 || mtu > 4096) {
        return Status::Error(StatusCode::CONNECTION_ERROR, "invalid RoCE queue limits");
    }
    path.qpCount = count;
    path.mtuBytes = mtu;
    // Expose the peer's negotiated limits. BufferManager accounts for the encoded
    // size when SendPipeline combines these limits with MTU and available credits.
    auto advertised = [](std::size_t remote) { return remote ? remote : std::size_t{1}; };
    path.maxIo = {
        {Command::Store,     advertised(cap.storeKeyBatch)   },
        {Command::Load,      advertised(cap.retrieveKeyBatch)},
        {Command::Delete,    advertised(cap.deleteKeyBatch)  },
        {Command::Exist,     advertised(cap.existKeyBatch)   },
        {Command::KeepAlive, 1                               }
    };
    return Status::OK();
}

}  // namespace

Status CpuRoceProviderImpl::Connect(const ConnectionSpec& spec, Connection& connection)
{
    auto found = std::find_if(ports.begin(), ports.end(),
                              [&](const Port& p) { return SamePort(spec.source, p.source); });
    if (found == ports.end() || !spec.destination.port || spec.destination.ip.empty() ||
        spec.destination.protocol != kv::Protocol::ROCE ||
        spec.source.endpoint.protocol != kv::Protocol::ROCE) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    connection.port = static_cast<std::size_t>(found - ports.begin());
    connection.node = spec.node;
    connection.id = spec.id;
    auto& channel = connection.channel;
    const auto timeout = static_cast<std::uint32_t>(options.rdmaTimeout.count());
    std::string error;
    auto status = TcpChannel::Connect(spec.source.endpoint.ip, spec.destination.ip,
                                      spec.destination.port, timeout, channel, error);
    if (!status.ok()) { return status; }
    std::vector<std::uint8_t> frame;
    // Keep the existing CPU wire default for KATO. CM schedules the configured
    // probes independently and no remote timeout unit is assumed here.
    CapabilityRequest request;
    status = EncodeCapabilityRequest(request, frame);
    if (!status.ok()) { return status; }
    Message message;
    status = Exchange(channel, timeout, frame, kWireCmdCapability, message);
    if (!status.ok()) { return status; }
    const auto cap = message.capabilities;
    if (!message.capabilityReply || cap.majorVersion != kWireCapabilityMajorVersion ||
        cap.keyLength != kv::kCacheKeySizeBytes) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "peer key length does not match the KVClient SDK");
    }
    const bool admin = spec.target == Target::M900 && options.adminQp;
    auto requested = options.dataQps + admin;
    if (cap.queueNum) { requested = std::min<std::size_t>(requested, cap.queueNum); }
    if (requested <= std::size_t(admin) || requested > kMaxQpPerLink) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    QpInfo local;
    found->device->Describe(local);
    local.totalQpNum = static_cast<std::uint8_t>(requested);
    local.startPsn = std::random_device{}() & 0xffffffU;
    connection.paths.resize(requested);
    for (std::size_t i = 0; i < requested; ++i) {
        auto& qp = connection.paths[i].queue;
        status = found->device->CreateQueue(qp);
        if (!status.ok()) { return status; }
        local.qpn[i] = qp->Number();
    }
    status = EncodeConnectRequest(kWireCmdConnectRequest, local, frame);
    if (!status.ok()) { return status; }
    status = Exchange(channel, timeout, frame, kWireCmdConnectResponse, message);
    if (!status.ok()) { return status; }
    const auto& peer = message.qp;
    const auto count = std::min<std::size_t>(requested, peer.totalQpNum);
    const auto mtu = MtuBytesFromCode(peer.mtu ? std::min(local.mtu, peer.mtu) : local.mtu);
    status = Negotiate(cap, mtu, admin, count, connection.limits);
    if (!status.ok()) { return status; }
    connection.maxTransfer = cap.bsrMdts;
    connection.paths.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (!peer.qpn[i] || peer.qpn[i] > 0xffffffU || peer.startPsn > 0xffffffU ||
            std::find(peer.qpn, peer.qpn + i, peer.qpn[i]) != peer.qpn + i) {
            return Status::Error(StatusCode::CONNECTION_ERROR, "invalid RoCE peer QP");
        }
        auto& path = connection.paths[i];
        status = path.queue->Connect(local, peer, i);
        if (!status.ok()) { return status; }
    }
    status = EncodeConnectDone(frame);
    if (!status.ok()) { return status; }
    return channel.SendAll(frame.data(), frame.size(), timeout, error);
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
