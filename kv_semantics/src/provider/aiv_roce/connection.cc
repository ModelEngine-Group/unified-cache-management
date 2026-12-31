// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "aiv_roce_provider_impl.h"
#include "device/in_die.h"
#include "provider/roce_connect.h"

namespace kvclient {
using namespace aiv_roce;

bool AivRoceProviderImpl::Connection::Close() noexcept
{
    for (auto& path : paths) {
        if (path.queue && !path.queue->Close()) { return false; }
        path.queue.reset();
    }
    return Release(MemType::Mirror, states) && Release(MemType::Share, notices);
}

AivRoceProviderImpl::Connection::~Connection() { Close(); }

Status AivRoceProviderImpl::MapCommunicationResources(Connection& c)
{
    const auto n = c.paths.size();
    auto status = Allocate(n * sizeof(QueueState), MemType::Mirror, c.states);
    if (!status.ok()) { return status; }
    status = Allocate(n * sizeof(Notice), MemType::Share, c.notices);
    if (!status.ok()) { return status; }
    auto* initial = ::new (c.states.hostAddr) QueueState[n]{};
    ::new (c.notices.hostAddr) Notice[n]{};
    for (std::size_t i = 0; i < n; ++i) {
        const auto& hardware = c.paths[i].queue->Resources();
        if (!ValidQueue(hardware) || hardware.sqDepth < kWindow || hardware.cqDepth < kWindow ||
            hardware.qpn != c.paths[i].queue->Number()) {
            return Status::Error(StatusCode::UNSUPPORTED, "incompatible device SQ or CQ");
        }
        initial[i].queue = hardware;
        initial[i].notice = reinterpret_cast<uint64_t>(c.notices.deviceAddr) + i * sizeof(Notice);
        initial[i].lkey = ports[c.port].send->lkey;
    }
    if (!CopyToDevice(c.states.deviceAddr, initial, n * sizeof(QueueState))) {
        return {StatusCode::IO_ERROR, {}};
    }
    auto* entry = static_cast<ConnectionEntry*>(directory.hostAddr) + c.id;
    *entry = {reinterpret_cast<uint64_t>(c.states.deviceAddr), static_cast<uint32_t>(n)};
    auto* device = static_cast<ConnectionEntry*>(directory.deviceAddr) + c.id;
    if (!CopyToDevice(device, entry, sizeof(*entry))) { return {StatusCode::IO_ERROR, {}}; }
    c.published = true;
    return Status::OK();
}

bool AivRoceProviderImpl::Unmap(Connection& c) noexcept
{
    if (c.published) {
        // CM retires the ID only after settlement. The last operator may still
        // be advancing its head, so fence it before invalidating the table entry.
        if (!SynchronizeAll()) { return false; }
        auto* entry = static_cast<ConnectionEntry*>(directory.hostAddr) + c.id;
        *entry = {};
        auto* device = static_cast<ConnectionEntry*>(directory.deviceAddr) + c.id;
        if (!CopyToDevice(device, entry, sizeof(*entry))) { return false; }
        c.published = false;
    }
    return c.Close();
}

Status AivRoceProvider::CreateConnection(const ConnectionSpec& spec, NegotiatedPath& out)
{
    auto& s = *impl_;
    std::shared_lock life(s.lifetime);
    if (!s.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    ScopedContext scope(s.context);
    if (!scope) { return {StatusCode::IO_ERROR, {}}; }
    try {
        auto conn = std::make_shared<AivRoceProviderImpl::Connection>();
        // The selected RoCE IP belongs to the NPU. Let the host route the
        // separate TCP control connection without binding a device-only IP.
        auto status = roce::Connect(spec, s.options, s.ports, {}, *conn);
        if (!status.ok()) { return status; }
        auto negotiated = conn->limits;
        std::lock_guard lock(s.control);
        if (!s.conns.emplace(spec.id, conn).second) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        try {
            status = s.MapCommunicationResources(*conn);
        } catch (...) {
            s.conns.erase(spec.id);
            throw;
        }
        if (!status.ok()) {
            s.conns.erase(spec.id);
            return status;
        }
        out = std::move(negotiated);
        return Status::OK();
    } catch (const std::bad_alloc&) {
        return {StatusCode::RESOURCE_BUSY, {}};
    } catch (const std::exception& error) {
        return Status::Error(StatusCode::CONNECTION_ERROR, error.what());
    }
}

Status AivRoceProvider::DeleteConnection(ConnectionId id)
{
    auto& s = *impl_;
    std::shared_lock life(s.lifetime);
    ScopedContext scope(s.context);
    if (!scope) { return {StatusCode::IO_ERROR, {}}; }
    std::shared_ptr<AivRoceProviderImpl::Connection> conn;
    {
        std::lock_guard lock(s.control);
        auto it = s.conns.find(id);
        if (it == s.conns.end()) { return {StatusCode::NOT_FOUND, {}}; }
        conn = it->second;
        if (!s.Unmap(*conn)) { return {StatusCode::RESOURCE_BUSY, {}}; }
        s.conns.erase(it);
    }
    try {
        std::vector<uint8_t> frame;
        std::string error;
        if (roce::EncodeDisconnect(frame).ok()) {
            conn->channel.SendAll(frame.data(), frame.size(), 100, error);
        }
    } catch (const std::bad_alloc&) {
    }
    return Status::OK();
}

std::shared_ptr<const std::atomic<bool>> AivRoceProvider::DrainFlag(PathId id)
{
    auto& s = *impl_;
    std::shared_lock life(s.lifetime);
    std::lock_guard lock(s.control);
    auto it = s.conns.find(id.connId);
    if (it == s.conns.end() || id.qpId >= it->second->paths.size()) { return {}; }
    return it->second->paths[id.qpId].drained;
}

Status AivRoceProvider::RequestQPError(PathId id)
{
    auto& s = *impl_;
    std::shared_lock life(s.lifetime);
    ScopedContext scope(s.context);
    if (!scope) { return {StatusCode::IO_ERROR, {}}; }
    std::lock_guard lock(s.control);
    auto it = s.conns.find(id.connId);
    if (it == s.conns.end() || id.qpId >= it->second->paths.size()) {
        return {StatusCode::NOT_FOUND, {}};
    }
    auto& path = it->second->paths[id.qpId];
    if (!path.queue) { return {StatusCode::NOT_FOUND, {}}; }
    path.draining = true;
    path.notified = true;
    s.wake.notify_one();
    // Already charged commands still enter the SQ. Never use RESET, an empty
    // poll or a software timeout as evidence of completion.
    if (!path.queue->BeginDrain()) {
        return Status::Error(StatusCode::UNSUPPORTED, "device cannot request QP ERR");
    }
    return Status::OK();
}

Status AivRoceProvider::WaitQPEvent(QpEvent& event)
{
    auto& s = *impl_;
    std::shared_lock life(s.lifetime);
    ScopedContext scope(s.context);
    if (!scope) { return {StatusCode::IO_ERROR, {}}; }
    std::unique_lock lock(s.control);
    if (!s.running) { return {StatusCode::NOT_INITIALIZED, {}}; }
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    do {
        if (!s.LaunchKernelIfNeeded()) { return {StatusCode::IO_ERROR, {}}; }
        for (auto& pair : s.conns) {
            auto& c = *pair.second;
            if (!c.published) { continue; }
            auto* notices = static_cast<Notice*>(c.notices.hostAddr);
            for (std::size_t i = 0; i < c.paths.size(); ++i) {
                auto& path = c.paths[i];
                if (path.draining) {
                    // Only the AIV consumes CQEs. CM separately checks all IO credits.
                    const bool pending =
                        __atomic_load_n(&notices[i].outstandingSignals, __ATOMIC_ACQUIRE);
                    path.drained->store(!pending, std::memory_order_release);
                    continue;
                }
                if (path.notified) { continue; }
                auto code = __atomic_load_n(&notices[i].fault, __ATOMIC_ACQUIRE);
                if (!code) { code = path.queue->DeviceEvent(); }
                if (code != kNoEvent) {
                    path.notified = true;
                    event = {
                        {c.id, static_cast<QpId>(i)},
                        code
                    };
                    return Status::OK();
                }
            }
        }
        s.wake.wait_for(lock, std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < until);
    return {StatusCode::TIMEOUT, {}};
}
}  // namespace kvclient
