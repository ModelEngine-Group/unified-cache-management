// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <random>
#include "connection_manager_impl.h"

namespace kvclient {
namespace {

bool IsAdminCommand(Command cmd)
{
    return cmd == Command::Exist || cmd == Command::Delete || cmd == Command::GetCustomInfo ||
           cmd == Command::KeepAlive;
}

bool UseAdmin(const Connection& connection, Command command)
{
    const auto& qps = connection.qpHandlers;
    return connection.spec.target == Target::M900 && IsAdminCommand(command) &&
           std::any_of(qps.begin(), qps.end(), [](const auto& q) { return q.isAdminQP; });
}

// Filter by QP class and destination before comparing connection credit. A data
// command cannot use a connection which only has credit on its admin QP.
bool Eligible(const QPHandler& qp, const PathRequest& request, bool admin)
{
    if (!qp.GetAvailableInflight() || admin != qp.isAdminQP) { return false; }
    return !request.keepAliveTarget || admin || qp.id == request.keepAliveTarget->qpId;
}

bool IsActivePrimary(const Connection& connection)
{
    return connection.state == ConnectionState::Active &&
           connection.spec.source.role == SourceRole::Primary;
}

std::size_t AvailableCredit(const Connection& connection, const PathRequest& request)
{
    if (!IsActivePrimary(connection)) { return 0; }
    if (request.keepAliveTarget && request.keepAliveTarget->connId != connection.spec.id) {
        return 0;
    }
    const bool admin = UseAdmin(connection, request.command);
    if (!admin && !request.keepAliveTarget) { return connection.GetAvailableInflight(); }
    // A dedicated admin QP or a directed probe can spend only its own credit.
    for (const auto& qp : connection.qpHandlers) {
        if (Eligible(qp, request, admin)) { return qp.GetAvailableInflight(); }
    }
    return 0;
}

}  // namespace

std::size_t QPHandler::GetAvailableInflight() const
{
    return channelState == ChannelState::Active ? availableInflightIO : 0;
}

Status QPHandler::ConsumeInflightIO(std::size_t ioNum, bool& signaled)
{
    signaled = false;
    if (!ioNum || ioNum > availableInflightIO) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid QP debit");
    }
    // Selection admitted this command before the Node wait. A subsequent error
    // changes future selections only. Signals count commands, not individual IOs.
    availableInflightIO -= ioNum;
    lastSendTime = std::chrono::steady_clock::now();
    if (++unsignalWQENum == 128) {
        signaled = true;
        unsignalWQENum = 0;
    }
    return Status::OK();
}

Status QPHandler::ReleaseInflightIO(std::size_t ioNum)
{
    if (!ioNum || ioNum > capacity - availableInflightIO) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid QP credit return");
    }
    availableInflightIO += ioNum;
    if (channelState == ChannelState::Draining && Drained()) {
        channelState = ChannelState::Failed;
    }
    return Status::OK();
}

bool Connection::NeedReconnect() const
{
    if (state != ConnectionState::Active) { return state == ConnectionState::Failed; }
    // The negotiated admin QP is exclusive. Neither class can take over for the
    // other, while surviving data QPs can still carry all data commands.
    bool dataActive = false;
    for (const auto& qp : qpHandlers) {
        const bool active = qp.channelState == ChannelState::Active;
        if (qp.isAdminQP && !active) { return true; }
        if (!qp.isAdminQP && active) { dataActive = true; }
    }
    return !dataActive;
}

std::size_t Connection::GetAvailableInflight() const
{
    if (state != ConnectionState::Active) { return 0; }
    std::size_t total = 0;
    for (const auto& qp : qpHandlers) {
        if (!qp.isAdminQP) { total += qp.GetAvailableInflight(); }
    }
    return total;
}

bool Connection::SelectQP(ConnectionSelection& visit, const PathRequest& request,
                          std::size_t batchIo, std::size_t& ioLimit, std::size_t& mtuBytes) const
{
    if (!batchIo || visit.connection.get() != this || request.node != spec.node) { return false; }
    const auto limit = negotiation.maxIo.find(request.command);
    if (limit == negotiation.maxIo.end() && request.command != Command::KeepAlive) { return false; }
    const auto disk = limit == negotiation.maxIo.end() ? 1 : limit->second;
    if (!disk || !negotiation.mtuBytes) { return false; }

    // Only inspect live credit for the set captured by SelectConnection. Keep
    // round-robin order even when some QPs are no longer candidates this visit.
    const auto& qps = visit.availableQps;
    const auto pivot = std::lower_bound(qps.begin(), qps.end(), nextQp,
                                        [](const auto* q, auto n) { return q->id < n; });
    const auto start = static_cast<std::size_t>(pivot - qps.begin());
    const QPHandler* chosen = nullptr;
    for (std::size_t i = 0; i < qps.size(); ++i) {
        auto* qp = qps[(start + i) % qps.size()];
        if (qp->availableInflightIO >= batchIo) {
            chosen = qp;
            break;
        }
        if (qp->availableInflightIO &&
            (!chosen || qp->availableInflightIO > chosen->availableInflightIO)) {
            chosen = qp;
        }
    }
    if (!chosen) { return false; }
    if (!chosen->isAdminQP && !request.keepAliveTarget) {
        nextQp = (chosen->id + 1U) % qpHandlers.size();
    }
    visit.id = {spec.id, chosen->id};
    ioLimit = std::min(disk, chosen->availableInflightIO);
    mtuBytes = negotiation.mtuBytes;
    return true;
}

bool ConnectionGroup::HasAvailableConnection() const
{
    return std::any_of(connections.begin(), connections.end(), [](const auto& c) {
        return c->spec.source.role == SourceRole::Primary && c->GetAvailableInflight() > 0;
    });
}

bool ConnectionGroup::HasAvailableConnection(const PathRequest& request) const
{
    return std::any_of(connections.begin(), connections.end(),
                       [&](const auto& c) { return AvailableCredit(*c, request) > 0; });
}

bool ConnectionGroup::SelectConnection(const PathRequest& request, ConnectionSelection& visit) const
{
    visit = {};
    if (connections.empty()) { return false; }
    thread_local std::minstd_rand random(
        static_cast<unsigned>(std::chrono::steady_clock::now().time_since_epoch().count()));
    auto start = std::uniform_int_distribution<std::size_t>(0, connections.size() - 1)(random);
    if (!IsActivePrimary(*connections[start])) {
        // Skipping to the next primary would bias equal-credit ties. Resample uniformly
        // among Active primaries in one pass, without building a temporary list.
        std::size_t active = 0;
        for (std::size_t i = 0; i < connections.size(); ++i) {
            if (!IsActivePrimary(*connections[i])) { continue; }
            ++active;
            if (active == 1 || std::uniform_int_distribution<std::size_t>(1, active)(random) == 1) {
                start = i;
            }
        }
        if (!active) { return false; }
    }
    std::size_t greatest = 0;
    for (std::size_t i = 0; i < connections.size(); ++i) {
        const auto& candidate = connections[(start + i) % connections.size()];
        const auto credit = AvailableCredit(*candidate, request);
        if (credit > greatest) {
            greatest = credit;
            visit.connection = candidate;
        }
    }
    if (!visit.connection) { return false; }
    const bool admin = UseAdmin(*visit.connection, request.command);
    visit.availableQps.reserve(visit.connection->qpHandlers.size());
    for (const auto& qp : visit.connection->qpHandlers) {
        if (Eligible(qp, request, admin)) { visit.availableQps.push_back(&qp); }
    }
    return true;
}

}  // namespace kvclient
