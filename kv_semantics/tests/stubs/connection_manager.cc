// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

// A single pinned path and one published snapshot, with no Provider calls or threads.
#include "connection/connection_manager_impl.h"

namespace kvclient {
namespace {

constexpr NodeId kNode = 10;
constexpr PathId kPath{7, 2};
constexpr std::size_t kCredit = 16;

bool Matches(PathId path) { return path.connId == kPath.connId && path.qpId == kPath.qpId; }

const std::shared_ptr<Connection>& Path(ConnectionManagerImpl& cm)
{
    return cm.connGroups.at(kNode).connections.front();
}

QPHandler& QP(ConnectionManagerImpl& cm) { return Path(cm)->qpHandlers[kPath.qpId]; }

bool Eligible(const PathRequest& request)
{
    return request.node == kNode && (!request.keepAliveTarget || Matches(*request.keepAliveTarget));
}

}  // namespace

ConnectionManager::ConnectionManager(Transport& transport)
    : impl_(std::make_unique<ConnectionManagerImpl>(transport))
{
    auto connection = std::make_shared<Connection>();
    connection->spec.id = kPath.connId;
    connection->spec.node = kNode;
    connection->state = ConnectionState::Active;
    connection->qpHandlers.resize(kPath.qpId + 1);
    connection->qpHandlers[kPath.qpId] = {kPath.qpId, false, ChannelState::Active, kCredit, kCredit,
                                          0,          {}};
    impl_->connGroups[kNode].connections.push_back(std::move(connection));
}

ConnectionManager::~ConnectionManager() = default;
Status ConnectionManager::Start(const ConnectionOptions&, TransportProvider& provider)
{
    impl_->provider = &provider;
    return Status::OK();
}
void ConnectionManager::Quiesce() noexcept {}

Status ConnectionManager::Stop()
{
    std::lock_guard guard(impl_->lock);
    impl_->provider = nullptr;
    impl_->latest.reset();
    return Status::OK();
}

Status ConnectionManager::NotifyViewUpdate(SnapshotRef candidate)
{
    if (!candidate) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    std::lock_guard guard(impl_->lock);
    impl_->latest = std::move(candidate);
    return Status::OK();
}

Status ConnectionManager::WaitForInitialPublication() const
{
    SnapshotRef first;
    return GetSnapshot(kv::kInvalidEpoch, first);
}

Status ConnectionManager::GetSnapshot(std::uint64_t epoch, SnapshotRef& out) const
{
    std::lock_guard guard(impl_->lock);
    out = impl_->latest;
    if (!out || (epoch != kv::kInvalidEpoch && epoch != out->globalEpoch)) {
        out.reset();
        return {StatusCode::NOT_FOUND, {}};
    }
    return Status::OK();
}

Status ConnectionManager::GetNodeId(ConnectionId id, NodeId& out) const
{
    if (id != kPath.connId) { return {StatusCode::NOT_FOUND, {}}; }
    out = kNode;
    return Status::OK();
}

bool ConnectionManager::HasAvailableConnection(const PathRequest& request) const
{
    std::lock_guard guard(impl_->lock);
    const auto& qp = QP(*impl_);
    return Eligible(request) && qp.channelState == ChannelState::Active && qp.availableInflightIO;
}

bool ConnectionManager::SelectConnection(const PathRequest& request, ConnectionSelection& out)
{
    out = {};
    std::lock_guard guard(impl_->lock);
    const auto& qp = QP(*impl_);
    if (!Eligible(request) || qp.channelState != ChannelState::Active || !qp.availableInflightIO) {
        return false;
    }
    out.connection = Path(*impl_);
    out.availableQps = {&qp};
    return true;
}

bool ConnectionManager::SelectQP(ConnectionSelection& visit, const PathRequest& request,
                                 std::size_t batchIo, std::size_t& ioLimit, std::size_t& mtuBytes)
{
    visit.batchLimit = 0;
    std::lock_guard guard(impl_->lock);
    const auto& qp = QP(*impl_);
    if (!batchIo || !Eligible(request) || visit.connection != Path(*impl_) ||
        !qp.availableInflightIO) {
        return false;
    }
    visit.id = kPath;
    ioLimit = qp.availableInflightIO;
    mtuBytes = 4096;
    return true;
}

Status ConnectionManager::ConsumeQPInflight(PathId id, std::size_t count, bool& signaled)
{
    std::lock_guard guard(impl_->lock);
    auto& qp = QP(*impl_);
    signaled = false;
    if (!Matches(id)) { return {StatusCode::NOT_FOUND, {}}; }
    if (!count || count > qp.availableInflightIO) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    qp.availableInflightIO -= count;
    return Status::OK();
}

Status ConnectionManager::ReleaseQPInflight(PathId id, std::size_t count)
{
    std::lock_guard guard(impl_->lock);
    auto& qp = QP(*impl_);
    if (!Matches(id)) { return {StatusCode::NOT_FOUND, {}}; }
    if (!count || count > kCredit - qp.availableInflightIO) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    qp.availableInflightIO += count;
    return Status::OK();
}

Status ConnectionManager::GetQPState(PathId id, ChannelState& state) const
{
    std::lock_guard guard(impl_->lock);
    if (!Matches(id)) { return {StatusCode::NOT_FOUND, {}}; }
    state = QP(*impl_).channelState;
    return Status::OK();
}

Status ConnectionManager::UpdateQPState(PathId id, ChannelState state)
{
    std::lock_guard guard(impl_->lock);
    if (!Matches(id)) { return {StatusCode::NOT_FOUND, {}}; }
    auto& qp = QP(*impl_);
    if (state == qp.channelState) { return {StatusCode::RESOURCE_BUSY, {}}; }
    qp.channelState = state;
    return Status::OK();
}

}  // namespace kvclient
