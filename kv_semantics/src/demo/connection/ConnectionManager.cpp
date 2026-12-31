#include "demo/connection/ConnectionManager.h"

#include "demo/transport/TransportProvider.h"

namespace kvclient {

void ConnectionManager::addNodeConnections(NodeId nodeId, NodeType nodeType,
                                           const std::vector<IPConfig>& srcConfigs, const IPConfig& dstConfig,
                                           const ConnectionConfig& config, int adminQpNum,
                                           TransportProvider* provider) {
    auto group = std::make_shared<ConnectionGroup>(nodeId, nodeType);
    std::lock_guard<std::mutex> lock(mutex_);
    provider_ = provider;
    for (const auto& src : srcConfigs) {
        ConnectionId connectionId = nextConnectionId_.fetch_add(1);
        auto connection = std::make_unique<Connection>(connectionId, src, dstConfig, src.role, nodeType, config,
                                                       adminQpNum);
        if (provider != nullptr) {
            provider->createConnection(connectionId, src, dstConfig, nodeType, config.qpNum, adminQpNum);
        }
        // Master 连接激活参与负载分担；Slaver 连接置为 Standby（330 暂不支持主备切换）
        connection->setState(src.role == ConnectionRole::Master ? ConnectionState::Active
                                                                : ConnectionState::Standby);
        connById_[connectionId] = connection.get();
        connToNode_[connectionId] = nodeId;
        group->addConnection(std::move(connection));
    }
    connGroups_[nodeId] = std::move(group);
}

void ConnectionManager::removeNodeConnections(NodeId nodeId) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = connGroups_.find(nodeId);
    if (it == connGroups_.end()) {
        return;
    }
    for (Connection* connection : it->second->allConnections()) {
        if (provider_ != nullptr) {
            provider_->deleteConnection(connection->id());
        }
        connById_.erase(connection->id());
        connToNode_.erase(connection->id());
    }
    connGroups_.erase(it);
}

bool ConnectionManager::hasAvailableConnection(NodeId nodeId) const {
    std::shared_ptr<ConnectionGroup> group;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = connGroups_.find(nodeId);
        if (it == connGroups_.end()) {
            return false;
        }
        group = it->second;
    }
    return group->hasAvailableConnection();
}

Connection* ConnectionManager::selectConnection(NodeId nodeId) {
    std::shared_ptr<ConnectionGroup> group;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = connGroups_.find(nodeId);
        if (it == connGroups_.end()) {
            return nullptr;
        }
        group = it->second;
    }
    return group->selectConnection();
}

Status ConnectionManager::consumeQPInflight(ConnectionId connectionId, QPId qpId, int ioNum) {
    QPHandler* qp = getQPHandler(connectionId, qpId);
    if (qp == nullptr) {
        return kFailed;
    }
    return qp->consumeInflightIO(ioNum) < 0 ? kFailed : kOk;
}

Status ConnectionManager::releaseQPInflight(ConnectionId connectionId, QPId qpId, int ioNum) {
    QPHandler* qp = getQPHandler(connectionId, qpId);
    if (qp == nullptr) {
        return kFailed;
    }
    return qp->releaseInflightIO(ioNum);
}

Status ConnectionManager::updateQPState(ConnectionId connectionId, QPId qpId, ChannelState state) {
    QPHandler* qp = getQPHandler(connectionId, qpId);
    if (qp == nullptr) {
        return kFailed;
    }
    qp->setChannelState(state);
    return kOk;
}

Status ConnectionManager::getQPState(ConnectionId connectionId, QPId qpId, ChannelState& state) {
    QPHandler* qp = getQPHandler(connectionId, qpId);
    if (qp == nullptr) {
        return kFailed;
    }
    state = qp->getChannelState();
    return kOk;
}

NodeId ConnectionManager::getNodeId(ConnectionId connectionId) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = connToNode_.find(connectionId);
    if (it == connToNode_.end()) {
        return kInvalidNodeId;
    }
    return it->second;
}

Connection* ConnectionManager::getConnection(ConnectionId connectionId) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = connById_.find(connectionId);
    if (it == connById_.end()) {
        return nullptr;
    }
    return it->second;
}

QPHandler* ConnectionManager::getQPHandler(ConnectionId connectionId, QPId qpId) const {
    Connection* connection = getConnection(connectionId);
    if (connection == nullptr) {
        return nullptr;
    }
    return connection->getQP(qpId);
}

} // namespace kvclient
