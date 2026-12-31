#include "demo/connection/ConnectionGroup.h"

namespace kvclient {

ConnectionGroup::ConnectionGroup(NodeId nodeId, NodeType nodeType) : nodeId_(nodeId), nodeType_(nodeType) {}

bool ConnectionGroup::hasAvailableConnection() const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& connection : connections_) {
        if (connection->getAvailableInflight() > 0) {
            return true;
        }
    }
    return false;
}

Connection* ConnectionGroup::selectConnection() {
    std::lock_guard<std::mutex> lock(mutex_);
    Connection* best = nullptr;
    int bestAvailable = 0;
    for (const auto& connection : connections_) {
        int available = connection->getAvailableInflight();
        if (available <= 0) {
            continue;
        }
        if (best == nullptr || available > bestAvailable) {
            best = connection.get();
            bestAvailable = available;
        }
    }
    return best;
}

Connection* ConnectionGroup::addConnection(std::unique_ptr<Connection> connection) {
    if (!connection) {
        return nullptr;
    }
    Connection* raw = connection.get();
    std::lock_guard<std::mutex> lock(mutex_);
    connections_.push_back(std::move(connection));
    return raw;
}

Connection* ConnectionGroup::findConnection(ConnectionId connectionId) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& connection : connections_) {
        if (connection->id() == connectionId) {
            return connection.get();
        }
    }
    return nullptr;
}

void ConnectionGroup::setConnections(std::vector<std::unique_ptr<Connection>> connections) {
    std::lock_guard<std::mutex> lock(mutex_);
    connections_ = std::move(connections);
}

std::vector<Connection*> ConnectionGroup::allConnections() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<Connection*> result;
    result.reserve(connections_.size());
    for (const auto& connection : connections_) {
        result.push_back(connection.get());
    }
    return result;
}

bool ConnectionGroup::empty() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return connections_.empty();
}

} // namespace kvclient
