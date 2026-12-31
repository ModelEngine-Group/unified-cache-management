#pragma once

#include <memory>
#include <mutex>
#include <vector>
#include "demo/common/Types.h"
#include "demo/connection/Connection.h"

namespace kvclient {

// ConnectionGroup：定义 srcIps 与 dstIps 的连接组，组内负载均衡。
// 一个 ConnectionGroup 里包含多个 Connection。
class ConnectionGroup {
public:
    ConnectionGroup(NodeId nodeId, NodeType nodeType);

    NodeId nodeId() const { return nodeId_; }
    NodeType nodeType() const { return nodeType_; }

    // 当前是否有可用 inflightIO > 0 的 Active Connection
    bool hasAvailableConnection() const;

    // 选择当前可用 inflightIO 数最多的 Connection；没有可用 Connection 时返回 nullptr
    Connection* selectConnection();

    Connection* addConnection(std::unique_ptr<Connection> connection);
    Connection* findConnection(ConnectionId connectionId);

    void setConnections(std::vector<std::unique_ptr<Connection>> connections);
    std::vector<Connection*> allConnections() const;

    bool empty() const;

private:
    NodeId nodeId_;
    NodeType nodeType_;
    mutable std::mutex mutex_;
    std::vector<std::unique_ptr<Connection>> connections_;
};

}  // namespace kvclient
