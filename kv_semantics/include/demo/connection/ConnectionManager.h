#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "demo/common/Config.h"
#include "demo/common/Types.h"
#include "demo/connection/ConnectionGroup.h"

namespace kvclient {

class TransportProvider;

// ConnectionManager：每个 KVClient 一个实例，负责连接管理。
// 本工程聚焦 IO 下发，这里提供 IO 下发所需的选路、QP 流控、状态更新接口以及一个
// 便于集成测试的建链辅助接口（视图管理/重连恢复不在本次实现范围内）。
class ConnectionManager {
public:
    ConnectionManager() = default;

    // 辅助接口：直接创建并激活某个 Node 下的 ConnectionGroup（模拟建链成功后的状态）
    void addNodeConnections(NodeId nodeId, NodeType nodeType,
                            const std::vector<IPConfig>& srcConfigs, const IPConfig& dstConfig,
                            const ConnectionConfig& config, int adminQpNum,
                            TransportProvider* provider);

    void removeNodeConnections(NodeId nodeId);

    // ---------------- IO 下发用到的 CM 接口 ----------------
    bool hasAvailableConnection(NodeId nodeId) const;
    Connection* selectConnection(NodeId nodeId);

    Status consumeQPInflight(ConnectionId connectionId, QPId qpId, int ioNum);
    Status releaseQPInflight(ConnectionId connectionId, QPId qpId, int ioNum);
    Status updateQPState(ConnectionId connectionId, QPId qpId, ChannelState state);
    Status getQPState(ConnectionId connectionId, QPId qpId, ChannelState& state);

    NodeId getNodeId(ConnectionId connectionId) const;
    Connection* getConnection(ConnectionId connectionId) const;
    QPHandler* getQPHandler(ConnectionId connectionId, QPId qpId) const;

private:
    mutable std::mutex mutex_;
    TransportProvider* provider_ = nullptr;
    std::unordered_map<NodeId, std::shared_ptr<ConnectionGroup>> connGroups_;
    std::unordered_map<ConnectionId, Connection*> connById_;
    std::unordered_map<ConnectionId, NodeId> connToNode_;
    std::atomic<uint16_t> nextConnectionId_{1};
};

}  // namespace kvclient
