#pragma once

#include <atomic>
#include <memory>
#include <vector>
#include "demo/common/Config.h"
#include "demo/common/Types.h"
#include "demo/connection/QPHandler.h"

namespace kvclient {

// Connection：定义一个 srcIP 与一个 dstIP 之间的连接
class Connection {
public:
    Connection(ConnectionId id, const IPConfig& src, const IPConfig& dst, ConnectionRole role,
               NodeType nodeType, const ConnectionConfig& config, int adminQpNum);

    ConnectionId id() const { return id_; }
    const IPConfig& srcConfig() const { return src_; }
    const IPConfig& dstConfig() const { return dst_; }
    ConnectionRole role() const { return role_; }
    NodeType nodeType() const { return nodeType_; }

    ConnectionState state() const { return state_.load(); }
    void setState(ConnectionState state) { state_.store(state); }

    // 返回当前 Connection 下所有（非 Admin）QP 的 availableInflightIO 之和；
    // 非 Active 的 Connection 直接返回 0。
    int getAvailableInflight() const;

    // 选路策略：选能满足 ioNum 的 QPHandler；如果 ioNum 超过所有 QP 的可用 inflightIO，
    // 则返回 inflightIO 最大的 QP。AdminQP 不参与负载均衡选路。
    QPHandler* selectQP(int ioNum);

    // AdminQP 仅 M900 创建，exist/delete/keepAlive/getCustomInfo 走 AdminQP 下发
    QPHandler* adminQP();
    QPHandler* getQP(QPId qpId);

    // Failed；或 Active 状态的 Connection 但已无 Active 的 QP 时需要重连
    bool needReconnect() const;

    int normalQpNum() const { return normalQpNum_; }
    int adminQpNum() const { return adminQpNum_; }

    const std::vector<std::unique_ptr<QPHandler>>& qpHandlers() const { return qpHandlers_; }

private:
    ConnectionId id_;
    IPConfig src_;
    IPConfig dst_;
    ConnectionRole role_;
    NodeType nodeType_;
    int normalQpNum_;
    int adminQpNum_;

    std::atomic<ConnectionState> state_{ConnectionState::Connecting};
    std::vector<std::unique_ptr<QPHandler>> qpHandlers_;
};

}  // namespace kvclient
