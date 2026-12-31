#include "demo/connection/Connection.h"

namespace kvclient {

Connection::Connection(ConnectionId id, const IPConfig& src, const IPConfig& dst, ConnectionRole role,
                       NodeType nodeType, const ConnectionConfig& config, int adminQpNum)
    : id_(id),
      src_(src),
      dst_(dst),
      role_(role),
      nodeType_(nodeType),
      normalQpNum_(config.qpNum),
      adminQpNum_(adminQpNum) {
    qpHandlers_.reserve(static_cast<size_t>(normalQpNum_ + adminQpNum_));
    for (int i = 0; i < normalQpNum_; ++i) {
        qpHandlers_.push_back(std::make_unique<QPHandler>(static_cast<QPId>(i), false, config.qpMaxInflightIo));
    }
    // AdminQP 仅 M900 才需创建，不参与负载均衡选路
    for (int i = 0; i < adminQpNum_; ++i) {
        QPId qpId = static_cast<QPId>(normalQpNum_ + i);
        qpHandlers_.push_back(std::make_unique<QPHandler>(qpId, true, config.qpMaxInflightIo));
    }
}

int Connection::getAvailableInflight() const {
    if (state_.load(std::memory_order_acquire) != ConnectionState::Active) {
        return 0;
    }
    int total = 0;
    for (const auto& qp : qpHandlers_) {
        if (qp->isAdminQP()) {
            continue;
        }
        total += qp->getAvailableInflight();
    }
    return total;
}

QPHandler* Connection::selectQP(int ioNum) {
    if (state_.load(std::memory_order_acquire) != ConnectionState::Active) {
        return nullptr;
    }
    // 选路策略：选能满足 ioNum 的 QPHandler；若 ioNum 超过所有 QP 的可用 inflightIO，
    // 则返回 inflightIO 最大的 QP。取可用数最大的 QP 同时满足这两个条件。
    QPHandler* best = nullptr;
    int bestAvailable = 0;
    for (const auto& qp : qpHandlers_) {
        if (qp->isAdminQP()) {
            continue;
        }
        int available = qp->getAvailableInflight();
        if (available <= 0) {
            continue;
        }
        if (best == nullptr || available > bestAvailable) {
            best = qp.get();
            bestAvailable = available;
        }
    }
    (void)ioNum;
    return best;
}

QPHandler* Connection::adminQP() {
    for (const auto& qp : qpHandlers_) {
        if (qp->isAdminQP()) {
            return qp.get();
        }
    }
    return nullptr;
}

QPHandler* Connection::getQP(QPId qpId) {
    if (qpId >= qpHandlers_.size()) {
        return nullptr;
    }
    return qpHandlers_[qpId].get();
}

bool Connection::needReconnect() const {
    ConnectionState current = state_.load(std::memory_order_acquire);
    if (current == ConnectionState::Failed) {
        return true;
    }
    if (current == ConnectionState::Active) {
        for (const auto& qp : qpHandlers_) {
            if (qp->getChannelState() == ChannelState::Active) {
                return false;
            }
        }
        // Active 状态的 Connection，但无 Active 的 QP
        return true;
    }
    return false;
}

} // namespace kvclient
