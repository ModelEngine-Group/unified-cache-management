#pragma once

#include <atomic>
#include <cstdint>

#include "demo/common/Types.h"

namespace kvclient {

constexpr int kMaxUnsignalWQE = 128;

// QPHandler：定义一个 QP 队列，负责单 QP 的 inflight IO 流控与状态管理
class QPHandler {
public:
    QPHandler(QPId id, bool isAdminQP, int maxInflightIo);

    QPId id() const { return id_; }
    bool isAdminQP() const { return isAdminQP_; }
    int maxInflightIo() const { return maxInflightIo_; }

    // 更新 / 获取 QP 状态
    void setChannelState(ChannelState state);
    ChannelState getChannelState() const;

    // 返回当前 QP 的可用 inflight IO 数（非 Active 的 QP 直接返回 0）
    int getAvailableInflight() const;

    // 占用当前 QP 可用的 inflight IO 数。
    // 每占用成功一次 unsignalWQENum + 1；达到 128 时返回 1 并将计数清零，表示该 WQE 需要 signaled；
    // 否则返回 0；占用失败返回 -1。
    int consumeInflightIO(int ioNum);

    // 释放当前 QP 可用的 inflight IO 数。
    // 如果 QP 状态为 Draining，当 inflightIO 数回到 maxInflightIo 时，将状态置为 Failed。
    int releaseInflightIO(int ioNum);

    int64_t lastSendTimeMs() const { return lastSendTimeMs_.load(); }
    void setLastSendTimeMs(int64_t t) { lastSendTimeMs_.store(t); }

    int unsignalWQENum() const { return unsignalWQENum_.load(); }

private:
    QPId id_;
    bool isAdminQP_;
    int maxInflightIo_;

    std::atomic<ChannelState> channelState_{ChannelState::Active};
    std::atomic<int> availableInflightIO_{0};
    std::atomic<int> unsignalWQENum_{0};
    std::atomic<int64_t> lastSendTimeMs_{0};
};

} // namespace kvclient
