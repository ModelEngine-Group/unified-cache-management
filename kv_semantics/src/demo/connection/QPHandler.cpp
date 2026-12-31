#include "demo/connection/QPHandler.h"

namespace kvclient {

QPHandler::QPHandler(QPId id, bool isAdminQP, int maxInflightIo)
    : id_(id), isAdminQP_(isAdminQP), maxInflightIo_(maxInflightIo), availableInflightIO_(maxInflightIo) {}

void QPHandler::setChannelState(ChannelState state) {
    channelState_.store(state, std::memory_order_release);
}

ChannelState QPHandler::getChannelState() const {
    return channelState_.load(std::memory_order_acquire);
}

int QPHandler::getAvailableInflight() const {
    if (getChannelState() != ChannelState::Active) {
        return 0;
    }
    return availableInflightIO_.load(std::memory_order_acquire);
}

int QPHandler::consumeInflightIO(int ioNum) {
    if (ioNum <= 0) {
        return -1;
    }
    if (getChannelState() != ChannelState::Active) {
        return -1;
    }
    int available = availableInflightIO_.load(std::memory_order_acquire);
    while (true) {
        if (available < ioNum) {
            return -1;
        }
        if (availableInflightIO_.compare_exchange_weak(available, available - ioNum,
                                                       std::memory_order_acq_rel)) {
            break;
        }
    }
    lastSendTimeMs_.store(nowMs(), std::memory_order_release);

    // 每占用成功一次 unsignalWQENum + 1；满 128 个则本 WQE 需要 signaled，并将计数清零
    int current = unsignalWQENum_.load(std::memory_order_acquire);
    while (true) {
        int next = current + 1;
        if (next >= kMaxUnsignalWQE) {
            if (unsignalWQENum_.compare_exchange_weak(current, 0, std::memory_order_acq_rel)) {
                return kSignaled; // 1
            }
        } else {
            if (unsignalWQENum_.compare_exchange_weak(current, next, std::memory_order_acq_rel)) {
                return 0;
            }
        }
    }
}

int QPHandler::releaseInflightIO(int ioNum) {
    if (ioNum <= 0) {
        return kFailed;
    }
    int newValue = availableInflightIO_.fetch_add(ioNum, std::memory_order_acq_rel) + ioNum;
    if (getChannelState() == ChannelState::Draining && newValue == maxInflightIo_) {
        // Draining：原有 IO 已全部排空，QP 状态转为 Failed
        channelState_.store(ChannelState::Failed, std::memory_order_release);
    }
    return kOk;
}

} // namespace kvclient
