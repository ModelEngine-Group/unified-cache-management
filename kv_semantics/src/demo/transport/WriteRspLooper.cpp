#include "demo/transport/WriteRspLooper.h"

#include <algorithm>
#include <chrono>
#include <thread>

#include "demo/common/AtomicUtil.h"
#include "demo/common/Logger.h"
#include "demo/transport/Transport.h"

namespace kvclient {

WriteRspLooper::WriteRspLooper(Transport* transport, BufferManager* bufferManager,
                               ConnectionManager* connectionManager, TransportProvider* provider,
                               const IOConfig& ioConfig)
    : transport_(transport),
      bufferManager_(bufferManager),
      connectionManager_(connectionManager),
      provider_(provider),
      ioConfig_(ioConfig) {}

WriteRspLooper::~WriteRspLooper() {
    stop();
}

void WriteRspLooper::start() {
    if (running_.exchange(true)) {
        return;
    }
    thread_ = std::thread(&WriteRspLooper::run, this);
}

void WriteRspLooper::stop() {
    if (!running_.exchange(false)) {
        return;
    }
    if (thread_.joinable()) {
        thread_.join();
    }
}

void WriteRspLooper::run() {
    while (running_.load(std::memory_order_acquire)) {
        std::vector<int> activeIds = bufferManager_->getActiveWRGroupIds();
        bool didWork = false;
        if (!activeIds.empty()) {
            // 从 curWRGroupId 处往后找第 1 个标记为 1 的 bit 点位
            auto it = std::upper_bound(activeIds.begin(), activeIds.end(), curWRGroupId_);
            std::rotate(activeIds.begin(), it, activeIds.end());
            for (int wrGroupId : activeIds) {
                if (!running_.load(std::memory_order_acquire)) {
                    break;
                }
                curWRGroupId_ = wrGroupId;
                if (scanWRGroup(wrGroupId)) {
                    didWork = true;
                }
            }
        }
        if (!didWork) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
}

bool WriteRspLooper::scanWRGroup(int wrGroupId) {
    if (!bufferManager_->isWRGroupActive(wrGroupId)) {
        return false;
    }
    WRGroup& wr = bufferManager_->getWRGroup(wrGroupId);
    int slotNum = static_cast<int>(atomicLoadAcquire(&wr.meta->slotNum));
    if (slotNum <= 0) {
        return false;
    }
    bool didWork = false;

    // 扫描 WRGroup 的 rsp bitmap，找出尚未处理且 doneFlag 置位的 WriteRsp
    for (int slot = 0; slot < slotNum; ++slot) {
        if (bufferManager_->isRspProcessed(wrGroupId, slot)) {
            continue;
        }
        WriteRsp& rsp = bufferManager_->getWriteRsp(wrGroupId, slot);
        if (atomicLoadAcquire(&rsp.meta->doneFlag) == 0) {
            continue;
        }
        // 读取 meta 中的 ConnectionId、QP id、io Num、subBatchId 和回包状态
        uint32_t connectionId = rsp.meta->connectionId;
        uint32_t qpId = rsp.meta->qpId;
        uint32_t ioNum = rsp.meta->ioNum;
        uint32_t status = rsp.meta->status;
        uint64_t subBatchId = rsp.meta->subBatchId;

        LOG_DEBUG("WriteRspLooper: wrGroup=%d slot=%d batch=%llu conn=%u qp=%u ioNum=%u status=%u",
                  wrGroupId, slot, static_cast<unsigned long long>(subBatchId), connectionId, qpId,
                  ioNum, status);
        // 释放 QP 的在飞 IO、inflightWQE，更新 WR bitmap 和 rspNum
        connectionManager_->releaseQPInflight(static_cast<ConnectionId>(connectionId), qpId,
                                              static_cast<int>(ioNum));
        bufferManager_->releaseInflightWQE(1);
        bufferManager_->markRspProcessed(wrGroupId, slot);
        transport_->reduceInflightNodeWQE(static_cast<ConnectionId>(connectionId));
        transport_->onSubBatchResponse(subBatchId, status);
        didWork = true;
    }

    if (wr.rspNum >= slotNum) {
        // 当前 WRGroup 已全回包，释放 WRGroup
        bufferManager_->releaseWRGroup(wrGroupId);
        return true;
    }

    // 异常场景：WR Group 的 send time 与当前时间相差超过超时阈值 -> IO 超时，断链
    int64_t sendTimeMs = atomicLoadAcquire(&wr.meta->sendTimeMs);
    if (sendTimeMs > 0 && (nowMs() - sendTimeMs) > ioConfig_.sendTimeoutMs && !wr.timeoutTriggered) {
        wr.timeoutTriggered = true;
        handleTimeout(wrGroupId);
        didWork = true;
    }
    return didWork;
}

void WriteRspLooper::handleTimeout(int wrGroupId) {
    WRGroup& wr = bufferManager_->getWRGroup(wrGroupId);
    int slotNum = static_cast<int>(atomicLoadAcquire(&wr.meta->slotNum));
    LOG_WARN("WriteRspLooper: WRGroup %d timeout, slotNum=%d rspNum=%d", wrGroupId, slotNum, wr.rspNum);
    for (int slot = 0; slot < slotNum; ++slot) {
        if (bufferManager_->isRspProcessed(wrGroupId, slot)) {
            continue;
        }
        WriteRsp& rsp = bufferManager_->getWriteRsp(wrGroupId, slot);
        ConnectionId connectionId = static_cast<ConnectionId>(rsp.meta->connectionId);
        QPId qpId = rsp.meta->qpId;
        // 将 QPHandler 状态置为 Draining；异步将 QP 置为 error，待错误 CQE 触发 Response 构造
        connectionManager_->updateQPState(connectionId, qpId, ChannelState::Draining);
        if (provider_ != nullptr) {
            provider_->modifyQPError(connectionId, qpId);
        }
    }
}

} // namespace kvclient
