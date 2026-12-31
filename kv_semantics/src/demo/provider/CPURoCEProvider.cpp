#include "demo/provider/CPURoCEProvider.h"

#include <algorithm>
#include <chrono>
#include <map>

#include "demo/common/AtomicUtil.h"
#include "demo/common/Logger.h"

namespace kvclient {

CPURoCEProvider::CPURoCEProvider() = default;

CPURoCEProvider::~CPURoCEProvider() {
    shutdown();
    std::lock_guard<std::mutex> lock(allocMutex_);
    for (void* ptr : allocations_) {
        delete[] static_cast<uint8_t*>(ptr);
    }
    allocations_.clear();
}

Status CPURoCEProvider::init(const TransportConfig& config) {
    if (running_.exchange(true)) {
        return kOk; // 已初始化
    }
    config_ = config;
    int sendCoreNum = std::max(1, config.io.sendCoreNum);
    cqeThreadNum_ = std::max(1, config.io.workerNum());

    // SenderLooper：线程数 = io.send.core.num
    senderQueues_.clear();
    senderQueues_.reserve(sendCoreNum);
    for (int i = 0; i < sendCoreNum; ++i) {
        senderQueues_.push_back(std::make_unique<SenderQueue>());
    }
    for (int i = 0; i < sendCoreNum; ++i) {
        senderThreads_.emplace_back(&CPURoCEProvider::senderLoop, this, i);
    }
    // CQELooper：线程数 = worker 数
    for (int i = 0; i < cqeThreadNum_; ++i) {
        cqeThreads_.emplace_back(&CPURoCEProvider::cqeLoop, this, i);
    }
    // 模拟设备线程
    deviceThread_ = std::thread(&CPURoCEProvider::deviceLoop, this);
    LOG_INFO("CPURoCEProvider init done: senderThreads=%d cqeThreads=%d", sendCoreNum, cqeThreadNum_);
    return kOk;
}

void CPURoCEProvider::shutdown() {
    if (!running_.exchange(false)) {
        return;
    }
    for (auto& queue : senderQueues_) {
        queue->cv.notify_all();
    }
    for (auto& thread : senderThreads_) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    senderThreads_.clear();
    for (auto& thread : cqeThreads_) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    cqeThreads_.clear();
    if (deviceThread_.joinable()) {
        deviceThread_.join();
    }
}

Status CPURoCEProvider::createConnection(ConnectionId connectionId, const IPConfig& src, const IPConfig& dst,
                                         NodeType nodeType, int qpNum, int adminQpNum) {
    (void)src;
    (void)dst;
    (void)nodeType;
    auto connection = std::make_shared<ProviderConnection>();
    connection->id = connectionId;
    int totalQp = qpNum + adminQpNum;
    connection->qps.reserve(totalQp);
    for (int i = 0; i < totalQp; ++i) {
        auto qp = std::make_unique<SimQP>();
        qp->id = static_cast<QPId>(i);
        qp->connId = connectionId;
        connection->qps.push_back(std::move(qp));
    }
    std::lock_guard<std::mutex> lock(connsMutex_);
    conns_[connectionId] = std::move(connection);
    return kOk;
}

Status CPURoCEProvider::deleteConnection(ConnectionId connectionId) {
    std::lock_guard<std::mutex> lock(connsMutex_);
    conns_.erase(connectionId);
    return kOk;
}

Status CPURoCEProvider::mallocMem(size_t size, MemAddr& addr, MemType type) {
    (void)type;
    // CPU-RoCE：Mirror 与 Share 均分配普通 DRAM，deviceAddr = hostAddr
    auto* buffer = new uint8_t[size]();
    {
        std::lock_guard<std::mutex> lock(allocMutex_);
        allocations_.push_back(buffer);
    }
    addr.hostAddr = buffer;
    addr.deviceAddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buffer));
    return kOk;
}

void CPURoCEProvider::asyncSend(const SGEGroup& group, const MemAddr& mirrorAddr, const MemAddr& shareAddr) {
    int workerNum = config_.io.workerNum();
    if (workerNum <= 0) {
        return;
    }
    int workerId = group.id % workerNum;
    int ratio = std::max(1, config_.io.prepareCoresPerSendCore);
    int senderId = workerId / ratio;
    if (senderId < 0 || senderId >= static_cast<int>(senderQueues_.size())) {
        return;
    }
    SenderQueue& queue = *senderQueues_[senderId];
    {
        std::lock_guard<std::mutex> lock(queue.mutex);
        SendTask task;
        task.workerId = workerId;
        task.sgGroupId = group.id;
        task.mirrorAddr = mirrorAddr;
        task.shareAddr = shareAddr;
        queue.tasks.push_back(task);
    }
    queue.cv.notify_one();
}

void CPURoCEProvider::modifyQPError(ConnectionId connectionId, QPId qpId) {
    setQPError(connectionId, qpId, true);
}

void CPURoCEProvider::setQPError(ConnectionId connectionId, QPId qpId, bool error) {
    SimQP* qp = findQP(connectionId, qpId);
    if (qp == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(qp->mutex);
    qp->error = error;
}

CPURoCEProvider::SimQP* CPURoCEProvider::findQP(ConnectionId connectionId, QPId qpId) {
    std::lock_guard<std::mutex> lock(connsMutex_);
    auto it = conns_.find(connectionId);
    if (it == conns_.end()) {
        return nullptr;
    }
    for (auto& qp : it->second->qps) {
        if (qp->id == qpId) {
            return qp.get();
        }
    }
    return nullptr;
}

std::vector<std::shared_ptr<CPURoCEProvider::ProviderConnection>> CPURoCEProvider::snapshotConnections() {
    std::vector<std::shared_ptr<ProviderConnection>> result;
    std::lock_guard<std::mutex> lock(connsMutex_);
    result.reserve(conns_.size());
    for (const auto& entry : conns_) {
        result.push_back(entry.second);
    }
    return result;
}

void CPURoCEProvider::senderLoop(int senderId) {
    SenderQueue& queue = *senderQueues_[senderId];
    while (running_.load(std::memory_order_acquire)) {
        SendTask task;
        {
            std::unique_lock<std::mutex> lock(queue.mutex);
            queue.cv.wait_for(lock, std::chrono::milliseconds(1), [this, &queue] {
                return !running_.load(std::memory_order_acquire) || !queue.tasks.empty();
            });
            if (!running_.load(std::memory_order_acquire)) {
                break;
            }
            if (queue.tasks.empty()) {
                continue;
            }
            task = queue.tasks.front();
            queue.tasks.pop_front();
        }
        processSendTask(task);
    }
}

void CPURoCEProvider::processSendTask(const SendTask& task) {
    if (task.shareAddr.hostAddr == nullptr || task.mirrorAddr.hostAddr == nullptr) {
        return;
    }
    // 读取 shareAddr 中的 SendRingBuffer
    RingBufferShared* ring = reinterpret_cast<RingBufferShared*>(
        static_cast<uint8_t*>(task.shareAddr.hostAddr) +
        static_cast<size_t>(task.workerId) * sizeof(RingBufferShared));

    while (running_.load(std::memory_order_acquire)) {
        uint32_t headSeq = atomicLoadRelaxed(&ring->headSeq);
        uint32_t tailSeq = atomicLoadAcquire(&ring->tailSeq);
        if (headSeq >= tailSeq) {
            break; // tail 尚未更新，当前无新的封存 SGEGroup
        }
        uint32_t pos = headSeq % ring->groupCount;
        int sgGroupId = static_cast<int>(ring->firstSGEGroupId + pos * ring->workerNum);
        processSGEGroup(sgGroupId, task.mirrorAddr, task.shareAddr);
        // SGEGroup 处理完成后刷新 RingBuffer head = 当前 SGEGroupId
        atomicStoreRelease(&ring->head, static_cast<uint32_t>(sgGroupId));
        atomicStoreRelease(&ring->headSeq, headSeq + 1);
    }
}

void CPURoCEProvider::processSGEGroup(int sgGroupId, const MemAddr& mirrorAddr, const MemAddr& shareAddr) {
    (void)shareAddr;
    SGEGroupRaw* base = reinterpret_cast<SGEGroupRaw*>(mirrorAddr.hostAddr);
    SGEGroupRaw* raw = &base[sgGroupId];
    uint32_t slotNum = atomicLoadAcquire(&raw->meta.slotNum);
    if (slotNum > static_cast<uint32_t>(kMaxSGEsPerGroup)) {
        slotNum = static_cast<uint32_t>(kMaxSGEsPerGroup);
    }

    // 对 SGE 串行遍历：依次取 SGE -> 生成 SQE，按 QP 分组
    std::map<uint64_t, std::vector<SQE>> grouped;
    for (uint32_t i = 0; i < slotNum; ++i) {
        SGEHeader& meta = raw->sges[i].meta;
        if (meta.valid == 0) {
            continue;
        }
        SQE sqe;
        sqe.subBatchId = meta.subBatchId;
        sqe.writeRspAddr = meta.writeRspAddr;
        sqe.payloadAddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(raw->sges[i].payload));
        sqe.connectionId = meta.connectionId;
        sqe.qpId = meta.qpId;
        sqe.sgeId = meta.id;
        sqe.ioNum = meta.ioNum;
        sqe.payloadSize = meta.payloadSize;
        sqe.signaled = (meta.signaled != 0);
        uint64_t key = (static_cast<uint64_t>(meta.connectionId) << 32) | meta.qpId;
        grouped[key].push_back(sqe);
    }

    // 入 SQ，记录涉及到的 QP；随后对每个 QP 敲 doorbell（模拟：设备线程轮询 SQ）
    for (auto& entry : grouped) {
        std::vector<SQE>& sqes = entry.second;
        ConnectionId connectionId = static_cast<ConnectionId>(sqes[0].connectionId);
        QPId qpId = sqes[0].qpId;
        SimQP* qp = findQP(connectionId, qpId);
        if (qp == nullptr) {
            // SGE 入 SQ 失败：构造错误 Response 写入 SGE 对应的 WriteRsp 地址
            for (const SQE& sqe : sqes) {
                writeResponse(sqe, kWC_GENERIC_ERR);
            }
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(qp->mutex);
            for (const SQE& sqe : sqes) {
                if (qp->error) {
                    // QP 已异常：入 SQ 失败，构造 Response 写入对应 WriteRsp
                    writeResponse(sqe, kWC_WR_FLUSH_ERR);
                } else {
                    qp->sq.push_back(sqe);
                }
            }
        }
        // 对 QP SQ 加屏障并敲 doorbell（此处设备线程轮询 SQ，无需显式 doorbell）
    }
}

void CPURoCEProvider::writeResponse(const SQE& sqe, uint32_t status) {
    if (sqe.writeRspAddr == 0) {
        return;
    }
    auto* rsp = reinterpret_cast<WriteRspRaw*>(static_cast<uintptr_t>(sqe.writeRspAddr));
    rsp->meta.status = status;
    rsp->meta.payloadSize = 0;
    std::atomic_thread_fence(std::memory_order_release);
    atomicStoreRelease(&rsp->meta.doneFlag, 1u);
    responseCount_.fetch_add(1, std::memory_order_acq_rel);
}

void CPURoCEProvider::cqeLoop(int cqeId) {
    while (running_.load(std::memory_order_acquire)) {
        auto conns = snapshotConnections();
        bool didWork = false;
        for (auto& conn : conns) {
            for (auto& qp : conn->qps) {
                if (cqeThreadNum_ > 0 &&
                    (static_cast<int>(conn->id + qp->id) % cqeThreadNum_) != cqeId) {
                    continue;
                }
                std::deque<CQE> localCq;
                {
                    std::lock_guard<std::mutex> lock(qp->mutex);
                    localCq.swap(qp->cq);
                }
                for (const CQE& cqe : localCq) {
                    if (cqe.status != kWC_SUCCESS) {
                        // 处理 CQE 错误码（IBV_WC_WR_FLUSH_ERR / 其它非 0 错误码）：
                        // 构造 Response 写入对应 WriteRsp 地址
                        writeResponse(cqe.sqe, cqe.status);
                        didWork = true;
                    }
                }
            }
        }
        if (!didWork) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

void CPURoCEProvider::deviceLoop() {
    while (running_.load(std::memory_order_acquire)) {
        auto conns = snapshotConnections();
        bool drop = dropResponse_.load(std::memory_order_acquire);
        bool didWork = false;
        for (auto& conn : conns) {
            for (auto& qp : conn->qps) {
                std::lock_guard<std::mutex> lock(qp->mutex);
                if (qp->error) {
                    // QP error：将待发送与在飞的 SQE 以 WR_FLUSH_ERR 刷到 CQ
                    while (!qp->sq.empty()) {
                        CQE cqe;
                        cqe.sqe = qp->sq.front();
                        qp->sq.pop_front();
                        cqe.status = kWC_WR_FLUSH_ERR;
                        qp->cq.push_back(cqe);
                        didWork = true;
                    }
                    while (!qp->inflight.empty()) {
                        CQE cqe;
                        cqe.sqe = qp->inflight.front();
                        qp->inflight.pop_front();
                        cqe.status = kWC_WR_FLUSH_ERR;
                        qp->cq.push_back(cqe);
                        didWork = true;
                    }
                } else if (drop) {
                    // 模拟丢包：SQE 保持在飞但不产生 Response，用于触发 IO 超时
                    while (!qp->sq.empty()) {
                        qp->inflight.push_back(qp->sq.front());
                        qp->sq.pop_front();
                        didWork = true;
                    }
                } else {
                    // 模拟设备正常处理：写入成功 Response
                    while (!qp->sq.empty()) {
                        SQE sqe = qp->sq.front();
                        qp->sq.pop_front();
                        writeResponse(sqe, kWC_SUCCESS);
                        didWork = true;
                    }
                }
            }
        }
        if (!didWork) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

} // namespace kvclient
