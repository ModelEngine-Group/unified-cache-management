#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#include "demo/common/Config.h"
#include "demo/common/Types.h"
#include "demo/transport/TransportProvider.h"

namespace kvclient {

constexpr uint32_t kWC_SUCCESS = 0;
constexpr uint32_t kWC_GENERIC_ERR = 1;
constexpr uint32_t kWC_WR_FLUSH_ERR = 5;

// CPURoCEProvider：CPU-RoCE 算子实现。
//   - init：初始化 SenderLooper、CQELooper
//   - asyncSend：组装 SendTask 放入 sendTaskQueue
//   - 内置模拟设备线程：消费 SQ 中的 SQE，成功时向 WriteRsp 写入 Response；
//     错误时产生 CQE，由 CQELooper 构造错误 Response 写入 WriteRsp（对应真实 RDMA 的 CQE 处理）。
class CPURoCEProvider : public TransportProvider {
public:
    CPURoCEProvider();
    ~CPURoCEProvider() override;

    Status init(const TransportConfig& config) override;
    Status createConnection(ConnectionId connectionId, const IPConfig& src, const IPConfig& dst,
                            NodeType nodeType, int qpNum, int adminQpNum) override;
    Status deleteConnection(ConnectionId connectionId) override;
    Status mallocMem(size_t size, MemAddr& addr, MemType type) override;
    void asyncSend(const SGEGroup& group, const MemAddr& mirrorAddr,
                   const MemAddr& shareAddr) override;
    void modifyQPError(ConnectionId connectionId, QPId qpId) override;

    void shutdown();

    // ---------------- 测试 / DFX 注入接口 ----------------
    void setQPError(ConnectionId connectionId, QPId qpId, bool error);
    // 模拟设备丢弃请求（不回包），用于触发 IO 超时断链流程
    void setDropResponse(bool drop) { dropResponse_.store(drop, std::memory_order_release); }
    uint64_t responseCount() const { return responseCount_.load(std::memory_order_acquire); }

private:
    struct SQE {
        uint64_t subBatchId = 0;
        uint64_t writeRspAddr = 0;
        uint64_t payloadAddr = 0;
        uint32_t connectionId = 0;
        uint32_t qpId = 0;
        uint32_t sgeId = 0;
        uint32_t ioNum = 0;
        uint32_t payloadSize = 0;
        bool signaled = false;
    };

    struct CQE {
        SQE sqe;
        uint32_t status = kWC_SUCCESS;
    };

    struct SimQP {
        QPId id = 0;
        ConnectionId connId = 0;
        std::mutex mutex;
        std::deque<SQE> sq;        // 已入 SQ 待发送
        std::deque<SQE> inflight;  // 已发送未回包
        std::deque<CQE> cq;
        bool error = false;
    };

    struct ProviderConnection {
        ConnectionId id = 0;
        std::vector<std::unique_ptr<SimQP>> qps;
    };

    struct SendTask {
        int workerId = 0;
        int sgGroupId = 0;
        MemAddr mirrorAddr;
        MemAddr shareAddr;
    };

    struct SenderQueue {
        std::mutex mutex;
        std::condition_variable cv;
        std::deque<SendTask> tasks;
    };

    SimQP* findQP(ConnectionId connectionId, QPId qpId);
    std::vector<std::shared_ptr<ProviderConnection>> snapshotConnections();

    void senderLoop(int senderId);
    void cqeLoop(int cqeId);
    void deviceLoop();

    void processSendTask(const SendTask& task);
    void processSGEGroup(int sgGroupId, const MemAddr& mirrorAddr, const MemAddr& shareAddr);
    void writeResponse(const SQE& sqe, uint32_t status);

    TransportConfig config_;
    std::mutex connsMutex_;
    std::unordered_map<ConnectionId, std::shared_ptr<ProviderConnection>> conns_;

    std::vector<std::unique_ptr<SenderQueue>> senderQueues_;
    std::vector<std::thread> senderThreads_;
    std::vector<std::thread> cqeThreads_;
    std::thread deviceThread_;
    int cqeThreadNum_ = 0;

    std::atomic<bool> running_{false};
    std::atomic<bool> dropResponse_{false};
    std::atomic<uint64_t> responseCount_{0};

    std::mutex allocMutex_;
    std::vector<void*> allocations_;
};

}  // namespace kvclient
