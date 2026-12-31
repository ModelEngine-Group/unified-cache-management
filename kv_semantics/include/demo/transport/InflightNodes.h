#pragma once

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>
#include "demo/common/Semaphore.h"
#include "demo/common/Types.h"

namespace kvclient {

struct InflightNode {
    explicit InflightNode(NodeId id) : nodeId(id) {}
    NodeId nodeId;
    std::atomic<int> wqeNum{0};
};

// InflightNodes：记录当前在飞的 Nodes，控制单 KVClient 在飞存储节点数。
// 每个 worker 对应一个槽位的 List<InflightNode>，各 worker 向各自槽位添加。
class InflightNodes {
public:
    InflightNodes(int workerNum, int maxInflightNode);
    ~InflightNodes();

    // 返回当前在飞的 nodes 总数
    int count() const { return count_.load(std::memory_order_acquire); }

    // 返回指定的 InflightNode；不存在返回 nullptr
    InflightNode* get(NodeId nodeId);

    // 占用在飞 node；tryOnce 表示只尝试 1 次。
    // tryOnce=false 且达到 max.inflight.node 时，将 workerId 挂到 wait 链表尾部等待唤醒。
    Status allocate(NodeId nodeId, bool tryOnce, int workerId);

    // 释放在飞 node；node 存在但 WQENum > 0 时返回失败
    Status release(NodeId nodeId);

    // 增加/扣减在飞 Node 的 WQE 计数
    Status addNodeWQE(NodeId nodeId, int wqeNum);
    Status reduceNodeWQE(NodeId nodeId, int wqeNum);

    // 停止时唤醒所有等待中的 worker
    void shutdown();

private:
    struct Slot {
        mutable std::mutex mutex;
        std::vector<std::unique_ptr<InflightNode>> nodes;
    };

    bool isFull(int current) const { return maxInflightNode_ >= 0 && current >= maxInflightNode_; }
    int slotOf(NodeId nodeId) const
    {
        return static_cast<int>(nodeId % static_cast<NodeId>(workerNum_));
    }
    void removeWaiter(int workerId);
    void wakeOne();

    int workerNum_;
    int maxInflightNode_;
    std::atomic<int> count_{0};
    std::deque<Slot> slots_;

    std::mutex waitMutex_;
    std::deque<int> waitQueue_;
    std::vector<std::unique_ptr<Semaphore>> waitSems_;
    std::atomic<bool> running_{true};
};

}  // namespace kvclient
