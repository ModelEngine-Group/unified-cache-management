#include "demo/transport/InflightNodes.h"

#include <algorithm>
#include <chrono>
#include <thread>

namespace kvclient {

InflightNodes::InflightNodes(int workerNum, int maxInflightNode)
    : workerNum_(workerNum), maxInflightNode_(maxInflightNode) {
    slots_.resize(workerNum_);
    waitSems_.reserve(workerNum_);
    for (int i = 0; i < workerNum_; ++i) {
        waitSems_.push_back(std::make_unique<Semaphore>());
    }
}

InflightNodes::~InflightNodes() {
    shutdown();
}

void InflightNodes::shutdown() {
    running_.store(false, std::memory_order_release);
    for (auto& sem : waitSems_) {
        sem->post();
    }
}

InflightNode* InflightNodes::get(NodeId nodeId) {
    int slot = slotOf(nodeId);
    std::lock_guard<std::mutex> lock(slots_[slot].mutex);
    for (auto& node : slots_[slot].nodes) {
        if (node->nodeId == nodeId) {
            return node.get();
        }
    }
    return nullptr;
}

Status InflightNodes::allocate(NodeId nodeId, bool tryOnce, int workerId) {
    if (workerId < 0 || workerId >= workerNum_) {
        return kFailed;
    }
    int slot = slotOf(nodeId);
    // 如果 node 已存在，返回成功（只扫描对应槽位）
    {
        std::lock_guard<std::mutex> lock(slots_[slot].mutex);
        for (auto& node : slots_[slot].nodes) {
            if (node->nodeId == nodeId) {
                return kOk;
            }
        }
    }

    while (true) {
        if (!running_.load(std::memory_order_acquire)) {
            return kFailed;
        }
        int current = count_.load(std::memory_order_relaxed);
        if (!isFull(current)) {
            if (count_.compare_exchange_weak(current, current + 1, std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
                auto node = std::make_unique<InflightNode>(nodeId);
                {
                    std::lock_guard<std::mutex> lock(slots_[slot].mutex);
                    slots_[slot].nodes.push_back(std::move(node));
                }
                return kOk;
            }
            continue;
        }
        if (tryOnce) {
            return kFailed;
        }
        // 排队等待：挂载 workerId 到 wait 链表尾部，以 workerId 为信号量等待唤醒
        {
            std::lock_guard<std::mutex> lock(waitMutex_);
            waitQueue_.push_back(workerId);
        }
        // 重新检查，避免入队与 release 之间的唤醒丢失
        if (isFull(count_.load(std::memory_order_acquire))) {
            waitSems_[workerId]->waitFor(1);
        }
        removeWaiter(workerId);
    }
}

Status InflightNodes::release(NodeId nodeId) {
    int slot = slotOf(nodeId);
    bool removed = false;
    {
        std::lock_guard<std::mutex> lock(slots_[slot].mutex);
        auto& nodes = slots_[slot].nodes;
        for (auto it = nodes.begin(); it != nodes.end(); ++it) {
            if ((*it)->nodeId == nodeId) {
                if ((*it)->wqeNum.load(std::memory_order_acquire) > 0) {
                    return kFailed;
                }
                nodes.erase(it);
                count_.fetch_sub(1, std::memory_order_acq_rel);
                removed = true;
                break;
            }
        }
    }
    if (removed) {
        wakeOne();
    }
    // node 不存在时也返回成功
    return kOk;
}

Status InflightNodes::addNodeWQE(NodeId nodeId, int wqeNum) {
    int slot = slotOf(nodeId);
    std::lock_guard<std::mutex> lock(slots_[slot].mutex);
    for (auto& node : slots_[slot].nodes) {
        if (node->nodeId == nodeId) {
            node->wqeNum.fetch_add(wqeNum, std::memory_order_acq_rel);
            return kOk;
        }
    }
    return kFailed;
}

Status InflightNodes::reduceNodeWQE(NodeId nodeId, int wqeNum) {
    int slot = slotOf(nodeId);
    std::lock_guard<std::mutex> lock(slots_[slot].mutex);
    for (auto& node : slots_[slot].nodes) {
        if (node->nodeId == nodeId) {
            int prev = node->wqeNum.fetch_sub(wqeNum, std::memory_order_acq_rel);
            if (prev < wqeNum) {
                node->wqeNum.store(0, std::memory_order_release);
            }
            return kOk;
        }
    }
    return kFailed;
}

void InflightNodes::removeWaiter(int workerId) {
    std::lock_guard<std::mutex> lock(waitMutex_);
    auto it = std::find(waitQueue_.begin(), waitQueue_.end(), workerId);
    if (it != waitQueue_.end()) {
        waitQueue_.erase(it);
    }
}

void InflightNodes::wakeOne() {
    int workerId = -1;
    {
        std::lock_guard<std::mutex> lock(waitMutex_);
        if (!waitQueue_.empty()) {
            workerId = waitQueue_.front();
            waitQueue_.pop_front();
        }
    }
    if (workerId >= 0 && workerId < workerNum_) {
        waitSems_[workerId]->post();
    }
}

} // namespace kvclient
