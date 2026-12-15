// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#ifndef THREAD_SAFE_QUEUE_H
#define THREAD_SAFE_QUEUE_H

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <torch/torch.h>

struct CopyInfo {
    bool needCalKpre;
    uint32_t layerId;
    std::vector<int32_t> locations;
    torch::Tensor ids;
    torch::Tensor srcTensor;
};

class ThreadSafeQueue {
public:
    ThreadSafeQueue();
    ~ThreadSafeQueue() = default;

    ThreadSafeQueue(const ThreadSafeQueue&) = delete;
    ThreadSafeQueue& operator=(const ThreadSafeQueue&) = delete;

    void push(CopyInfo value);
    CopyInfo pop();
    size_t size() const;
    bool empty() const;
    void stop();
    void clear();

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_condVar;
    std::queue<CopyInfo> m_queue;
    std::atomic<bool> m_stopped;
};

#endif