#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>
#include "demo/buffer/BufferStructures.h"
#include "demo/common/Config.h"
#include "demo/common/Types.h"

namespace kvclient {

class TransportProvider;

// BufferManager：每个 KVClient 一个实例，负责 SendBuffer、WriteRspBuffer 的资源分配管理。
class BufferManager {
public:
    BufferManager() = default;
    ~BufferManager() = default;

    Status init(TransportProvider* provider, const IOConfig& ioConfig, int workerNum);

    // ---------------- 设计文档定义的接口 ----------------
    // 给指定 worker 预分配一个 SGEGroup，同步分配对应的 WRGroup
    Status allocateSGEGroup(int workerId, SGEGroup& group);

    // 批量分配多个 SGE buffer，同步分配对应的 WriteRsp
    // 返回 0=分配成功；-1=分配失败；1=部分成功
    Status allocateSGEBuffer(int sgGroupId, int expectNum, std::vector<SGEBuffer>& buffers);

    // 滞后占用：要下发前才刷新 tail
    Status sealSGEGroup(int sgGroupId);

    // 滞后释放：在要复用写入时才释放
    Status releaseSGEGroup(int sgGroupId);

    // 滞后释放：在所有 WriteRsp 都回包/超时才释放
    Status releaseWRGroup(int wrGroupId);

    // 占用/释放可用的 inflightWQE 数
    Status consumeInflightWQE(int num);
    Status releaseInflightWQE(int num);

    int availableInflightWQE() const { return availableInflightWQE_.load(); }

    // ---------------- WriteRspLooper 访问接口 ----------------
    std::vector<int> getActiveWRGroupIds() const;
    bool isWRGroupActive(int wrGroupId) const;
    WRGroup& getWRGroup(int wrGroupId);
    WriteRsp& getWriteRsp(int wrGroupId, int slot);
    bool isRspProcessed(int wrGroupId, int slot) const;
    void markRspProcessed(int wrGroupId, int slot);
    int getRspNum(int wrGroupId) const;
    int getSlotNum(int wrGroupId) const;
    int64_t getSendTimeMs(int wrGroupId) const;

    const MemAddr& mirrorAddr() const { return mirrorAddr_; }
    const MemAddr& shareAddr() const { return shareAddr_; }

    int sgGroupNum() const { return sgGroupNum_; }
    int wrGroupNum() const { return wrGroupNum_; }
    int workerNum() const { return workerNum_; }

private:
    int allocateWRGroupId();
    void freeWRGroupId(int wrGroupId);

    TransportProvider* provider_ = nullptr;
    IOConfig ioConfig_;
    int workerNum_ = 0;
    int sgGroupNum_ = 0;
    int wrGroupNum_ = 0;

    MemAddr mirrorAddr_;
    MemAddr shareAddr_;
    SGEGroupRaw* sendRawBase_ = nullptr;
    WRGroupRaw* wrRawBase_ = nullptr;
    RingBufferShared* ringSharedBase_ = nullptr;

    std::vector<RingBuffer> ringBuffers_;
    std::vector<SGEGroup> sgGroups_;
    std::vector<WRGroup> wrGroups_;

    // WRGroupBitmap：普通内存中 4 * SGEGroupNum 个 bit
    std::vector<uint64_t> wrGroupBitmap_;

    std::atomic<int> availableInflightWQE_{0};
};

}  // namespace kvclient
