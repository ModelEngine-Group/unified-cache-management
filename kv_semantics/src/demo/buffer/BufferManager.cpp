#include "demo/buffer/BufferManager.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

#include "demo/common/AtomicUtil.h"
#include "demo/common/Logger.h"
#include "demo/transport/TransportProvider.h"

namespace kvclient {

namespace {

int alignUp(int value, int alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

} // namespace

Status BufferManager::init(TransportProvider* provider, const IOConfig& ioConfig, int workerNum) {
    if (provider == nullptr || workerNum <= 0 || workerNum > kMaxRingBuffers || ioConfig.maxInflightWqe <= 0) {
        LOG_ERROR("BufferManager init invalid args: workerNum=%d maxInflightWqe=%d", workerNum,
                  ioConfig.maxInflightWqe);
        return kFailed;
    }
    provider_ = provider;
    ioConfig_ = ioConfig;
    workerNum_ = workerNum;

    // SendBuffer 包含的 SGEGroup Num = max.inflight.wqe 按 1024 的整数倍向上对齐（组数）+ 1
    sgGroupNum_ = alignUp(ioConfig.maxInflightWqe, kMaxSGEsPerGroup) / kMaxSGEsPerGroup + 1;
    if (workerNum_ > sgGroupNum_) {
        LOG_ERROR("BufferManager workerNum=%d exceeds sgGroupNum=%d", workerNum_, sgGroupNum_);
        return kFailed;
    }
    // WriteRspBuffer 预留 4 倍 SGEGroup 总数的 WRGroup
    wrGroupNum_ = kWRGroupReserveFactor * sgGroupNum_;

    // 1. 分配 SendBuffer（MirrorMem，host 显式拷贝到 device/HBM）
    size_t sendSize = static_cast<size_t>(sgGroupNum_) * sizeof(SGEGroupRaw);
    Status status = provider_->mallocMem(sendSize, mirrorAddr_, MemType::Mirror);
    if (status != kOk || mirrorAddr_.hostAddr == nullptr) {
        LOG_ERROR("BufferManager malloc mirror mem failed, size=%zu", sendSize);
        return kFailed;
    }
    std::memset(mirrorAddr_.hostAddr, 0, sendSize);

    // 2. 分配 ShareMem（用于 SendRingBuffer + WriteRspBuffer）
    size_t shareSize = kSendRingBufferReserveBytes + static_cast<size_t>(wrGroupNum_) * sizeof(WRGroupRaw);
    status = provider_->mallocMem(shareSize, shareAddr_, MemType::Share);
    if (status != kOk || shareAddr_.hostAddr == nullptr) {
        LOG_ERROR("BufferManager malloc share mem failed, size=%zu", shareSize);
        return kFailed;
    }
    std::memset(shareAddr_.hostAddr, 0, shareSize);

    sendRawBase_ = reinterpret_cast<SGEGroupRaw*>(mirrorAddr_.hostAddr);
    ringSharedBase_ = reinterpret_cast<RingBufferShared*>(shareAddr_.hostAddr);
    wrRawBase_ = reinterpret_cast<WRGroupRaw*>(static_cast<uint8_t*>(shareAddr_.hostAddr) +
                                               kSendRingBufferReserveBytes);

    // 3. 预构建 SGEGroup 描述符（每个 SGEGroup = meta + 1024 个 SGE）
    sgGroups_.resize(sgGroupNum_);
    for (int groupId = 0; groupId < sgGroupNum_; ++groupId) {
        SGEGroupRaw* raw = &sendRawBase_[groupId];
        raw->meta.id = static_cast<uint32_t>(groupId);
        SGEGroup& group = sgGroups_[groupId];
        group.id = groupId;
        group.curAllocSlot = -1;
        group.meta = &raw->meta;
        group.sges.resize(kMaxSGEsPerGroup);
        for (int slot = 0; slot < kMaxSGEsPerGroup; ++slot) {
            SGEBuffer& sge = group.sges[slot];
            sge.id = slot;
            sge.meta = &raw->sges[slot].meta;
            sge.payload = raw->sges[slot].payload;
            sge.writeRsp = nullptr;
        }
    }

    // 4. 预构建 WRGroup 描述符（每个 WRGroup = meta + 1024 个 WriteRsp）
    wrGroups_.resize(wrGroupNum_);
    for (int wrGroupId = 0; wrGroupId < wrGroupNum_; ++wrGroupId) {
        WRGroupRaw* raw = &wrRawBase_[wrGroupId];
        raw->meta.id = static_cast<uint32_t>(wrGroupId);
        WRGroup& wr = wrGroups_[wrGroupId];
        wr.id = wrGroupId;
        wr.meta = &raw->meta;
        wr.rsps.resize(kMaxSGEsPerGroup);
        for (int slot = 0; slot < kMaxSGEsPerGroup; ++slot) {
            WriteRsp& rsp = wr.rsps[slot];
            rsp.id = slot;
            rsp.meta = &raw->rsps[slot].meta;
            rsp.payload = raw->rsps[slot].payload;
        }
        wr.rspBitmap.assign(kMaxSGEsPerGroup / 64, 0);
    }

    // 5. 构建 RingBuffer（每个 worker 一个，SGEGroupId 按 workerNum 取模归属）
    ringBuffers_.resize(workerNum_);
    for (int workerId = 0; workerId < workerNum_; ++workerId) {
        RingBuffer& rb = ringBuffers_[workerId];
        rb.id = workerId;
        rb.firstSGEGroupId = workerId;
        rb.groupCount = (sgGroupNum_ - 1 - workerId) / workerNum_ + 1;
        rb.lastSGEGroupId = workerId + (rb.groupCount - 1) * workerNum_;
        rb.shared = &ringSharedBase_[workerId];
        RingBufferShared* sh = rb.shared;
        sh->head = static_cast<uint32_t>(rb.lastSGEGroupId); // 初始 head/tail 指向回绕前哨
        sh->tail = static_cast<uint32_t>(rb.lastSGEGroupId);
        sh->headSeq = 0;
        sh->tailSeq = 0;
        sh->firstSGEGroupId = static_cast<uint32_t>(rb.firstSGEGroupId);
        sh->lastSGEGroupId = static_cast<uint32_t>(rb.lastSGEGroupId);
        sh->groupCount = static_cast<uint32_t>(rb.groupCount);
        sh->workerNum = static_cast<uint32_t>(workerNum_);
    }

    // 6. WRGroupBitmap：普通内存中 4 * SGEGroupNum 个 bit，1 表示已分配
    size_t wordCount = (static_cast<size_t>(wrGroupNum_) + 63) / 64;
    wrGroupBitmap_.assign(wordCount, 0);
    // 超出 wrGroupNum_ 的 bit 预置为 1，避免被分配
    for (int id = wrGroupNum_; id < static_cast<int>(wordCount * 64); ++id) {
        wrGroupBitmap_[id / 64] |= (1ULL << (id % 64));
    }

    availableInflightWQE_.store(ioConfig.maxInflightWqe, std::memory_order_release);
    LOG_INFO("BufferManager init done: workerNum=%d sgGroupNum=%d wrGroupNum=%d maxInflightWqe=%d", workerNum_,
             sgGroupNum_, wrGroupNum_, ioConfig.maxInflightWqe);
    return kOk;
}

int BufferManager::allocateWRGroupId() {
    for (size_t wordIndex = 0; wordIndex < wrGroupBitmap_.size(); ++wordIndex) {
        uint64_t word = __atomic_load_n(&wrGroupBitmap_[wordIndex], __ATOMIC_RELAXED);
        while (word != ~0ULL) {
            int bit = __builtin_ctzll(~word);
            uint64_t mask = (1ULL << bit);
            if (__atomic_compare_exchange_n(&wrGroupBitmap_[wordIndex], &word, word | mask, false,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                int id = static_cast<int>(wordIndex * 64 + bit);
                if (id < wrGroupNum_) {
                    return id;
                }
                // 理论上不会走到这里（超出范围的 bit 已预置 1），兜底归还
                __atomic_fetch_and(&wrGroupBitmap_[wordIndex], ~mask, __ATOMIC_ACQ_REL);
            }
        }
    }
    return -1;
}

void BufferManager::freeWRGroupId(int wrGroupId) {
    if (wrGroupId < 0 || wrGroupId >= wrGroupNum_) {
        return;
    }
    int wordIndex = wrGroupId / 64;
    int bit = wrGroupId % 64;
    __atomic_fetch_and(&wrGroupBitmap_[wordIndex], ~(1ULL << bit), __ATOMIC_ACQ_REL);
}

Status BufferManager::allocateSGEGroup(int workerId, SGEGroup& group) {
    if (workerId < 0 || workerId >= workerNum_) {
        return kFailed;
    }
    RingBuffer& rb = ringBuffers_[workerId];
    RingBufferShared* sh = rb.shared;
    uint32_t tailSeq = atomicLoadAcquire(&sh->tailSeq);

    // 滞后释放：等待待复用的槽位已被 Sender 处理完成
    while (true) {
        uint32_t headSeq = atomicLoadAcquire(&sh->headSeq);
        if (tailSeq - headSeq < static_cast<uint32_t>(rb.groupCount)) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(1));
    }

    int pos = static_cast<int>(tailSeq % static_cast<uint32_t>(rb.groupCount));
    int sgGroupId = rb.firstSGEGroupId + pos * workerNum_;
    releaseSGEGroup(sgGroupId);

    // 同步分配对应的 WRGroup（WriteRspBuffer 预留 4 倍，等待滞后回包回收）
    int wrGroupId = -1;
    while ((wrGroupId = allocateWRGroupId()) < 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(1));
    }

    SGEGroup& g = sgGroups_[sgGroupId];
    g.id = sgGroupId;
    g.curAllocSlot = 0;
    g.wrGroupId = wrGroupId;
    g.sealed = false;
    g.meta->id = static_cast<uint32_t>(sgGroupId);
    g.meta->wrGroupId = static_cast<uint32_t>(wrGroupId);
    g.meta->slotNum = 0;
    g.meta->sealed = 0;
    for (int slot = 0; slot < kMaxSGEsPerGroup; ++slot) {
        g.sges[slot].writeRsp = &wrGroups_[wrGroupId].rsps[slot];
    }

    WRGroup& wr = wrGroups_[wrGroupId];
    wr.id = wrGroupId;
    wr.sgeGroupId = sgGroupId;
    wr.rspNum = 0;
    wr.timeoutTriggered = false;
    std::fill(wr.rspBitmap.begin(), wr.rspBitmap.end(), 0);
    wr.meta->id = static_cast<uint32_t>(wrGroupId);
    wr.meta->slotNum = 0;
    wr.meta->sgeGroupId = static_cast<uint32_t>(sgGroupId);
    atomicStoreRelease(&wr.meta->sendTimeMs, static_cast<int64_t>(0));

    group = g;
    return kOk;
}

Status BufferManager::allocateSGEBuffer(int sgGroupId, int expectNum, std::vector<SGEBuffer>& buffers) {
    if (sgGroupId < 0 || sgGroupId >= sgGroupNum_ || expectNum <= 0) {
        return kFailed;
    }
    SGEGroup& g = sgGroups_[sgGroupId];
    if (g.curAllocSlot < 0 || g.curAllocSlot >= kMaxSGEsPerGroup) {
        return kFailed;
    }
    int maxAvailable = kMaxSGEsPerGroup - g.curAllocSlot;
    int tmpNum = std::min(expectNum, maxAvailable);
    if (tmpNum <= 0) {
        return kFailed;
    }

    // 占用 inflight WQE；可用数不足时返回失败，由 WorkerLooper 先下发已填充的 SGEGroup 再重试
    if (consumeInflightWQE(tmpNum) != kOk) {
        return kFailed;
    }

    WRGroup& wr = wrGroups_[g.wrGroupId];
    int beginSlot = g.curAllocSlot;
    buffers.clear();
    buffers.reserve(tmpNum);
    for (int i = 0; i < tmpNum; ++i) {
        int slot = beginSlot + i;
        SGEBuffer& sge = g.sges[slot];

        // 初始化 SGE meta / payload
        std::memset(sge.meta, 0, sizeof(SGEHeader));
        sge.meta->id = static_cast<uint32_t>(slot);
        sge.meta->wrGroupId = static_cast<uint32_t>(g.wrGroupId);
        sge.meta->wrSlotId = static_cast<uint32_t>(slot);
        // WriteRspRaw 以 meta 开头，writeRspAddr 指向 WriteRspRaw 首地址（device 地址）
        sge.meta->writeRspAddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sge.writeRsp->meta));
        std::memset(sge.payload, 0, kSGEPayloadSize);

        // 初始化对应 WriteRsp
        WriteRsp* rsp = sge.writeRsp;
        std::memset(rsp->meta, 0, sizeof(WriteRspHeader));
        rsp->meta->id = static_cast<uint32_t>(slot);
        rsp->meta->wrGroupId = static_cast<uint32_t>(g.wrGroupId);
        rsp->meta->doneFlag = 0;
        rsp->meta->status = 0;
        std::memset(rsp->payload, 0, kWriteRspPayloadSize);

        buffers.push_back(sge);
    }

    g.curAllocSlot += tmpNum;
    atomicStoreRelease(&g.meta->slotNum, static_cast<uint32_t>(g.curAllocSlot));
    atomicStoreRelease(&g.meta->wrGroupId, static_cast<uint32_t>(g.wrGroupId));
    atomicStoreRelease(&wr.meta->slotNum, static_cast<uint32_t>(g.curAllocSlot));
    atomicStoreRelease(&wr.meta->sgeGroupId, static_cast<uint32_t>(g.id));

    return (tmpNum == expectNum) ? kOk : kPartial;
}

Status BufferManager::sealSGEGroup(int sgGroupId) {
    if (sgGroupId < 0 || sgGroupId >= sgGroupNum_) {
        return kFailed;
    }
    SGEGroup& g = sgGroups_[sgGroupId];
    if (g.curAllocSlot <= 0) {
        return kFailed;
    }
    g.sealed = true;
    atomicStoreRelease(&g.meta->slotNum, static_cast<uint32_t>(g.curAllocSlot));
    atomicStoreRelease(&g.meta->sealed, 1u);

    WRGroup& wr = wrGroups_[g.wrGroupId];
    atomicStoreRelease(&wr.meta->slotNum, static_cast<uint32_t>(g.curAllocSlot));
    atomicStoreRelease(&wr.meta->sendTimeMs, nowMs());

    // 刷新 RingBuffer tail（滞后占用，下发前才刷新）
    int workerId = sgGroupId % workerNum_;
    RingBuffer& rb = ringBuffers_[workerId];
    RingBufferShared* sh = rb.shared;
    uint32_t tailSeq = atomicLoadRelaxed(&sh->tailSeq);
    atomicStoreRelease(&sh->tail, static_cast<uint32_t>(sgGroupId));
    atomicStoreRelease(&sh->tailSeq, tailSeq + 1);
    return kOk;
}

Status BufferManager::releaseSGEGroup(int sgGroupId) {
    if (sgGroupId < 0 || sgGroupId >= sgGroupNum_) {
        return kFailed;
    }
    SGEGroupRaw* raw = &sendRawBase_[sgGroupId];
    std::memset(&raw->meta, 0, sizeof(SGEGroupHeader));
    raw->meta.id = static_cast<uint32_t>(sgGroupId);
    std::memset(raw->sges, 0, sizeof(raw->sges));

    SGEGroup& g = sgGroups_[sgGroupId];
    g.curAllocSlot = -1;
    g.sealed = false;
    g.wrGroupId = -1;
    return kOk;
}

Status BufferManager::releaseWRGroup(int wrGroupId) {
    if (wrGroupId < 0 || wrGroupId >= wrGroupNum_) {
        return kFailed;
    }
    WRGroupRaw* raw = &wrRawBase_[wrGroupId];
    std::memset(&raw->meta, 0, sizeof(WRGroupHeader));
    raw->meta.id = static_cast<uint32_t>(wrGroupId);
    std::memset(raw->rsps, 0, sizeof(raw->rsps));

    WRGroup& wr = wrGroups_[wrGroupId];
    wr.rspNum = 0;
    wr.sgeGroupId = -1;
    wr.timeoutTriggered = false;
    std::fill(wr.rspBitmap.begin(), wr.rspBitmap.end(), 0);
    freeWRGroupId(wrGroupId);
    return kOk;
}

Status BufferManager::consumeInflightWQE(int num) {
    if (num <= 0) {
        return kFailed;
    }
    int available = availableInflightWQE_.load(std::memory_order_acquire);
    while (true) {
        if (available < num) {
            return kFailed;
        }
        if (availableInflightWQE_.compare_exchange_weak(available, available - num,
                                                        std::memory_order_acq_rel)) {
            return kOk;
        }
    }
}

Status BufferManager::releaseInflightWQE(int num) {
    if (num <= 0) {
        return kFailed;
    }
    availableInflightWQE_.fetch_add(num, std::memory_order_acq_rel);
    return kOk;
}

std::vector<int> BufferManager::getActiveWRGroupIds() const {
    std::vector<int> result;
    for (size_t wordIndex = 0; wordIndex < wrGroupBitmap_.size(); ++wordIndex) {
        uint64_t word = __atomic_load_n(&wrGroupBitmap_[wordIndex], __ATOMIC_ACQUIRE);
        while (word != 0) {
            int bit = __builtin_ctzll(word);
            int id = static_cast<int>(wordIndex * 64 + bit);
            if (id < wrGroupNum_) {
                result.push_back(id);
            }
            word &= (word - 1);
        }
    }
    return result;
}

bool BufferManager::isWRGroupActive(int wrGroupId) const {
    if (wrGroupId < 0 || wrGroupId >= wrGroupNum_) {
        return false;
    }
    uint64_t word = __atomic_load_n(&wrGroupBitmap_[wrGroupId / 64], __ATOMIC_ACQUIRE);
    return (word & (1ULL << (wrGroupId % 64))) != 0;
}

WRGroup& BufferManager::getWRGroup(int wrGroupId) {
    return wrGroups_[wrGroupId];
}

WriteRsp& BufferManager::getWriteRsp(int wrGroupId, int slot) {
    return wrGroups_[wrGroupId].rsps[slot];
}

bool BufferManager::isRspProcessed(int wrGroupId, int slot) const {
    const WRGroup& wr = wrGroups_[wrGroupId];
    return (wr.rspBitmap[slot / 64] & (1ULL << (slot % 64))) != 0;
}

void BufferManager::markRspProcessed(int wrGroupId, int slot) {
    WRGroup& wr = wrGroups_[wrGroupId];
    uint64_t mask = (1ULL << (slot % 64));
    if ((wr.rspBitmap[slot / 64] & mask) == 0) {
        wr.rspBitmap[slot / 64] |= mask;
        ++wr.rspNum;
    }
}

int BufferManager::getRspNum(int wrGroupId) const {
    return wrGroups_[wrGroupId].rspNum;
}

int BufferManager::getSlotNum(int wrGroupId) const {
    const WRGroup& wr = wrGroups_[wrGroupId];
    return static_cast<int>(atomicLoadAcquire(&wr.meta->slotNum));
}

int64_t BufferManager::getSendTimeMs(int wrGroupId) const {
    const WRGroup& wr = wrGroups_[wrGroupId];
    return atomicLoadAcquire(&wr.meta->sendTimeMs);
}

} // namespace kvclient
