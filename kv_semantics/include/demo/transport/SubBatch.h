#pragma once

#include <atomic>
#include <cstdint>
#include <vector>
#include "demo/common/Types.h"
#include "demo/task/SubTaskQueue.h"

namespace kvclient {

// SubBatch：每个 batchIO 叫 subBatch，对应一个 SGE / WQE。
// 记录 sendBuffer 的地址（SGE slot）、writeRsp 地址、QP 指针/ID，以及覆盖的 subTask key 片段。
class SubBatch {
public:
    uint64_t id = 0;
    int sgeGroupId = -1;
    int sgeId = -1;
    int wrGroupId = -1;
    int wrSlotId = -1;
    ConnectionId connectionId = kInvalidConnectionId;
    QPId qpId = kInvalidQPId;
    int ioNum = 0;
    bool signaled = false;

    // 一个 subBatch 可以合并多个 subTask 的 key 片段（合批）
    std::vector<SubTaskPart> parts;

    std::atomic<bool> completed{false};
    std::atomic<uint32_t> status{0};

    // 回包完成后：把每个 IO 的结果回填到 entryStatus 视图，并通知各 subTask 完成一个 batch
    void complete(uint32_t responseStatus);
};

}  // namespace kvclient
