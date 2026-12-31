#pragma once

#include <cstdint>
#include <vector>
#include "demo/common/Types.h"

namespace kvclient {

constexpr int kMaxSGEsPerGroup = 1024;
constexpr int kSGEPayloadSize = 256;
constexpr int kWriteRspPayloadSize = 256;
constexpr int kSendRingBufferReserveBytes = 4096;  // 前 4KB 预留给 SendRingBuffer
constexpr int kMaxRingBuffers = kSendRingBufferReserveBytes / 64;
constexpr int kWRGroupReserveFactor = 4;  // WriteRspBuffer 预留 4 倍 SGEGroup 总数的 WRGroup

// ---------------------------------------------------------------------------
// SendBuffer 共享内存布局（MirrorMem，CPU-RoCE 下 hostAddr == deviceAddr）
//   1 个 SGEGroup = meta + 1024 个 SGE，每个 SGE = meta + payload
// ---------------------------------------------------------------------------
struct SGEHeader {
    uint64_t subBatchId;
    uint64_t writeRspAddr;  // 对应 WriteRsp 的 device 地址（CPU-RoCE 下即 host 地址）
    uint32_t id;            // 在 SGEGroup 里的槽位号
    uint32_t wrGroupId;
    uint32_t wrSlotId;
    uint32_t qpId;
    uint32_t connectionId;
    uint32_t ioNum;
    uint32_t payloadSize;
    uint32_t signaled;
    uint32_t valid;
};

struct SGEBufferRaw {
    SGEHeader meta;
    uint8_t payload[kSGEPayloadSize];
};

struct SGEGroupHeader {
    uint32_t id;
    uint32_t slotNum;
    uint32_t wrGroupId;
    uint32_t sealed;
    uint32_t reserved[4];
};

struct SGEGroupRaw {
    SGEGroupHeader meta;
    SGEBufferRaw sges[kMaxSGEsPerGroup];
};

// ---------------------------------------------------------------------------
// ShareMem 布局：
//   [0, 4KB)          SendRingBuffer（4B * workerNum，按 64B 对齐）
//   [4KB, ...)        WriteRspBuffer（4 * SGEGroupNum 个 WRGroup）
//   1 个 WRGroup = meta + 1024 个 WriteRsp，每个 WriteRsp = meta + payload
// ---------------------------------------------------------------------------
struct WriteRspHeader {
    uint64_t subBatchId;
    uint32_t id;
    uint32_t wrGroupId;
    uint32_t connectionId;
    uint32_t qpId;
    uint32_t ioNum;
    uint32_t status;    // 回包状态，0 表示成功
    uint32_t doneFlag;  // 回包到达标记，由设备/响应方置 1
    uint32_t payloadSize;
    uint32_t reserved;
};

struct WriteRspRaw {
    WriteRspHeader meta;
    uint8_t payload[kWriteRspPayloadSize];
};

struct WRGroupHeader {
    uint32_t id;
    uint32_t slotNum;
    uint32_t sgeGroupId;
    uint32_t reserved0;
    int64_t sendTimeMs;
    uint32_t reserved[4];
};

struct WRGroupRaw {
    WRGroupHeader meta;
    WriteRspRaw rsps[kMaxSGEsPerGroup];
};

// SendRingBuffer 的共享内存元数据（head/tail 由 CPU 与算子核共享）
struct alignas(64) RingBufferShared {
    uint32_t head;             // 算子核/Sender 最近一次完成下发的 SGEGroupId
    uint32_t tail;             // CPU 核最近一次 Seal 的 SGEGroupId
    uint32_t headSeq;          // 已完成下发的 SGEGroup 序号（单调递增，解决回绕歧义）
    uint32_t tailSeq;          // 已 Seal 的 SGEGroup 序号（单调递增）
    uint32_t firstSGEGroupId;  // 归属当前 RingBuffer 的首个 SGEGroupId
    uint32_t lastSGEGroupId;   // 归属当前 RingBuffer 的最后一个 SGEGroupId
    uint32_t groupCount;       // 当前 RingBuffer 的 SGEGroup 槽位数
    uint32_t workerNum;        // worker 总数（SGEGroupId 步长）
    uint32_t reserved[8];
};

static_assert(sizeof(RingBufferShared) == 64, "RingBufferShared must be 64 bytes");

// ---------------------------------------------------------------------------
// Host 侧描述符
// ---------------------------------------------------------------------------
struct WriteRsp;

struct SGEBuffer {
    int id = -1;
    SGEHeader* meta = nullptr;
    uint8_t* payload = nullptr;
    WriteRsp* writeRsp = nullptr;  // 与 SGE 同槽位的 WriteRsp
};

struct SGEGroup {
    int id = -1;
    int curAllocSlot = -1;
    SGEGroupHeader* meta = nullptr;
    std::vector<SGEBuffer> sges;
    int wrGroupId = -1;
    bool sealed = false;
};

struct WriteRsp {
    int id = -1;
    WriteRspHeader* meta = nullptr;
    uint8_t* payload = nullptr;
};

struct WRGroup {
    int id = -1;
    WRGroupHeader* meta = nullptr;
    std::vector<WriteRsp> rsps;
    int sgeGroupId = -1;
    std::vector<uint64_t> rspBitmap;  // 1 表示该槽位回包已处理
    int rspNum = 0;
    bool timeoutTriggered = false;
};

struct RingBuffer {
    int id = -1;
    int firstSGEGroupId = -1;
    int lastSGEGroupId = -1;
    int groupCount = 0;
    RingBufferShared* shared = nullptr;
};

}  // namespace kvclient
