#pragma once

#include <cstddef>
#include "demo/buffer/BufferStructures.h"
#include "demo/common/Config.h"
#include "demo/common/Types.h"

namespace kvclient {

// TransportProvider：插拔式硬件平台算子抽象。
// 控制面传输抽象层，屏蔽不同算子间的实现差异（CPU-RoCE / NPU-RoCE / FAKE ...）。
class TransportProvider {
public:
    virtual ~TransportProvider() = default;

    // 初始化资源（CPU-RoCE：初始化 SenderLooper、CQELooper）
    virtual Status init(const TransportConfig& config) = 0;

    // 建链 / 断链
    virtual Status createConnection(ConnectionId connectionId, const IPConfig& src,
                                    const IPConfig& dst, NodeType nodeType, int qpNum,
                                    int adminQpNum) = 0;
    virtual Status deleteConnection(ConnectionId connectionId) = 0;

    // 内存申请：Mirror（host/device 各一份，需要显式拷贝）/ Share（host/device 共同可见）
    virtual Status mallocMem(size_t size, MemAddr& addr, MemType type) = 0;

    // 下发一个封存好的 SGEGroup
    virtual void asyncSend(const SGEGroup& group, const MemAddr& mirrorAddr,
                           const MemAddr& shareAddr) = 0;

    // QP 异常时异步将 QP 置为 error（对应 ibv_modify_qp / hccl 相关接口）
    virtual void modifyQPError(ConnectionId connectionId, QPId qpId)
    {
        (void)connectionId;
        (void)qpId;
    }
};

}  // namespace kvclient
