#pragma once

#include <cstdint>

namespace kvclient {

// [IOConfig] 配置项
struct IOConfig {
    int sendCoreNum = 1;              // io.send.core.num
    int prepareCoresPerSendCore = 2;  // io.prepare.cores.per.send.core
    int responseCoreNum = 1;          // io.response.core.num
    int batchIoNum = 16;              // batch.io.num
    int maxInflightWqe = 8192;        // max.inflight.wqe
    int maxInflightNode = 32;         // max.inflight.node，-1 代表无限制
    int sendCoreNumaNode = -1;        // send.core.numa.node
    int sendTimeoutMs = 1000;         // io.send.timeout.ms
    int busyDurationMs = 1000;        // busy.duration.s

    int workerNum() const { return sendCoreNum * prepareCoresPerSendCore; }
};

// [ConnectionConfig] 配置项
struct ConnectionConfig {
    int qpNum = 8;                  // qp.num
    int qpMaxInflightIo = 256;      // qp.max.inflight.io
    int priority = 3;               // priority
    int rdmaTimeoutMs = 1000;       // rdma.timeout.ms
    int rdmaRetryTime = 7;          // rdma.retry.time
    int tos = 104;                  // tos
    int keepAliveTimeoutS = 5;      // keepalive.timeout.s
    int keepAliveIntervalMs = 100;  // keepalive.interval.ms
};

struct TransportConfig {
    IOConfig io;
    ConnectionConfig conn;
    int adminQpNum = 0;  // 仅 M900 需要 AdminQP，建链时由配置确定
};

}  // namespace kvclient
