#pragma once

#include <atomic>
#include <thread>
#include "demo/buffer/BufferManager.h"
#include "demo/common/Config.h"
#include "demo/connection/ConnectionManager.h"
#include "demo/transport/TransportProvider.h"

namespace kvclient {

class Transport;

// WriteRspLooper：IO 回包处理线程。
// 扫描 WRGroupBitmap 中已分配的 WRGroup，检查各 WriteRsp 是否到达，通知 CM/BM
// 释放资源并触发结果聚合。
class WriteRspLooper {
public:
    WriteRspLooper(Transport* transport, BufferManager* bufferManager,
                   ConnectionManager* connectionManager, TransportProvider* provider,
                   const IOConfig& ioConfig);

    ~WriteRspLooper();

    void start();
    void stop();

private:
    void run();
    bool scanWRGroup(int wrGroupId);
    void handleTimeout(int wrGroupId);

    Transport* transport_;
    BufferManager* bufferManager_;
    ConnectionManager* connectionManager_;
    TransportProvider* provider_;
    IOConfig ioConfig_;

    int curWRGroupId_ = -1;
    std::atomic<bool> running_{false};
    std::thread thread_;
};

}  // namespace kvclient
