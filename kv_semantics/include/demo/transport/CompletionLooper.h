#pragma once

#include <atomic>
#include <thread>

namespace kvclient {

class Transport;

// CompletionLooper：结果聚合线程。
// 轮询各 Task 的 subTask 下的 subBatchContextList，当某个 subTask 下所有 subBatch 完成时，
// 调用 completeSubTask；如果是最后一个 subTask，则 finalizeTask 返回 Task 结果并释放资源。
class CompletionLooper {
public:
    explicit CompletionLooper(Transport* transport);
    ~CompletionLooper();

    void start();
    void stop();

private:
    void run();

    Transport* transport_;
    std::atomic<bool> running_{false};
    std::thread thread_;
};

}  // namespace kvclient
