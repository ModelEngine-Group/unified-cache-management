/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */

// Shard 3 DT：attempt 重试路由（BUSY 原链 / FAILOVER 换链 / RA）、退避计算、
// 双层 Deadline、迟到 CQE、PrepareRetryRequest 的一致性。
//
// 测试因子分解：
//   F1 错误类别   ∈ {CQE_RESOURCE_BUSY, CQE_WRITE_FAULT, ENTRY_RETRY_ADVISED,
//                     CQE_IO_TIMEOUT(attempt), CQE_KEY_NOT_EXIST(query miss)}
//   F2 重试预算   ∈ {M/N 边界 0, 1, 2, 耗尽}
//   F3 退避       ∈ {busy 增长型指数 min(max, base*2^(k-1)), 换链无退避}
//   F4 Deadline   ∈ {attempt 内超时, 任务总 Deadline 未发/挂起重试}
//   F5 迟到响应   ∈ {Channel 排空后到达的响应}
// 断言面：pendingRetryCategory / busyRetries / attemptedChannels / retryAt /
//         原始错误保留 / SQE CID+响应Buffer 同步 / Channel 健康记账。

#include <atomic>
#include <chrono>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <vector>
#define private public
#include "task/trans_task_executor.h"
#undef private
#include "conn/connection_internal.h"
#include "conn/connection_manager.h"
#include "trans_provider.h"

namespace kv::test {
namespace {

constexpr std::size_t kTestBufferSlotSize = 512;
constexpr std::size_t kTestBufferSlotNum = 64;

// 遵守 DeleteConnections 排空契约的可编程发送桩：只记账，不产生写回。
// CQE 内容由测试直接写入 flag buffer（控制响应时序与内容）。
class ScriptedSendProvider : public TransProvider {
public:
    std::atomic<int> createCount{0};
    std::atomic<int> deleteCount{0};
    std::atomic<int> sendCallCount{0};

    Status CreateConnection(const std::string&, const std::string&, uint32_t, uint32_t qpNum,
                            uint32_t, std::vector<ConnectionHandle>& handles) override
    {
        const auto sequence = createCount.fetch_add(1) + 1;
        handles.clear();
        for (std::uint32_t i = 0; i < qpNum; ++i) {
            handles.push_back(
                reinterpret_cast<ConnectionHandle>(static_cast<uintptr_t>(sequence * 100 + i + 1)));
        }
        return Status::OK();
    }

    std::vector<Status> DeleteConnections(const std::vector<ConnectionHandle>& handles) override
    {
        deleteCount.fetch_add(static_cast<int>(handles.size()));
        return std::vector<Status>(handles.size(), Status::OK());
    }

    std::vector<Status> Send(const std::vector<TransProvider::SendIoBatch>& batches, uint32_t,
                             uint32_t) override
    {
        sendCallCount.fetch_add(1);
        // 默认逐 batch 返回 OK（发送同步成功）；响应内容仍由测试写 CQE 控制。
        return std::vector<Status>(batches.size(), Status::OK());
    }

    Status RegisterMemory(const std::vector<RegisterMemoryDesc>&,
                          std::vector<MRHandle>& handles) override
    {
        handles.push_back(reinterpret_cast<MRHandle>(static_cast<uintptr_t>(1)));
        return Status::OK();
    }
    std::vector<Status> UnregisterMemory(const std::vector<UnregisterMemoryDesc>&) override
    {
        return {};
    }
    Status AllocThread(uint32_t, const std::vector<uint32_t>&, std::vector<ThreadHandle>&) override
    {
        return Status::OK();
    }
    std::vector<Status> FreeThread(const std::vector<ThreadHandle>&) override { return {}; }
    Status GetMemTokenId(MRHandle, uint32_t& tokenId) override
    {
        tokenId = 1;
        return Status::OK();
    }
};

TransportConfig MakeExecutorConfig(std::uint32_t busyRetryCount, std::uint32_t failoverRetryCount)
{
    TransportConfig config;
    config.retry.busyRetryCount = busyRetryCount;
    config.retry.busyRetryBackoffBaseMs = 1;
    config.retry.busyRetryBackoffMaxMs = 100;
    config.retry.failoverRetryCount = failoverRetryCount;
    config.retry.taskTimeoutMs = 5000;
    config.retry.attemptTimeoutMs = 100;
    config.maxErrorCount = 1;  // 基线 X 阈值（legacy 字段）
    return config;
}

NodeEndpoint MakeEndpoint(const std::string& ip)
{
    NodeEndpoint ep;
    ep.ip = ip;
    ep.port = 16666;
    return ep;
}

}  // namespace

class TransportTaskExecutorRetryTest : public ::testing::Test {
protected:
    // 显式参数化 SetUp：每个用例自行声明组数/预算。
    void SetupEnvironment(std::uint32_t groupCount, std::uint32_t qpNum,
                          std::uint32_t busyRetryCount, std::uint32_t failoverRetryCount)
    {
        // 注意：executor 的 transProvider_ 是引用成员，必须绑定到稳定存在的
        // shared_ptr<TransProvider>（基类句柄），避免派生->基类转换临时量悬垂。
        provider_ = std::make_shared<ScriptedSendProvider>();
        config_ = MakeExecutorConfig(busyRetryCount, failoverRetryCount);
        connManager_ =
            std::make_unique<ConnectionManager>(*provider_, "", 5000, config_.maxErrorCount);
        for (std::uint32_t index = 0; index < groupCount; ++index) {
            ASSERT_TRUE(
                connManager_->AddGroup(MakeEndpoint("10.0.0." + std::to_string(index + 1)), qpNum)
                    .ok());
        }
        executor_ = std::make_unique<TransportTaskExecutor>(config_, provider_, connManager_);
        auto status = executor_->sendBufferManager_.Init("test send buffer", MemoryType::HOST,
                                                         kTestBufferSlotSize, kTestBufferSlotNum);
        ASSERT_TRUE(status.ok()) << status.message;
        status = executor_->flagBufferManager_.Init("test flag buffer", MemoryType::HOST,
                                                    kTestBufferSlotSize, kTestBufferSlotNum);
        ASSERT_TRUE(status.ok()) << status.message;
        status = executor_->RegisterBufferMemory(executor_->sendBufferManager_,
                                                 executor_->sendBufferMrHandle_);
        ASSERT_TRUE(status.ok()) << status.message;
        status = executor_->RegisterBufferMemory(executor_->flagBufferManager_,
                                                 executor_->flagBufferMrHandle_);
        ASSERT_TRUE(status.ok()) << status.message;
    }

    void TearDown() override
    {
        if (executor_) { (void)executor_->Shutdown(); }
        if (connManager_) { (void)connManager_->Shutdown(); }
    }

    // 构造 INFLIGHT 任务：subBatch 已在 channel 上发送（flag buffer 已分配）。
    TransportTaskPtr MakeInFlightTask(std::size_t subBatchCount = 1,
                                      AsuOpType opType = AsuOpType::BATCH_STORE)
    {
        auto task = std::make_shared<TransportTask>();
        task->state.store(TransportTaskState::INFLIGHT, std::memory_order_release);
        task->deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        task->subBatchContexts->resize(subBatchCount);
        std::uint16_t nextCid = 100;
        for (auto& subBatchContext : *task->subBatchContexts) {
            subBatchContext.opType = opType;
            subBatchContext.cid = nextCid++;  // 非 0 才会被 Poll 匹配
            subBatchContext.entryStatus.assign(1, Status::OK());
            subBatchContext.channel = connManager_->SelectConnection();
            if (subBatchContext.channel == nullptr) { return nullptr; }
            // 保留可重打包的合法原始请求（类型与 opType 匹配，字段满足协议校验）。
            if (opType == AsuOpType::KEEP_ALIVE) {
                auto request = std::make_shared<KvKeepAliveRequest>();
                request->rflag = true;
                request->response_buffer_addr = 0x1000;
                request->response_mr_key = 1;
                subBatchContext.request = std::move(request);
            } else {
                auto request = std::make_shared<KvBatchStoreRequest>();
                request->batch_number = 1;
                request->rflag = true;
                KvBatchStoreEntry requestEntry;
                requestEntry.key = BinaryKey{std::byte{1}};
                requestEntry.buffer_addr = 0x1000;
                requestEntry.mr_key = 1;
                requestEntry.length = 512;  // 协议要求 512B 对齐
                request->entries.push_back(requestEntry);
                subBatchContext.request = std::move(request);
            }
            const auto bufferStatus =
                executor_->flagBufferManager_.Allocate(64, subBatchContext.flagBuffer);
            if (!bufferStatus.ok()) { return nullptr; }
            subBatchContext.attemptDeadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        }
        task->InitializeRemainingSubBatchCount();
        return task;
    }

    // 向 subBatch 的响应缓冲写入指定 raw CQE 状态（0=OK）。
    void WriteCqe(TransportSubBatchContext& subBatchContext, std::uint32_t rawStatus)
    {
        auto* cqe = reinterpret_cast<std::uint32_t*>(subBatchContext.flagBuffer.local_addr);
        cqe[3] = subBatchContext.cid | (rawStatus << 17);
    }

    // 基类句柄：executor 的引用成员必须绑定到稳定对象（见 SetupEnvironment 注释）。
    std::shared_ptr<TransProvider> provider_;
    TransportConfig config_;
    std::unique_ptr<ConnectionManager> connManager_;
    std::unique_ptr<TransportTaskExecutor> executor_;
};

// ─── F1+F3: CQE_RESOURCE_BUSY → 原链重试，增长型退避，耗尽保留原始错误 ───

TEST_F(TransportTaskExecutorRetryTest, BusyRetriesOnSameChannelThenKeepsOriginalError)
{
    SetupEnvironment(1, 1, /*busyRetryCount=*/2, /*failoverRetryCount=*/0);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto channel = sb.channel;
    WriteCqe(sb, 0x731);  // CQE_RESOURCE_BUSY

    executor_->Poll(task);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::BUSY);
    EXPECT_EQ(sb.busyRetries, 1u);
    // 原链身份由 retryChannel 承载；channel 随 attempt 释放置空
    // （一次 attempt 恰好配对一次 acquire/release，终态路径不得二次释放）。
    EXPECT_EQ(sb.retryChannel.get(), channel.get());
    EXPECT_EQ(sb.channel.get(), nullptr);
    EXPECT_EQ(channel->GetErrorCount(), 0u);  // busy 不记失败
    EXPECT_EQ(channel->GetState(), ChannelState::ACTIVE);
    EXPECT_EQ(sb.status.code, StatusCode::CQE_RESOURCE_BUSY);
    // 失败 attempt 的资源已释放（等待退避，不占 Slot）。
    EXPECT_EQ(sb.flagBuffer.slot_index, UINT32_MAX);

    // 退避窗口未到：不启动新 attempt。
    EXPECT_FALSE(executor_->HasRetryWork(task));
    sb.retryAt = std::chrono::steady_clock::now();  // DT 直接推进退避时钟
    EXPECT_TRUE(executor_->HasRetryWork(task));

    const auto firstCid = sb.cid;
    executor_->ExecuteRetry(task);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::NONE);  // 发送前复位
    EXPECT_NE(sb.cid, firstCid);                              // 新 CID
    EXPECT_EQ(sb.channel.get(), channel.get());               // 仍是原链
    EXPECT_EQ(channel->GetInflightCount(), 1u);
    ASSERT_NE(sb.flagBuffer.slot_index, UINT32_MAX);

    // 第二次 busy：busyRetries=2，仍在预算内挂起。
    WriteCqe(sb, 0x731);
    executor_->Poll(task);
    EXPECT_EQ(sb.busyRetries, 2u);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::BUSY);

    // 第三次 busy：M=2 耗尽，最终 Busy 不换链，保留原始错误。
    sb.retryAt = std::chrono::steady_clock::now();
    executor_->ExecuteRetry(task);
    WriteCqe(sb, 0x731);
    executor_->Poll(task);
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_EQ(sb.status.code, StatusCode::CQE_RESOURCE_BUSY);
    EXPECT_EQ(sb.entryStatus[0].code, StatusCode::CQE_RESOURCE_BUSY);
    EXPECT_EQ(channel->GetErrorCount(), 0u);  // 全程不记链路失败
}

// ─── F1+F2: 链路故障换链，排除已试 Channel，N 次耗尽保留原始错误 ───

TEST_F(TransportTaskExecutorRetryTest, LinkFailureFailoversExcludingAttemptedChannels)
{
    SetupEnvironment(3, 1, /*busyRetryCount=*/0, /*failoverRetryCount=*/2);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto firstChannel = sb.channel;
    WriteCqe(sb, 0x280);  // CQE_WRITE_FAULT

    executor_->Poll(task);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::LINK_FAILURE);
    EXPECT_TRUE(executor_->HasRetryWork(task));  // 换链无退避
    ASSERT_EQ(sb.attemptedChannels.size(), std::size_t{1});
    EXPECT_EQ(sb.attemptedChannels[0].get(), firstChannel.get());
    // X=1：故障链路已记账排空；挂起重试释放 inflight 归零后按恢复状态机
    // DRAINING -> FAILED（整组恢复由恢复循环接管）。
    EXPECT_EQ(firstChannel->GetState(), ChannelState::FAILED);

    executor_->ExecuteRetry(task);
    ASSERT_NE(sb.channel.get(), firstChannel.get());  // 排除已试 Channel
    auto secondChannel = sb.channel;
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::NONE);  // 已复位并发出新 attempt
    ASSERT_NE(sb.flagBuffer.slot_index, UINT32_MAX);

    WriteCqe(sb, 0x280);
    executor_->Poll(task);
    ASSERT_EQ(sb.attemptedChannels.size(), std::size_t{2});
    EXPECT_EQ(sb.attemptedChannels[1].get(), secondChannel.get());

    executor_->ExecuteRetry(task);
    WriteCqe(sb, 0x280);
    executor_->Poll(task);
    // N=2 耗尽：不再换链，保留原始错误（CQE_WRITE_FAULT）。
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_EQ(sb.status.code, StatusCode::CQE_WRITE_FAULT);
    EXPECT_EQ(sb.entryStatus[0].code, StatusCode::CQE_WRITE_FAULT);
    ASSERT_EQ(sb.attemptedChannels.size(), std::size_t{3});
    EXPECT_TRUE(task->Done());
}

// ─── F1: ENTRY_RETRY_ADVISED → 换链无退避、不降载、不记失败 ───

TEST_F(TransportTaskExecutorRetryTest, RetryAdvisedFailoversImmediatelyWithoutAccounting)
{
    SetupEnvironment(2, 1, 0, 1);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto firstChannel = sb.channel;
    // RA 只存在于逐条目表达场景：CQE_CHECK_RESULT_BUFFER + 结果缓冲携带 RA(0x01)。
    WriteCqe(sb, 0x732);
    auto* cqe = reinterpret_cast<std::uint32_t*>(sb.flagBuffer.local_addr);
    cqe[4] = 0x1;  // entry0 结果 = 0x01（ENTRY_RETRY_ADVISED）

    executor_->Poll(task);
    EXPECT_EQ(sb.entryStatus[0].code, StatusCode::ENTRY_RETRY_ADVISED);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::LINK_FAILURE);
    EXPECT_TRUE(executor_->HasRetryWork(task));                 // 无退避
    EXPECT_EQ(firstChannel->GetErrorCount(), 0u);               // RA 不记失败
    EXPECT_EQ(firstChannel->GetState(), ChannelState::ACTIVE);  // 不排空不降载

    const auto oldCid = sb.cid;
    executor_->ExecuteRetry(task);
    EXPECT_NE(sb.channel.get(), firstChannel.get());
    EXPECT_NE(sb.cid, oldCid);
}

// ─── F4: attempt 内无响应超时 → 合成 CQE_IO_TIMEOUT 按链路故障换链 ───

TEST_F(TransportTaskExecutorRetryTest, AttemptTimeoutSynthesizesIoTimeoutAndFailovers)
{
    SetupEnvironment(2, 1, 0, 1);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto firstChannel = sb.channel;
    sb.attemptDeadline = std::chrono::steady_clock::now();  // attempt 已到期，无 CQE

    executor_->Poll(task);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::LINK_FAILURE);
    EXPECT_EQ(sb.status.code, StatusCode::CQE_IO_TIMEOUT);
    EXPECT_EQ(sb.entryStatus[0].code, StatusCode::CQE_IO_TIMEOUT);
    EXPECT_EQ(firstChannel->GetState(), ChannelState::FAILED);  // X=1 排空，归零后迁移

    executor_->ExecuteRetry(task);
    EXPECT_NE(sb.channel.get(), firstChannel.get());
    ASSERT_NE(sb.flagBuffer.slot_index, UINT32_MAX);  // 新 attempt 已就位
}

// ─── F5: Channel 排空后到达的响应 → 合成 IO_TIMEOUT，不以旧响应裁决 ───

TEST_F(TransportTaskExecutorRetryTest, LateCqeOnDrainedChannelIsIsolated)
{
    SetupEnvironment(2, 1, 0, 1);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto firstChannel = sb.channel;
    WriteCqe(sb, 0x00);            // 响应已写好（看似成功）
    firstChannel->MarkForDrain();  // 链路已被排空（迟到场景）

    executor_->Poll(task);
    // 迟到响应隔离：即使 CQE 已到也合成 IO_TIMEOUT，不采用旧响应裁决。
    EXPECT_EQ(sb.status.code, StatusCode::CQE_IO_TIMEOUT);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::LINK_FAILURE);
    EXPECT_NE(sb.entryStatus[0].code, StatusCode::OK);
}

// ─── F4: 任务总 Deadline 到期：挂起重试不再启动新 attempt，未完成 Entry=TIMEOUT ───

TEST_F(TransportTaskExecutorRetryTest, TaskDeadlineStopsNewAttemptsAndTimesOutUnsent)
{
    SetupEnvironment(1, 1, 1, 1);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto channel = sb.channel;
    WriteCqe(sb, 0x731);  // busy 挂起
    executor_->Poll(task);
    ASSERT_EQ(sb.pendingRetryCategory, RetryCategory::BUSY);

    task->deadline = std::chrono::steady_clock::now();  // 总 Deadline 到期
    sb.retryAt = std::chrono::steady_clock::now();

    EXPECT_FALSE(executor_->HasRetryWork(task));  // 不再启动新 attempt
    executor_->ExecuteRetry(task);
    EXPECT_NE(sb.pendingRetryCategory, RetryCategory::NONE);  // 仍挂起（未被驱动）

    executor_->Poll(task);
    // 未发超时：TIMEOUT 终结，不换链不记失败。
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_EQ(sb.status.code, StatusCode::TIMEOUT);
    EXPECT_EQ(sb.entryStatus[0].code, StatusCode::TIMEOUT);
    EXPECT_EQ(channel->GetErrorCount(), 0u);
    EXPECT_TRUE(task->Done());
    EXPECT_EQ(task->finalStatus.code, StatusCode::TIMEOUT);
}

// ─── F1: query miss 正常完成，不重试不记失败 ───

TEST_F(TransportTaskExecutorRetryTest, QueryMissCompletesWithoutRetry)
{
    SetupEnvironment(1, 1, 1, 1);
    auto task = MakeInFlightTask(1, AsuOpType::QUERY);
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto channel = sb.channel;
    WriteCqe(sb, 0x701);  // CQE_KEY_NOT_EXIST：QUERY 下为 query miss

    executor_->Poll(task);
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::NONE);
    EXPECT_EQ(channel->GetErrorCount(), 0u);
    EXPECT_EQ(channel->GetState(), ChannelState::ACTIVE);
    EXPECT_TRUE(task->Done());
}

// ─── PrepareRetryRequest：CID 与响应 Buffer/MR 同步更新 ───

TEST_F(TransportTaskExecutorRetryTest, PrepareRetryRequestSyncsCidAndResponseBuffer)
{
    SetupEnvironment(2, 1, 0, 1);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    WriteCqe(sb, 0x716);  // CQE_IO_TIMEOUT 链路故障
    executor_->Poll(task);
    ASSERT_EQ(sb.pendingRetryCategory, RetryCategory::LINK_FAILURE);

    const auto oldCid = sb.cid;
    auto* request = static_cast<KvBatchStoreRequest*>(sb.request.get());
    const auto oldResponseAddr = request->response_buffer_addr;

    executor_->ExecuteRetry(task);

    EXPECT_NE(sb.cid, oldCid);
    ASSERT_NE(sb.flagBuffer.slot_index, UINT32_MAX);
    EXPECT_EQ(request->cid, sb.cid);                                      // SQE 中的 CID 已同步
    EXPECT_EQ(request->response_buffer_addr, sb.flagBuffer.device_addr);  // 响应 Buffer 同步
    EXPECT_EQ(request->response_mr_key, sb.flagBuffer.tokenId);
    EXPECT_NE(request->response_buffer_addr, oldResponseAddr);
    ASSERT_NE(sb.sendSge.slot_index, UINT32_MAX);  // SQE 已重打包进新 Slot
}

// ─── F2 边界：M=0（关闭 BUSY 重试）───

TEST_F(TransportTaskExecutorRetryTest, ZeroBusyRetryBudgetKeepsBusyErrorImmediately)
{
    SetupEnvironment(1, 1, /*busyRetryCount=*/0, 0);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto channel = sb.channel;  // 终态会释放 channel 引用，先捕获
    WriteCqe(sb, 0x731);

    executor_->Poll(task);
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_EQ(sb.status.code, StatusCode::CQE_RESOURCE_BUSY);
    EXPECT_EQ(sb.entryStatus[0].code, StatusCode::CQE_RESOURCE_BUSY);
    EXPECT_EQ(channel->GetErrorCount(), 0u);  // busy 全程不记链路失败
    EXPECT_EQ(channel->GetState(), ChannelState::ACTIVE);
}

// ─── F2 边界：N=0（关闭换链）───

TEST_F(TransportTaskExecutorRetryTest, ZeroFailoverBudgetKeepsLinkErrorImmediately)
{
    SetupEnvironment(2, 1, 0, /*failoverRetryCount=*/0);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    WriteCqe(sb, 0x716);  // CQE_IO_TIMEOUT

    executor_->Poll(task);
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_EQ(sb.status.code, StatusCode::CQE_IO_TIMEOUT);
    EXPECT_TRUE(task->Done());
}

// ─── F2 混合类别边界：BUSY 与链路故障交替，预算独立单调、总有界 ───
// 防回归：类别振荡不得逃逸预算记账（每 attempt 恰好消耗 busyRetries 或
// attemptedChannels 之一；鸽笼保证总重试 <= M+N，不会重试到超时）。
TEST_F(TransportTaskExecutorRetryTest, MixedCategoryErrorsDrainIndependentBudgetsTerminally)
{
    SetupEnvironment(3, 1, /*busyRetryCount=*/2, /*failoverRetryCount=*/2);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];

    // 交替序列：BUSY -> LINK_FAILURE -> BUSY -> LINK_FAILURE -> BUSY。

    // 第 1 次 BUSY：busyRetries=1，原链重试。
    WriteCqe(sb, 0x731);
    executor_->Poll(task);
    ASSERT_EQ(sb.pendingRetryCategory, RetryCategory::BUSY);
    sb.retryAt = std::chrono::steady_clock::now();  // DT 直接推进退避时钟
    executor_->ExecuteRetry(task);

    // 第 2 次 链路故障：attempted=1，换链（跨组优先）。
    WriteCqe(sb, 0x280);
    executor_->Poll(task);
    ASSERT_EQ(sb.pendingRetryCategory, RetryCategory::LINK_FAILURE);
    executor_->ExecuteRetry(task);

    // 第 3 次 BUSY：busyRetries=2，仍 <= M。
    WriteCqe(sb, 0x731);
    executor_->Poll(task);
    ASSERT_EQ(sb.pendingRetryCategory, RetryCategory::BUSY);
    EXPECT_EQ(sb.busyRetries, 2u);
    sb.retryAt = std::chrono::steady_clock::now();
    executor_->ExecuteRetry(task);

    // 第 4 次 链路故障：attempted=2，仍 <= N。
    WriteCqe(sb, 0x280);
    executor_->Poll(task);
    ASSERT_EQ(sb.pendingRetryCategory, RetryCategory::LINK_FAILURE);
    EXPECT_EQ(sb.attemptedChannels.size(), std::size_t{2});
    executor_->ExecuteRetry(task);

    // 第 5 次 BUSY：busyRetries(2) >= M(2) —— 任一预算耗尽即终止，
    // 不无限重试到超时；保留该次的原始错误（非笼统 TIMEOUT）。
    WriteCqe(sb, 0x731);
    executor_->Poll(task);
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_EQ(sb.status.code, StatusCode::CQE_RESOURCE_BUSY);
    EXPECT_EQ(sb.entryStatus[0].code, StatusCode::CQE_RESOURCE_BUSY);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::NONE);
    EXPECT_TRUE(task->Done());

    // 总尝试数 = 1 初始 + M(2) 原链 + N(2) 换链 = 5：重试发送恰 4 次。
    EXPECT_EQ(static_cast<ScriptedSendProvider*>(provider_.get())->sendCallCount.load(), 4);
}

// 事实驱动（entry 表达契约）：服务端为 BATCH 返回确认缓冲（umbrella 状态）
// 且逐条目 bit 全 0（全成功）时必须正常完成——不误判失败、不触发重试、
// 不记链路失败。
TEST_F(TransportTaskExecutorRetryTest, FullySuccessfulBatchWithResultBufferCompletesWithoutRetry)
{
    SetupEnvironment(1, 1, 1, 1);
    auto task = MakeInFlightTask(1, AsuOpType::BATCH_STORE);
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto channel = sb.channel;
    WriteCqe(sb, 0x732);  // CQE_CHECK_RESULT_BUFFER
    auto* cqe = reinterpret_cast<std::uint32_t*>(sb.flagBuffer.local_addr);
    cqe[4] = 0;  // 4-bit 条目结果全 0：全部 OK

    executor_->Poll(task);

    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_TRUE(sb.status.ok());
    ASSERT_EQ(sb.entryStatus.size(), std::size_t{1});
    EXPECT_TRUE(sb.entryStatus[0].ok());
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::NONE);
    EXPECT_EQ(channel->GetErrorCount(), 0u);
    EXPECT_EQ(channel->GetState(), ChannelState::ACTIVE);
    EXPECT_TRUE(task->Done());
}

// rflag=0（RDMA Send 回复）的批量写在链路故障换链重传时：
// 重打包必须通过协议校验（SQE 保留字段保持零），响应缓冲复用不重新分配，
// 新 CID 隔离旧响应；第二链上 IO 成功对外（E2E 断链场景复刻）。
TEST_F(TransportTaskExecutorRetryTest, RetryRepackRespectsSendReplyMode)
{
    SetupEnvironment(2, 1, 1, 1);  // 两组各一条链：同 ASU 双链路
    auto task = MakeInFlightTask(1, AsuOpType::BATCH_STORE);
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto firstChannel = sb.channel;

    // 构造 rflag=0 的 fire-and-forget 批量写（合法协议形态）。
    auto batchRequest = std::static_pointer_cast<KvBatchStoreRequest>(sb.request);
    ASSERT_NE(batchRequest, nullptr);
    batchRequest->rflag = false;
    batchRequest->response_buffer_addr = 0;
    batchRequest->response_mr_key = 0;

    WriteCqe(sb, 0x716);  // CQE_IO_TIMEOUT：已发尝试超时 -> 链路故障换链
    executor_->Poll(task);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::LINK_FAILURE);
    EXPECT_TRUE(executor_->HasRetryWork(task));

    executor_->ExecuteRetry(task);  // 重打包 + 换链发送（修复前在此报
                                    // "response_buffer_addr must be zero ..."）

    // SQE 保留字段保持零（rflag=0 时 ApplyRetry 不盖地址）。
    EXPECT_EQ(batchRequest->response_buffer_addr, std::uint64_t{0});
    EXPECT_EQ(batchRequest->response_mr_key, std::uint32_t{0});
    EXPECT_NE(sb.channel.get(), firstChannel.get());  // 已换到第二链

    WriteCqe(sb, 0x0);  // 第二链成功响应
    executor_->Poll(task);
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_TRUE(sb.status.ok());
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::NONE);
    EXPECT_TRUE(task->Done());
}

// Keep-alive 重试重打包：KvKeepAliveRequest.ApplyRetry 与 Delete/Exist 一致——
// 新 CID 与新响应缓冲/MR 必须同步进 SQE（缺失时重试响应永远匹配不上新 CID，
// 且旧地址可能被其他 subBatch 复用导致越权写入）。经 attempt 超时合成
// CQE_IO_TIMEOUT 触发换链（keep-alive CQE 解包为既有 UNSUPPORTED 行为，
// 不经响应解包路径）。
TEST_F(TransportTaskExecutorRetryTest, KeepAliveRetryRepackSyncsCidAndResponseBuffer)
{
    SetupEnvironment(2, 1, 0, 1);
    auto task = MakeInFlightTask(1, AsuOpType::KEEP_ALIVE);
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];

    sb.attemptDeadline = std::chrono::steady_clock::now();  // attempt 已到期，无 CQE
    executor_->Poll(task);
    ASSERT_EQ(sb.pendingRetryCategory, RetryCategory::LINK_FAILURE);

    const auto oldCid = sb.cid;
    auto* request = static_cast<KvKeepAliveRequest*>(sb.request.get());
    const auto oldResponseAddr = request->response_buffer_addr;

    executor_->ExecuteRetry(task);

    EXPECT_NE(sb.cid, oldCid);
    ASSERT_NE(sb.flagBuffer.slot_index, UINT32_MAX);
    EXPECT_EQ(request->cid, sb.cid);                                      // SQE CID 同步
    EXPECT_EQ(request->response_buffer_addr, sb.flagBuffer.device_addr);  // 响应缓冲同步
    EXPECT_EQ(request->response_mr_key, sb.flagBuffer.tokenId);
    EXPECT_NE(request->response_buffer_addr, oldResponseAddr);
    ASSERT_NE(sb.sendSge.slot_index, UINT32_MAX);  // SQE 已重打包进新 Slot
}

// 挂起重试 + 总 Deadline 到期：已释放 attempt 的 channel 不被终态路径二次
// ReleaseInflight（channel 置空配对保护），同链在途 attempt 的 inflight 计数
// 不被"偷走"。
TEST_F(TransportTaskExecutorRetryTest, FinalizeUnsentOnDeadlineDoesNotStealInflight)
{
    SetupEnvironment(1, 1, 1, 1);
    auto task = MakeInFlightTask(2);  // 两条 subBatch 共用同一 channel
    ASSERT_NE(task, nullptr);
    auto& sb0 = (*task->subBatchContexts)[0];
    auto& sb1 = (*task->subBatchContexts)[1];
    ASSERT_EQ(sb0.channel.get(), sb1.channel.get());
    auto channel = sb0.channel;
    EXPECT_EQ(channel->GetInflightCount(), 2u);

    WriteCqe(sb0, 0x731);  // sb0 busy 挂起：释放自己的 inflight（2->1）
    executor_->Poll(task);
    ASSERT_EQ(sb0.pendingRetryCategory, RetryCategory::BUSY);
    EXPECT_EQ(sb0.channel.get(), nullptr);
    EXPECT_EQ(channel->GetInflightCount(), 1u);  // 仅 sb1 在途

    task->deadline = std::chrono::steady_clock::now();  // 总 Deadline 到期
    executor_->Poll(task);

    // sb0 以 TIMEOUT 终态，但不得二次释放已置空的 channel：sb1 的 inflight 完好。
    EXPECT_EQ(sb0.state, TransportSubBatchState::COMPLETED);
    EXPECT_EQ(sb0.status.code, StatusCode::TIMEOUT);
    EXPECT_EQ(channel->GetInflightCount(), 1u);
    EXPECT_FALSE(task->Done());  // sb1 仍在途
}

// Cancel 落在挂起重试期间：已释放的 channel 不被二次释放（置空保护），
// 子批全部终态、任务可达 Done。
TEST_F(TransportTaskExecutorRetryTest, CancelDuringPendingRetryKeepsInflightBalanced)
{
    SetupEnvironment(1, 1, 1, 1);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto channel = sb.channel;
    WriteCqe(sb, 0x731);  // busy 挂起

    executor_->Poll(task);
    ASSERT_EQ(sb.pendingRetryCategory, RetryCategory::BUSY);
    EXPECT_EQ(sb.channel.get(), nullptr);
    EXPECT_EQ(channel->GetInflightCount(), 0u);

    EXPECT_TRUE(executor_->Cancel(task));
    EXPECT_TRUE(task->Done());
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    // 取消路径不得对已置空的 channel 再次 ReleaseInflight。
    EXPECT_EQ(channel->GetInflightCount(), 0u);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::BUSY);  // Cancel 不动重试路由字段
}

// PrepareRetryRequest 失败（打包校验拒绝）时：任务必须可达 Done（终态正确终结），
// 新链路不被过度递减 inflight（channel 置空防护）。
TEST_F(TransportTaskExecutorRetryTest, PackValidationFailureFinalizesTaskAndGuardsInflight)
{
    SetupEnvironment(2, 1, 1, 1);
    auto task = MakeInFlightTask(1, AsuOpType::BATCH_STORE);
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto secondChannelGroup = connManager_->SelectConnection();
    ASSERT_NE(secondChannelGroup, nullptr);
    if (secondChannelGroup.get() == sb.channel.get()) {
        secondChannelGroup = connManager_->SelectConnection();
    }
    secondChannelGroup->ReleaseInflight();  // DT 直接获取引用也增 inflight，还回

    // 破坏请求一致性：batch_number=0 触发 ValidateRequest 打包拒绝。
    auto batchRequest = std::static_pointer_cast<KvBatchStoreRequest>(sb.request);
    ASSERT_NE(batchRequest, nullptr);
    batchRequest->batch_number = 0;

    WriteCqe(sb, 0x716);  // CQE_IO_TIMEOUT -> 换链
    executor_->Poll(task);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::LINK_FAILURE);

    executor_->ExecuteRetry(task);  // PrepareRetryRequest 打包失败 -> 终态终结

    // 任务可达 Done（TryFinalizeFromSubBatches 被调用）。
    EXPECT_TRUE(task->Done());
    EXPECT_EQ(task->finalStatus.code, StatusCode::PARTIAL_FAILED);

    // SelectConnection 的 IncrementInflight 与 ReleaseSubBatchResources 的
    // ReleaseInflight 配对——inflight 平衡不因错误路径打破。
    EXPECT_EQ(secondChannelGroup->GetInflightCount(), 0u);

    // 子批以打包错误终态。
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_EQ(sb.status.code, StatusCode::INVALID_ARGUMENT);
}

// 剩余时间不足以完成一次完整 attempt 时：RouteSubBatchFailure 不再启动重试，
// 子批以原始错误直接终态——不白白对健康链路误记 errorCount。
TEST_F(TransportTaskExecutorRetryTest, InsufficientRemainingTimeSkipsRetry)
{
    SetupEnvironment(2, 1, 1, 1);
    auto task = MakeInFlightTask(1, AsuOpType::BATCH_STORE);
    ASSERT_NE(task, nullptr);
    auto& sb = (*task->subBatchContexts)[0];
    auto secondChannel = connManager_->SelectConnection();
    secondChannel->ReleaseInflight();  // DT 引用退还
    auto secondErrorCountBefore = secondChannel->GetErrorCount();

    // 把任务 deadline 压到只剩 < attemptTimeoutMs（config 里 attemptTimeoutMs=100）。
    task->deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);

    WriteCqe(sb, 0x716);  // CQE_IO_TIMEOUT -> LINK_FAILURE
    executor_->Poll(task);

    // 剩余 50ms < attemptTimeout 100ms -> RouteSubBatchFailure 返回 false，
    // 子批直接终态，不挂起重试。
    EXPECT_EQ(sb.state, TransportSubBatchState::COMPLETED);
    EXPECT_EQ(sb.status.code, StatusCode::CQE_IO_TIMEOUT);
    EXPECT_EQ(sb.pendingRetryCategory, RetryCategory::NONE);
    EXPECT_FALSE(executor_->HasRetryWork(task));

    // 健康链路未被误记 errorCount（重试未启动）。
    EXPECT_EQ(secondChannel->GetErrorCount(), secondErrorCountBefore);
}

// ─── Poll 非 INFLIGHT 返回值：外部完成的任务必须返回 Done ───

// Regression：Poll 对非 INFLIGHT（COMPLETED）任务返回 false 导致 CompletionLoop
// 不触发 NotifyCompletion，客户端挂死到 wait_timeout（5 秒）。
// 修复：return task->Done() 替代 return false。
TEST_F(TransportTaskExecutorRetryTest, PollReturnsTrueForCompletedTask)
{
    SetupEnvironment(1, 1, 0, 0);
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);

    // 模拟外部完成（ExecuteRetry 的 CompleteFailedSubBatch 路径）：
    // 任务状态直接变为 COMPLETED，不经过 Poll 内部终态。
    task->state.store(TransportTaskState::COMPLETED, std::memory_order_release);

    // Poll 必须返回 true（Done），使 CompletionLoop 触发 NotifyCompletion。
    EXPECT_TRUE(executor_->Poll(task));
}

// 对照：PENDING（未提交）任务 Poll 返回 false（Done 为 false）。
TEST_F(TransportTaskExecutorRetryTest, PollReturnsFalseForPendingTask)
{
    SetupEnvironment(1, 1, 0, 0);
    auto task = std::make_shared<TransportTask>();
    task->state.store(TransportTaskState::PENDING, std::memory_order_release);

    EXPECT_FALSE(executor_->Poll(task));
}

// 端到端回归：LINK_FAILURE 耗尽预算 → Poll 终态 → 再次 Poll 应返回 true。
// 模拟 CompletionLoop 在 ExecuteRetry 完成任务后的下一轮迭代。
TEST_F(TransportTaskExecutorRetryTest, PollReturnsTrueAfterRetryExhaustion)
{
    SetupEnvironment(1, 1, 0, 0);  // failoverRetryCount=0：首次失败即耗尽
    auto task = MakeInFlightTask();
    ASSERT_NE(task, nullptr);

    WriteCqe((*task->subBatchContexts)[0], 0x280);  // CQE_WRITE_FAULT
    bool done = executor_->Poll(task);

    // 首次 Poll：内部终态路径（任务刚完成，done=true）。
    EXPECT_TRUE(done);
    EXPECT_TRUE(task->Done());
    EXPECT_EQ((*task->subBatchContexts)[0].state, TransportSubBatchState::COMPLETED);

    // 再次 Poll：非 INFLIGHT 路径（模拟 CompletionLoop 下一轮迭代）。
    // 修复前返回 false（bug）；修复后返回 Done()=true。
    EXPECT_TRUE(executor_->Poll(task));
}

}  // namespace kv::test
