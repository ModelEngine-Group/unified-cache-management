// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/scheduler.h"

namespace kvclient {

struct SchedulerImpl {
    std::mutex lock;
    TaskRef head;
    TaskRef inFlight;
};

Scheduler::Scheduler(const ConnectionManager&, Transport&)
    : impl_(std::make_unique<SchedulerImpl>())
{
}
Scheduler::~Scheduler() = default;

// One already split task lets Worker retire the queue head independently of completion.
Status Scheduler::Start(const kv::KvClientConfig&)
{
    auto task = std::make_shared<Task>();
    task->command = Command::Load;
    task->subTasks = std::vector<SubTask>(1);
    task->subTasks[0].nodeId = 10;
    task->subTasks[0].originalIndices = {0};
    task->io.resize(1);
    task->result.entryStatus = {
        {StatusCode::IN_PROGRESS, {}}
    };
    std::lock_guard guard(impl_->lock);
    impl_->head = task;
    impl_->inFlight = std::move(task);
    return Status::OK();
}

Status Scheduler::Stop()
{
    std::lock_guard guard(impl_->lock);
    impl_->head.reset();
    impl_->inFlight.reset();
    return Status::OK();
}

TaskRef Scheduler::FrontSendTask() const
{
    std::lock_guard guard(impl_->lock);
    return impl_->head;
}

bool Scheduler::TryRetireHead(const TaskRef& head)
{
    std::lock_guard guard(impl_->lock);
    if (!head || head != impl_->head) { return false; }
    impl_->head.reset();
    return true;
}

void Scheduler::GetTasksForCompletion(std::vector<TaskRef>& tasks) const
{
    std::lock_guard guard(impl_->lock);
    tasks.clear();
    if (impl_->inFlight) { tasks.push_back(impl_->inFlight); }
}

void Scheduler::CompleteSubTask(SubTaskRef child)
{
    std::lock_guard guard(impl_->lock);
    if (child.owner == impl_->inFlight && child.index == 0) { impl_->inFlight.reset(); }
}

// Leave a distinct forwarding result for each SDK call without accepting any real IO.
Status Scheduler::QueryAsync(std::string, const std::vector<CacheKey>&, TaskId&, const IoContext&,
                             QueryMode)
{
    return {StatusCode::UNSUPPORTED, __func__};
}

Status Scheduler::LoadAsync(std::string, const std::vector<KVBuffer>&, TaskId&, const IoContext&)
{
    return {StatusCode::UNSUPPORTED, __func__};
}

Status Scheduler::LoadAsyncWithConsistence(std::string, const std::vector<KVBuffer>&, TaskId&,
                                           const IoContext&)
{
    return {StatusCode::UNSUPPORTED, __func__};
}

Status Scheduler::StoreAsync(std::string, const std::vector<KVBuffer>&, TaskId&, const IoContext&)
{
    return {StatusCode::UNSUPPORTED, __func__};
}

Status Scheduler::DeleteAsync(std::string, const std::vector<CacheKey>&, TaskId&, const IoContext&)
{
    return {StatusCode::UNSUPPORTED, __func__};
}

bool Scheduler::Check(TaskId) { return true; }

Status Scheduler::Wait(TaskId, std::uint64_t, TaskResult&)
{
    return {StatusCode::UNSUPPORTED, __func__};
}

Status Scheduler::GetFinished(const std::vector<TaskId>&, std::vector<TaskResult>&)
{
    return {StatusCode::UNSUPPORTED, __func__};
}

}  // namespace kvclient
