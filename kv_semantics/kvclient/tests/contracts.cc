#include "kv_client_instance.h"
#include "kvclient/cpu_provider.h"
#include "kvclient/npu_provider.h"
#include "kvclient/router.h"
#include "kvclient/send_pipeline.h"
#include "buffer/buffer_manager_impl.h"
#include "provider/cpu/cpu_provider_impl.h"
#include "scheduler/scheduler_impl.h"
#include "transport/transport_impl.h"
#include "transport/worker_impl.h"
#include "transport/send_pipeline_impl.h"
#include "transport/write_rsp_looper_impl.h"
#include "view/view_manager_impl.h"
#include "connection/connection_manager_impl.h"

#include <chrono>
#include <type_traits>
#include <utility>

namespace kvclient {

static_assert(std::is_convertible_v<KvClientInstance*, kv::KvClient*>);
static_assert(!std::is_abstract_v<KvClientInstance>);
static_assert(!std::is_polymorphic_v<Scheduler>);
static_assert(std::is_convertible_v<ConnectionManager*, ViewListener*>);
static_assert(std::is_convertible_v<Transport*, ViewListener*>);
static_assert(std::is_same_v<decltype(TransportImpl::workers), std::vector<std::unique_ptr<Worker>>>);
static_assert(std::is_same_v<decltype(TransportImpl::inflightNodes), InflightNodes>);
static_assert(std::is_same_v<decltype(NegotiatedPath::qpCount), std::size_t>);
static_assert(std::is_convertible_v<CpuProvider*, TransportProvider*>);
static_assert(std::is_same_v<decltype(CpuProviderImpl::sendTaskQueue),
                             std::vector<std::deque<SealedGroup>>>);
static_assert(std::is_convertible_v<NpuProvider*, TransportProvider*>);

// Keep concrete dependencies and their ownership explicit.
static_assert(!std::is_polymorphic_v<Router>);
static_assert(!std::is_polymorphic_v<LocalViewExchange> && !std::is_polymorphic_v<BufferManager>);
static_assert(!std::is_polymorphic_v<SendPipeline> && !std::is_polymorphic_v<WriteRspLooper>);
static_assert(std::is_abstract_v<ViewListener>);
static_assert(std::is_same_v<decltype(Snapshot::router), Router>);
static_assert(std::is_default_constructible_v<Router> && !std::is_copy_constructible_v<Router>);
static_assert(std::is_same_v<decltype(&Router::Build),
                             Status (*)(const GlobalView&, std::size_t, Router&)>);
static_assert(std::is_same_v<decltype(ViewManagerImpl::local),
                             std::unique_ptr<LocalViewExchange>>);
static_assert(std::is_same_v<decltype(SchedulerImpl::connections), const ConnectionManager&>);
static_assert(std::is_same_v<decltype(SchedulerImpl::transport), Transport&>);
static_assert(std::is_same_v<decltype(ConnectionManagerImpl::transport), Transport&>);
static_assert(std::is_same_v<decltype(WorkerImpl::scheduler), Scheduler&>);
static_assert(std::is_same_v<decltype(CompletionLooper::scheduler), Scheduler&>);
static_assert(std::is_same_v<decltype(WorkerImpl::pipeline), std::unique_ptr<SendPipeline>>);
static_assert(std::is_same_v<decltype(SendPipelineImpl::responses), WriteRspLooper&>);
static_assert(std::is_same_v<decltype(SendPipelineImpl::connections), ConnectionManager&>);
static_assert(std::is_same_v<decltype(SendPipelineImpl::buffers), BufferManager&>);
static_assert(std::is_same_v<decltype(WorkerImpl::inflightNodes), InflightNodes&>);
static_assert(std::is_same_v<decltype(SendPipelineImpl::inflightNodes), InflightNodes&>);
static_assert(std::is_same_v<decltype(WriteRspLooperImpl::connections), ConnectionManager&>);
static_assert(std::is_same_v<decltype(WriteRspLooperImpl::buffers), BufferManager&>);
static_assert(std::is_same_v<decltype(WriteRspLooperImpl::inflightNodes), InflightNodes&>);

static_assert(std::is_constructible_v<KvClientInstance, std::unique_ptr<TransportProvider>,
                                      std::unique_ptr<LocalViewExchange>>);
static_assert(std::is_default_constructible_v<ViewManager>);
static_assert(std::is_constructible_v<ViewManager, std::unique_ptr<LocalViewExchange>>);
static_assert(std::is_constructible_v<ConnectionManager, Transport&>);
static_assert(std::is_constructible_v<Scheduler, const ConnectionManager&, Transport&>);
static_assert(std::is_default_constructible_v<Transport>);
static_assert(std::is_default_constructible_v<BufferManager>);
static_assert(std::is_constructible_v<WriteRspLooper, ConnectionManager&, BufferManager&,
                                      InflightNodes&, TransportProvider&>);
static_assert(std::is_constructible_v<SendPipeline, WorkerId, const IoLimits&, ConnectionManager&,
                                      BufferManager&, WriteRspLooper&, TransportProvider&,
                                      InflightNodes&>);
static_assert(std::is_constructible_v<Worker, WorkerId, WorkerQueues&, InflightNodes&, Scheduler&,
                                      std::unique_ptr<SendPipeline>, std::chrono::milliseconds>);
static_assert(!std::is_abstract_v<CpuProvider> && !std::is_abstract_v<NpuProvider>);
static_assert(!std::is_abstract_v<Router>);
static_assert(!std::is_copy_constructible_v<Transport> && !std::is_copy_constructible_v<Worker>);

static_assert(std::is_same_v<decltype(&BufferManager::Init),
                             Status (BufferManager::*)(const IoLimits&, TransportProvider&)>);
static_assert(
    std::is_same_v<decltype(&ConnectionManager::Start),
                   Status (ConnectionManager::*)(const ConnectionOptions&, TransportProvider&)>);
static_assert(std::is_same_v<decltype(&Transport::Start),
                             Status (Transport::*)(const IoLimits&, Scheduler&, ConnectionManager&,
                                                   BufferManager&, TransportProvider&)>);
static_assert(std::is_same_v<decltype(&Transport::AddSubTasks),
                             Status (Transport::*)(const TaskRef&)>);
// Rescans only query availability. A new visit selects and retains the eligible QPs.
static_assert(std::is_same_v<decltype(&SendPipeline::HasAvailableConnection),
                             bool (SendPipeline::*)(const PathRequest&) const>);
static_assert(std::is_same_v<decltype(&ConnectionManager::HasAvailableConnection),
                             bool (ConnectionManager::*)(const PathRequest&) const>);
static_assert(std::is_same_v<decltype(&SendPipeline::SelectConnection),
                             bool (SendPipeline::*)(const PathRequest&, SendPipeline::Selection&)>);
static_assert(std::is_same_v<decltype(&ConnectionManager::SelectConnection),
                             bool (ConnectionManager::*)(const PathRequest&, ConnectionSelection&)>);
static_assert(std::is_same_v<decltype(&ConnectionManager::SelectQP),
                             bool (ConnectionManager::*)(ConnectionSelection&, const PathRequest&,
                                                         std::size_t, std::size_t&, std::size_t&)>);
static_assert(std::is_same_v<decltype(&Connection::SelectQP),
                             bool (Connection::*)(ConnectionSelection&, const PathRequest&,
                                                  std::size_t, std::size_t&, std::size_t&) const>);
static_assert(std::is_same_v<decltype(&SendPipeline::GetBatchLimit),
                             std::size_t (SendPipeline::*)(const PathRequest&,
                                                          SendPipeline::Selection&)>);
static_assert(std::is_same_v<decltype(&Worker::RetryBusy),
                             bool (Worker::*)(NodeId, const BatchRef&, TimePoint)>);
static_assert(std::is_same_v<decltype(&WorkerImpl::BuildSubBatch),
                             Status (WorkerImpl::*)(NodeQueue&, std::size_t,
                                                     const SendPipeline::Selection&)>);
static_assert(std::is_same_v<decltype(InflightNode::sgeGroupId), std::optional<GroupId>>);
static_assert(!std::is_abstract_v<Transport> && !std::is_abstract_v<SendPipeline> &&
              !std::is_abstract_v<ConnectionManager>);
static_assert(std::is_same_v<decltype(&InflightNodes::Allocate),
                             Status (InflightNodes::*)(NodeId, WorkerId, bool, bool&)>);
static_assert(std::is_same_v<decltype(&InflightNodes::AddNodeWQE),
                             Status (InflightNodes::*)(NodeId, GroupId, std::size_t) noexcept>);
static_assert(std::is_same_v<decltype(&InflightNodes::GroupSealed),
                             void (InflightNodes::*)(WorkerId, GroupId) noexcept>);
static_assert(std::is_same_v<decltype(&InflightNodes::ReduceNodeWQE),
                             Status (InflightNodes::*)(NodeId, std::size_t) noexcept>);
static_assert(std::is_same_v<decltype(&SendPipeline::Flush), Status (SendPipeline::*)()>);
static_assert(std::is_same_v<decltype(&SendPipeline::SubmitBatch),
                             Status (SendPipeline::*)(const SubBatch&, const BatchRef&,
                                                      const SendPipeline::Selection&)>);
static_assert(std::is_same_v<decltype(&WriteRspLooper::Bind), Status (WriteRspLooper::*)(SlotKey, const BatchRef&)>);
static_assert(std::is_same_v<decltype(&ConnectionManager::ConsumeQPInflight),
                             Status (ConnectionManager::*)(PathId, std::size_t, bool&)>);
static_assert(std::is_same_v<decltype(&ConnectionManager::ReleaseQPInflight),
                             Status (ConnectionManager::*)(PathId, std::size_t)>);
static_assert(std::is_same_v<decltype(&BufferManager::Layout), const BufferLayout& (BufferManager::*)() const>);
static_assert(std::is_same_v<decltype(&TransportProvider::Init),
                             Status (TransportProvider::*)(const IoLimits&, const ConnectionOptions&,
                                                          const BufferLayout&)>);
static_assert(std::is_same_v<decltype(&TransportProvider::WaitQPEvent), Status (TransportProvider::*)(QpEvent&)>);
static_assert(std::is_same_v<decltype(&TransportProvider::RequestQPError), Status (TransportProvider::*)(PathId)>);
static_assert(std::is_same_v<decltype(&TransportProvider::AsyncSend),
                             Status (TransportProvider::*)(const SealedGroup&, const MemAddr&,
                                                          const MemAddr&) noexcept>);

static_assert(std::is_same_v<decltype(&ConnectionManager::Quiesce),
                             void (ConnectionManager::*)() noexcept>);
static_assert(std::is_same_v<decltype(&ConnectionManager::GetSnapshot),
                             Status (ConnectionManager::*)(std::uint64_t, SnapshotRef&) const>);
static_assert(std::is_same_v<decltype(&Scheduler::Start), Status (Scheduler::*)(const kv::KvClientConfig&)>);
static_assert(std::is_same_v<decltype(&Scheduler::Stop), Status (Scheduler::*)()>);
static_assert(std::is_same_v<decltype(&Scheduler::FrontSendTask), TaskRef (Scheduler::*)() const>);
static_assert(std::is_same_v<decltype(&Scheduler::TryRetireHead), bool (Scheduler::*)(const TaskRef&)>);
static_assert(std::is_same_v<decltype(&Scheduler::GetTasksForCompletion),
                             void (Scheduler::*)(std::vector<TaskRef>&) const>);
static_assert(std::is_same_v<decltype(&Scheduler::CompleteSubTask), void (Scheduler::*)(SubTaskRef)>);
// KvClientInstance options and the boundaries used by Worker and SendPipeline.
static_assert(std::is_signed_v<decltype(IoLimits::maxInflightNode)>);
static_assert(IoLimits{}.sendCores == 1 && IoLimits{}.workersPerCore == 2 && IoLimits{}.responseCores == 1);
static_assert(IoLimits{}.maxInflightNode == 32 && IoLimits{}.maxInflightWqe == 8192);
static_assert(IoLimits{}.ioSendTimeout == std::chrono::milliseconds{1000});
static_assert(IoLimits{}.batchIo == 16 && IoLimits{}.sgesPerGroup == kSlotsPerGroup);
static_assert(std::is_same_v<decltype(&ReadSgeGroupCapacity), Status (*)(const kv::KvClientConfig&, IoLimits&)>);
static_assert(std::is_same_v<decltype(&WorkerImpl::ShouldBlockForNode),
                             bool (*)(bool, std::size_t, std::int32_t, std::size_t) noexcept>);
static_assert(std::is_same_v<decltype(&WorkerImpl::ErrorTask::IsTimeout),
                             bool (WorkerImpl::ErrorTask::*)(TimePoint, std::chrono::milliseconds) const>);
static_assert(std::is_same_v<decltype(&SendPipelineImpl::IsLastSlot),
                             bool (*)(SlotId, const IoLimits&) noexcept>);
// Worker can create an opaque selection on the stack and pass it through without copying.
static_assert(std::is_same_v<SendPipeline::Selection, ConnectionSelection>);
static_assert(std::is_default_constructible_v<SendPipeline::Selection>);
static_assert(!std::is_copy_constructible_v<SendPipeline::Selection>);
static_assert(!std::is_aggregate_v<SendPipeline::Selection>);

// Queues pin the parent. Each child owns its progress and its slices pin the batch.
static_assert(std::is_same_v<decltype(SubTaskRef::owner), std::shared_ptr<Task>>);
static_assert(std::is_same_v<decltype(NodeQueue::subTaskQueue)::value_type, SubTaskRef>);
static_assert(std::is_same_v<BatchRef, std::shared_ptr<SubBatchContext>>);
static_assert(std::is_same_v<decltype(SchedulerImpl::Record::task), TaskRef>);
static_assert(std::is_same_v<decltype(SchedulerImpl::Record::result), TaskResult>);
static_assert(std::is_same_v<decltype(SchedulerImpl::Record::snapshot), SnapshotRef>);
static_assert(std::is_same_v<decltype(SchedulerImpl::Record::remaining), std::atomic<std::size_t>>);
static_assert(std::is_same_v<decltype(SchedulerImpl::Record::request), InputRequest>);
static_assert(std::is_same_v<decltype(Task::command), Command>);
static_assert(std::is_same_v<decltype(Task::queryMode), QueryMode>);
static_assert(std::is_same_v<decltype(SubBatch::io), Range<const ResolvedIo* const>>);
static_assert(std::is_same_v<decltype(SubBatch::retriesLeft), std::uint8_t>);
static_assert(
    std::is_constructible_v<WriteRspLooper, ConnectionManager&, BufferManager&, InflightNodes&,
                            TransportProvider&, WriteRspLooper::RetryBusy>);
static_assert(std::is_same_v<decltype(&SchedulerImpl::Accept),
                             Status (SchedulerImpl::*)(Command, QueryMode, InputRequest&&, TaskId&)>);
static_assert(std::is_same_v<decltype(Task::result), TaskResult>);
static_assert(std::is_same_v<decltype(InputRequest::context), IoContext>);
static_assert(std::is_same_v<decltype(SchedulerImpl::records)::mapped_type,
                             std::shared_ptr<SchedulerImpl::Record>>);
static_assert(std::is_same_v<decltype(Task::subTasks), std::vector<SubTask>>);
static_assert(std::is_same_v<decltype(SubTask::progressLock), std::mutex>);
static_assert(std::is_default_constructible_v<SubTask> && !std::is_move_constructible_v<SubTask>);
static_assert(std::is_same_v<decltype(SubTask::cursor), std::size_t>);
static_assert(std::is_same_v<decltype(SubBatchContext::slices), std::vector<BatchSlice>>);
static_assert(std::is_same_v<decltype(BatchSlice::task), const Task*>);
static_assert(std::is_same_v<decltype(BatchSlice::subTaskIndex), std::size_t>);
static_assert(std::is_same_v<decltype(SubTask::sliceRefs), std::vector<BatchSliceRef>>);
static_assert(std::is_same_v<decltype(BatchSliceRef::batch), BatchRef>);
static_assert(std::is_same_v<decltype(BatchSliceRef::sliceIndex), std::size_t>);
static_assert(std::is_same_v<decltype(&CompletionLooper::Backfill),
                             void (CompletionLooper::*)(const SubTaskRef&, const BatchSliceRef&)>);
static_assert(std::is_same_v<decltype(SubTask::keepAliveTarget), std::optional<PathId>>);
static_assert(std::is_same_v<decltype(PathRequest::keepAliveTarget), std::optional<PathId>>);
static_assert(std::is_same_v<decltype(ResolvedIo::buffer), Buffer>);
static_assert(std::is_same_v<ResolvedKey, BinaryKey> && sizeof(ResolvedKey) == 16);
static_assert(std::is_same_v<decltype(RingPosition::groupId), GroupId>);
static_assert(std::is_same_v<decltype(SlotKey::wrGroupId), std::uint32_t>);
static_assert(std::is_same_v<decltype(SlotKey::slotId), std::uint16_t>);

// Only the group ID and paired slot keys cross the allocation and encoding boundary.
static_assert(std::is_same_v<decltype(SendPipelineImpl::curSGEGroup), std::optional<GroupId>>);
static_assert(std::is_same_v<decltype(&BufferManager::AllocateSGEGroup),
                             Status (BufferManager::*)(WorkerId, GroupId&)>);
static_assert(std::is_same_v<decltype(&BufferManager::AllocateSGEBuffer),
                             Allocation (BufferManager::*)(GroupId, Range<SlotKey>)>);
static_assert(std::is_same_v<decltype(&BufferManager::Encode),
                             Status (BufferManager::*)(GroupId, SlotKey, const SubBatch&, PathId)>);
static_assert(std::is_same_v<decltype(&BufferManager::MarkSignaled),
                             void (BufferManager::*)(GroupId, SlotId)>);
static_assert(std::is_same_v<decltype(&BufferManager::SealSGEGroup),
                             Status (BufferManager::*)(GroupId, SealedGroup&)>);
static_assert(!std::is_aggregate_v<SealedGroup> && std::is_trivially_copyable_v<SealedGroup>);
static_assert(std::is_same_v<decltype(&SealedGroup::Worker),
                             WorkerId (SealedGroup::*)() const noexcept>);
static_assert(std::is_same_v<decltype(&SealedGroup::Id),
                             GroupId (SealedGroup::*)() const noexcept>);
static_assert(std::is_same_v<decltype(&SealedGroup::ResponseGroupId),
                             WRGroupId (SealedGroup::*)() const noexcept>);
static_assert(std::is_same_v<decltype(&SealedGroup::SlotCount),
                             std::size_t (SealedGroup::*)() const noexcept>);

// Scanners use the borrowed view for both decoding and progress updates.
static_assert(!std::is_aggregate_v<ResponseView>);
static_assert(std::is_same_v<decltype(&BufferManager::NextWRGroup),
                             bool (BufferManager::*)(std::size_t, std::size_t, std::int64_t&,
                                                     ResponseView&)>);
static_assert(std::is_same_v<decltype(&ResponseView::Id),
                             WRGroupId (ResponseView::*)() const noexcept>);
static_assert(std::is_same_v<decltype(&ResponseView::SlotCount),
                             std::size_t (ResponseView::*)() const noexcept>);
static_assert(std::is_same_v<decltype(&ResponseView::ResponseCount),
                             std::size_t (ResponseView::*)() const noexcept>);
static_assert(std::is_same_v<decltype(&ResponseView::SendTime),
                             TimePoint (ResponseView::*)() const noexcept>);
static_assert(std::is_same_v<decltype(&ResponseView::IsProcessed),
                             bool (ResponseView::*)(SlotId) const noexcept>);
static_assert(std::is_same_v<decltype(&ResponseView::RetriesLeft),
                             std::uint8_t (ResponseView::*)(SlotId) const noexcept>);
static_assert(std::is_same_v<decltype(&ResponseView::ReadResponse),
                             Status (ResponseView::*)(SlotId, PathId&, std::size_t&,
                                                      Range<IoResult>) const>);
static_assert(std::is_same_v<decltype(&ResponseView::MarkProcessed),
                             void (ResponseView::*)(SlotId) noexcept>);
static_assert(std::is_same_v<decltype(&WriteRspLooperImpl::Settle),
                             Status (WriteRspLooperImpl::*)(ResponseView&, SlotId)>);
static_assert(std::is_same_v<decltype(BufferManagerImpl::curAllocSlot)::value_type, std::int32_t>);
static_assert(kMinSlotsPerGroup == 32 && kSlotsPerGroup == 1024 && kResponseRatio == 4);
static_assert(SGEGroup::Bytes(32) == 133632 && WRGroup::Bytes(32) == 2816);
static_assert(std::is_same_v<decltype(BufferLayout::sgesPerGroup), std::size_t>);

}  // namespace kvclient
