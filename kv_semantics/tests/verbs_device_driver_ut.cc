// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <deque>
#include <infiniband/verbs.h>
#include <thread>
#include <unistd.h>
#include "provider/cpu_roce/device.h"
#include "test_check.h"

using namespace kvclient;
using namespace kvclient::cpu_roce;

// Link the real device driver against the C verbs ABI, including the inline
// post_send and poll_cq dispatch provided by the installed verbs headers.
namespace {

static_assert(kSqDepth == 128);

struct Cq : ibv_cq {
    std::deque<ibv_wc> entries;
    std::vector<std::uint64_t> outstanding;
    bool hold{};

    void Flush(std::uint64_t id)
    {
        REQUIRE(entries.size() < static_cast<std::size_t>(cqe));
        ibv_wc wc{};
        wc.wr_id = id;
        wc.status = IBV_WC_WR_FLUSH_ERR;
        entries.push_back(wc);
    }
};

ibv_device hca{};
ibv_context context{};
ibv_pd pd{};
ibv_qp* latest{};
int fds[2]{};
unsigned opened{}, regions{}, queues{}, cqs{}, nextQpn{};
std::atomic<unsigned> acknowledgements{};
std::atomic<bool> published{};
bool failDereg{}, failDestroy{}, failCreate{}, failPoll{}, partial{}, failRegister{};
bool failDeviceRegister{};
bool missingBadWr{};
unsigned failDeregAt{};
ibv_qp_state failTransition = IBV_QPS_UNKNOWN;
std::vector<ibv_sge> sent;
void* lastRegistrationAddress{};

void Emit(ibv_async_event event)
{
    const auto target = acknowledgements + 1;
    published = true;
    REQUIRE(write(fds[1], &event, sizeof(event)) == sizeof(event));
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (acknowledgements != target) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
}

int Send(ibv_qp* qp, ibv_send_wr* head, ibv_send_wr** bad)
{
    auto& cq = *static_cast<Cq*>(qp->send_cq);
    REQUIRE(qp->state == IBV_QPS_RTS);
    sent.clear();
    for (auto* w = head; w; w = w->next) {
        if (partial && !sent.empty()) {
            *bad = missingBadWr ? nullptr : w;
            return ENOMEM;
        }
        REQUIRE(w->wr_id && w->opcode == IBV_WR_SEND && w->num_sge == 1);
        if (w->send_flags & IBV_SEND_INLINE) {
            REQUIRE(w->sg_list->length <= 32 && w->sg_list->lkey == 0);
        } else {
            REQUIRE(w->sg_list->lkey == 9);
        }
        sent.push_back(*w->sg_list);
        if (cq.hold) {
            cq.outstanding.push_back(w->wr_id);
        } else if (w->send_flags & IBV_SEND_SIGNALED) {
            ibv_wc wc{};
            wc.wr_id = w->wr_id;
            wc.opcode = IBV_WC_SEND;
            cq.entries.push_back(wc);
        }
    }
    return 0;
}

int Poll(ibv_cq* cq, int n, ibv_wc* wc)
{
    if (failPoll) { return -1; }
    auto& entries = static_cast<Cq*>(cq)->entries;
    int count = 0;
    while (count < n && !entries.empty()) {
        wc[count++] = entries.front();
        entries.pop_front();
    }
    return count;
}

}  // namespace

#undef ibv_query_port
#undef ibv_reg_mr

extern "C" {

ibv_device** ibv_get_device_list(int*)
{
    static ibv_device* devices[]{&hca, nullptr};
    return devices;
}
void ibv_free_device_list(ibv_device**) {}
const char* ibv_get_device_name(ibv_device*) { return "test0"; }

ibv_context* ibv_open_device(ibv_device*)
{
    REQUIRE(opened == 0 && pipe(fds) == 0);
    ++opened;
    context.async_fd = fds[0];
    context.ops.post_send = Send;
    context.ops.poll_cq = Poll;
    return &context;
}

int ibv_close_device(ibv_context*)
{
    REQUIRE(!regions && !queues && !cqs && opened == 1);
    --opened;
    close(fds[0]);
    close(fds[1]);
    return 0;
}

int ibv_query_port(ibv_context*, std::uint8_t port, _compat_ibv_port_attr* out)
{
    if (port != 2) { return EINVAL; }
    ibv_port_attr attr{};
    attr.state = IBV_PORT_ACTIVE;
    attr.link_layer = IBV_LINK_LAYER_ETHERNET;
    attr.active_mtu = IBV_MTU_4096;
    attr.gid_tbl_len = 4;
    std::memcpy(static_cast<void*>(out), &attr, sizeof(attr));
    return 0;
}

int ibv_query_gid(ibv_context*, std::uint8_t port, int index, ibv_gid* gid)
{
    REQUIRE(port == 2);
    if (index != 3) { return EINVAL; }
    REQUIRE(inet_pton(AF_INET6, "::ffff:192.0.2.1", gid->raw) == 1);
    return 0;
}

int ibv_query_device(ibv_context*, ibv_device_attr* attr)
{
    attr->max_qp_wr = attr->max_cqe = kSqDepth;
    attr->max_qp_rd_atom = 16;
    attr->max_qp_init_rd_atom = 8;
    return 0;
}

int ibv_get_async_event(ibv_context* ctx, ibv_async_event* event)
{
    if (read(ctx->async_fd, event, sizeof(*event)) != sizeof(*event)) { return -1; }
    REQUIRE(published.exchange(false));
    return 0;
}
void ibv_ack_async_event(ibv_async_event*) { ++acknowledgements; }

ibv_pd* ibv_alloc_pd(ibv_context*) { return &pd; }
int ibv_dealloc_pd(ibv_pd*)
{
    REQUIRE(!regions && !queues && !cqs);
    return 0;
}

ibv_mr* ibv_reg_mr(ibv_pd*, void* address, std::size_t length, int access)
{
    lastRegistrationAddress = address;
    if (length == kSqDepth * kMaxRequest) {
        REQUIRE(!access);
        if (failRegister) { return nullptr; }
    } else {
        REQUIRE(access ==
                (IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE));
        if (failDeviceRegister && address == reinterpret_cast<void*>(0x100000000ULL)) {
            errno = EOPNOTSUPP;
            return nullptr;
        }
    }
    ++regions;
    auto* mr = new ibv_mr{};
    mr->lkey = 9;
    mr->rkey = 42;
    return mr;
}

// rdma-core can select this ABI for the same flags in unoptimized builds.
ibv_mr* ibv_reg_mr_iova2(ibv_pd* domain, void* address, std::size_t length, std::uint64_t iova,
                         unsigned int access)
{
    REQUIRE(iova == reinterpret_cast<std::uintptr_t>(address));
    return ibv_reg_mr(domain, address, length, static_cast<int>(access));
}

int ibv_dereg_mr(ibv_mr* mr)
{
    if (failDereg || regions == failDeregAt) { return EBUSY; }
    --regions;
    delete mr;
    return 0;
}

ibv_cq* ibv_create_cq(ibv_context* ctx, int depth, void* data, ibv_comp_channel*, int)
{
    REQUIRE(depth == static_cast<int>(kSqDepth));
    ++cqs;
    auto* cq = new Cq{};
    cq->context = ctx;
    cq->cq_context = data;
    cq->cqe = depth;
    return cq;
}

int ibv_destroy_cq(ibv_cq* cq)
{
    --cqs;
    delete static_cast<Cq*>(cq);
    return 0;
}

ibv_qp* ibv_create_qp(ibv_pd*, ibv_qp_init_attr* attr)
{
    REQUIRE(attr->qp_type == IBV_QPT_RC && attr->cap.max_send_wr == kSqDepth);
    REQUIRE(!attr->sq_sig_all && !attr->cap.max_recv_wr);
    if (failCreate) {
        errno = ENOMEM;
        return nullptr;
    }
    ++queues;
    attr->cap.max_inline_data = 32;
    latest = new ibv_qp{};
    latest->context = &context;
    latest->qp_num = ++nextQpn;
    latest->qp_context = attr->qp_context;
    latest->send_cq = attr->send_cq;
    return latest;
}

int ibv_modify_qp(ibv_qp* qp, ibv_qp_attr* attr, int mask)
{
    REQUIRE(mask & IBV_QP_STATE);
    if (attr->qp_state == failTransition) { return EINVAL; }
    switch (attr->qp_state) {
        case IBV_QPS_INIT:
            REQUIRE(qp->state == IBV_QPS_RESET && attr->port_num == 2);
            REQUIRE(attr->qp_access_flags & IBV_ACCESS_REMOTE_WRITE);
            REQUIRE(attr->qp_access_flags & IBV_ACCESS_REMOTE_READ);
            break;
        case IBV_QPS_RTR:
            REQUIRE(qp->state == IBV_QPS_INIT && attr->path_mtu == IBV_MTU_1024);
            REQUIRE(attr->dest_qp_num == 99 && attr->rq_psn == 300);
            REQUIRE(attr->ah_attr.grh.sgid_index == 3 && attr->ah_attr.grh.dgid.raw[15] == 2);
            REQUIRE(attr->ah_attr.is_global && attr->max_dest_rd_atomic == 12);
            break;
        case IBV_QPS_RTS:
            REQUIRE(qp->state == IBV_QPS_RTR && attr->sq_psn == 400);
            REQUIRE(attr->max_rd_atomic == 8 && attr->timeout == 18 && attr->retry_cnt == 7);
            break;
        case IBV_QPS_ERR: {
            auto& cq = *static_cast<Cq*>(qp->send_cq);
            for (const auto id : cq.outstanding) { cq.Flush(id); }
            cq.outstanding.clear();
            break;
        }
        default: REQUIRE(false);
    }
    qp->state = attr->qp_state;
    return 0;
}

int ibv_destroy_qp(ibv_qp* qp)
{
    if (failDestroy) { return EBUSY; }
    REQUIRE(qp->state == IBV_QPS_ERR);
    --queues;
    delete qp;
    return 0;
}

}  // extern "C"

namespace {

std::shared_ptr<Device> Open()
{
    SourceEndpoint source{};
    source.endpoint.ip = "192.0.2.9";
    source.endpoint.hcaName = "test0";
    source.endpoint.hcaPort = 2;
    source.gidIndex = 3;
    std::shared_ptr<Device> device;
    REQUIRE(!OpenDevice(source, {}, device).ok() && !device);
    source.endpoint.ip = "192.0.2.1";
    source.gidIndex = 4;
    REQUIRE(!OpenDevice(source, {}, device).ok() && !device);
    source.gidIndex = 3;
    REQUIRE(OpenDevice(source, {}, device).ok());
    return device;
}

Status Connect(Device& device, Queue& queue)
{
    roce::QpInfo local{};
    device.Describe(local);
    REQUIRE(local.gid[15] == 1 && local.mtu == 5);
    local.totalQpNum = 1;
    local.startPsn = 400;
    local.qpn[0] = queue.Number();
    auto peer = local;
    peer.gid[15] = 2;
    peer.mtu = 3;
    peer.startPsn = 300;
    peer.qpRdAtom = 12;
    peer.qpn[0] = 99;
    REQUIRE(queue.Connect(local, peer, 1).code == StatusCode::INVALID_ARGUMENT);
    return queue.Connect(local, peer, 0);
}

std::unique_ptr<Queue> Connected(Device& device)
{
    std::unique_ptr<Queue> queue;
    REQUIRE(device.CreateQueue(queue).ok() && Connect(device, *queue).ok());
    return queue;
}

void CheckLifetime(Device& device)
{
    std::array<std::byte, kMaxReply> reply{};
    MemoryRegion memory{};
    memory.addr = reinterpret_cast<std::uintptr_t>(reply.data());
    std::unique_ptr<Region> mr;
    REQUIRE(device.Register(memory, mr).code == StatusCode::INVALID_ARGUMENT);
    memory.size = reply.size();
    REQUIRE(device.Register(memory, mr).ok() && mr->rkey == 42);
    MemoryRegion deviceMemory = memory;
    deviceMemory.memoryType = kv::MemoryType::DEVICE;
    deviceMemory.addr = 0x100000000ULL;
    std::unique_ptr<Region> deviceMr;
    REQUIRE(device.Register(deviceMemory, deviceMr).ok() &&
            lastRegistrationAddress == reinterpret_cast<void*>(deviceMemory.addr));
    REQUIRE(deviceMr->Deregister());
    failDeviceRegister = true;
    REQUIRE(device.Register(deviceMemory, deviceMr).code == StatusCode::BUFFER_NOT_SUPPORTED);
    failDeviceRegister = false;
    failDereg = true;
    REQUIRE(!mr->Deregister() && mr->rkey == 42);
    failDereg = false;
    REQUIRE(mr->Deregister() && mr->Deregister() && !regions);

    std::unique_ptr<Queue> queue;
    failCreate = true;
    REQUIRE(!device.CreateQueue(queue).ok() && !queue && !regions && !cqs);
    failCreate = false;
    REQUIRE(device.CreateQueue(queue).ok());
    failTransition = IBV_QPS_RTR;
    REQUIRE(!Connect(device, *queue).ok());
    failTransition = IBV_QPS_UNKNOWN;
    REQUIRE(queue->Close());
    queue = Connected(device);
    failDestroy = true;
    REQUIRE(!queue->Close() && !regions && queues == 1 && cqs == 1);
    REQUIRE(queue->Connect({}, {}, 0).code == StatusCode::CONNECTION_ERROR);
    failDestroy = false;
    REQUIRE(queue->Close() && queue->Close() && !regions && !queues && !cqs);
}

void CheckPosting(Device& device)
{
    auto queue = Connected(device);
    auto peer = Connected(device);
    Packet small{};
    std::array<std::byte, kMaxRequest> inlineData{};
    small.bytes = inlineData.data();
    small.size = 32;
    small.sequence = 1;
    small.signaled = true;
    REQUIRE(peer->Post(&small, 1) == 1 && !regions);
    REQUIRE(sent[0].addr == reinterpret_cast<std::uintptr_t>(small.bytes));
    Completion done[2]{};
    REQUIRE(peer->Poll(done, 2) == 1 && done[0].sequence == 1);
    Packet packets[2]{};
    std::array<std::byte, kMaxRequest> data{};
    packets[0].bytes = packets[1].bytes = data.data();
    packets[0].size = 64;
    packets[0].sequence = 127;
    data[0] = std::byte{23};
    packets[1].size = kMaxRequest;
    packets[1].signaled = true;
    packets[1].sequence = 128;
    failRegister = true;
    REQUIRE(queue->Post(packets, 2) == 0 && !regions);
    failRegister = false;
    REQUIRE(queue->Post(packets, 2) == 2 && sent.size() == 2);
    data[0] = {};
    REQUIRE(*reinterpret_cast<std::byte*>(sent[0].addr) == std::byte{23});
    REQUIRE(regions == 1 && sent[0].addr != sent[1].addr);
    const auto active = sent;
    REQUIRE(!device.ReleaseSendBuffers());
    small.size = kMaxRequest;
    small.sequence = 2;
    REQUIRE(peer->Post(&small, 1) == 1 && regions == 1);
    REQUIRE(sent[0].addr != active[0].addr && sent[0].addr != active[1].addr);
    REQUIRE(peer->Poll(done, 2) == 1 && done[0].sequence == 2);
    REQUIRE(queue->Poll(done, 2) == 1 && done[0].sequence == 128);
    REQUIRE(done[0].type == Completion::Type::Sent && queue->Poll(done, 2) == 0);

    partial = true;
    packets[0].sequence = 129;
    packets[1].sequence = 130;
    REQUIRE(queue->Post(packets, 2) == 1 && sent.size() == 1);
    partial = false;
    REQUIRE(queue->Poll(done, 2) == 0);
    // A later signaled command can reuse the rejected suffix's SQ sequence.
    REQUIRE(queue->Post(packets + 1, 1) == 1 && queue->Poll(done, 2) == 1);
    REQUIRE(done[0].type == Completion::Type::Sent && done[0].sequence == 130);
    REQUIRE(queue->BeginDrain() && queue->Poll(done, 2) == 1);
    REQUIRE(done[0].type == Completion::Type::Drained && !done[0].sequence);
    REQUIRE(queue->Close());
    queue = Connected(device);
    packets[0].sequence = 1;
    packets[1].sequence = 2;
    REQUIRE(queue->Post(packets, 2) == 2);
    static_cast<Cq*>(latest->send_cq)->entries.front().status = IBV_WC_RETRY_EXC_ERR;
    REQUIRE(queue->Poll(done, 2) == 1);
    REQUIRE(done[0].type == Completion::Type::Error && done[0].sequence == 2);
    REQUIRE(queue->Poll(done, 2) == 0);
    packets[1].sequence = 3;
    REQUIRE(queue->Post(packets + 1, 1) == 1 && queue->Poll(done, 2) == 1);
    REQUIRE(done[0].type == Completion::Type::Sent && done[0].sequence == 3);
    partial = missingBadWr = true;
    packets[0].sequence = 4;
    packets[1].sequence = 5;
    REQUIRE(queue->Post(packets, 2) < 0 && !queue->BeginDrain());
    REQUIRE(queue->DeviceEvent() == kNoDeviceEvent && queue->Close());
    partial = missingBadWr = false;
}

void CheckDrain(Device& device)
{
    auto queue = Connected(device);
    auto& cq = *static_cast<Cq*>(latest->send_cq);
    std::vector<Packet> packets(kSqDepth);
    for (std::size_t i = 0; i < packets.size(); ++i) {
        packets[i].sequence = i + 1;
        static const std::byte payload[64]{};
        packets[i].bytes = payload;
        packets[i].size = sizeof(payload);
    }
    packets.back().signaled = true;
    cq.hold = true;
    REQUIRE(queue->Post(packets.data(), packets.size()));
    REQUIRE(queue->BeginDrain() && queue->BeginDrain());
    REQUIRE(!queue->Post(packets.data(), 1));
    REQUIRE(cq.entries.size() == kSqDepth);
    Completion done[17]{};
    std::uint64_t seen = 0;
    auto pollFlushes = [&] {
        const int n = queue->Poll(done, std::size(done));
        REQUIRE(n >= 0);
        for (int i = 0; i < n; ++i) {
            ++seen;
            REQUIRE(done[i].type == Completion::Type::Flush && done[i].sequence == seen);
        }
        return n;
    };
    // The signaled tail is still outstanding. An empty poll cannot end the drain.
    std::deque<ibv_wc> delayed;
    delayed.swap(cq.entries);
    REQUIRE(pollFlushes() == 0 && cq.entries.empty());
    delayed.swap(cq.entries);
    REQUIRE(pollFlushes() == 17 && cq.entries.size() == kSqDepth - seen);
    REQUIRE(pollFlushes() == 17 && cq.entries.size() == kSqDepth - seen);
    while (seen < kSqDepth) { REQUIRE(pollFlushes() > 0); }
    REQUIRE(seen == kSqDepth);
    REQUIRE(queue->Poll(done, 1) == 1 && done[0].type == Completion::Type::Drained);
    REQUIRE(!done[0].sequence && queue->Poll(done, 1) == 0);

    queue = Connected(device);
    auto& next = *static_cast<Cq*>(latest->send_cq);
    next.hold = true;
    REQUIRE(queue->Post(packets.data(), 4));
    for (const auto id : next.outstanding) { next.Flush(id); }
    next.outstanding.clear();
    next.entries.front().status = IBV_WC_RETRY_EXC_ERR;
    // The first error and two flushes are removed from the CQ in one call.
    // The remaining flush must reach the caller before drain completion.
    REQUIRE(queue->Poll(done, 3) == 3);
    for (unsigned i = 0; i < 3; ++i) {
        const auto type = i == 0 ? Completion::Type::Error : Completion::Type::Flush;
        REQUIRE(done[i].type == type && done[i].sequence == i + 1);
    }
    REQUIRE(!queue->Post(packets.data(), 1) && queue->BeginDrain());
    REQUIRE(queue->Poll(done, 3) == 1);
    REQUIRE(done[0].type == Completion::Type::Flush && done[0].sequence == 4);
    REQUIRE(queue->Poll(done, 3) == 1 && done[0].type == Completion::Type::Drained);

    queue = Connected(device);
    failTransition = IBV_QPS_ERR;
    REQUIRE(!queue->BeginDrain() && !queue->Post(packets.data(), 1));
    failTransition = IBV_QPS_UNKNOWN;
    REQUIRE(queue->Close());
    queue = Connected(device);
    // Unsignaled success has no CQE. No extra SEND may be posted in ERR.
    REQUIRE(queue->Post(packets.data(), 1) == 1 && queue->BeginDrain());
    REQUIRE(queue->Poll(done, 1) < 0);
    failDestroy = true;
    REQUIRE(!queue->Close());
    failDestroy = false;
    REQUIRE(queue->Close());

    // Fill the SQ again across two posts after retiring a complete prefix.
    // Only the signaled tail has a CQE. It covers the entire SQ.
    queue = Connected(device);
    REQUIRE(queue->Post(packets.data(), packets.size()));
    REQUIRE(queue->Poll(done, 1) == 1 && done[0].sequence == kSqDepth);
    for (auto& packet : packets) { packet.sequence += kSqDepth; }
    REQUIRE(queue->Post(packets.data(), packets.size() - 1));
    REQUIRE(queue->Post(&packets.back(), 1));
    REQUIRE(queue->BeginDrain());
    REQUIRE(queue->Poll(done, std::size(done)) == 1);
    REQUIRE(done[0].type == Completion::Type::Sent && done[0].sequence == 2 * kSqDepth);
    REQUIRE(queue->Poll(done, 1) == 1 && done[0].type == Completion::Type::Drained);
    REQUIRE(regions == 1);
    REQUIRE(queue->Close());

    // Two busy SQs need a second block. A partial shutdown must retain
    // exactly the remaining registration, and a retry must release it.
    queue = Connected(device);
    auto peer = Connected(device);
    for (auto& packet : packets) { packet.sequence -= kSqDepth; }
    REQUIRE(queue->Post(packets.data(), packets.size()) == static_cast<int>(kSqDepth));
    REQUIRE(peer->Post(packets.data(), 1) == 1 && regions == 2);
    REQUIRE(queue->Close() && peer->Close());
    failDeregAt = 1;
    REQUIRE(!device.ReleaseSendBuffers() && regions == 1);
    failDeregAt = 0;
}

void CheckFaultIsolation(std::shared_ptr<Device> device)
{
    auto healthy = Connected(*device);
    auto broken = Connected(*device);
    ibv_async_event event{};
    event.event_type = IBV_EVENT_QP_FATAL;
    event.element.qp = latest;
    Emit(event);
    Completion done{};
    REQUIRE(broken->Poll(&done, 1) < 0 && healthy->Poll(&done, 1) == 0);
    REQUIRE(broken->DeviceEvent() == IBV_EVENT_QP_FATAL &&
            healthy->DeviceEvent() == kNoDeviceEvent);
    REQUIRE(broken->BeginDrain() && broken->Poll(&done, 1) == 1);
    REQUIRE(done.type == Completion::Type::Drained);
    broken = Connected(*device);
    event.event_type = IBV_EVENT_CQ_ERR;
    event.element.cq = latest->send_cq;
    Emit(event);
    REQUIRE(broken->Poll(&done, 1) < 0 && healthy->Poll(&done, 1) == 0);
    REQUIRE(broken->DeviceEvent() == IBV_EVENT_CQ_ERR);
    REQUIRE(!broken->BeginDrain());
    for (auto type : {IBV_EVENT_QP_ACCESS_ERR, IBV_EVENT_QP_REQ_ERR, IBV_EVENT_PATH_MIG_ERR}) {
        broken = Connected(*device);
        event.event_type = type;
        event.element.qp = latest;
        Emit(event);
        REQUIRE(broken->Poll(&done, 1) < 0 && broken->DeviceEvent() == type);
    }
    broken = Connected(*device);
    REQUIRE(broken->BeginDrain());
    event.event_type = IBV_EVENT_CQ_ERR;
    event.element.cq = latest->send_cq;
    Emit(event);
    REQUIRE(broken->Poll(&done, 1) < 0);
    broken = Connected(*device);
    failPoll = true;
    REQUIRE(broken->Poll(&done, 1) < 0);
    REQUIRE(broken->DeviceEvent() == kNoDeviceEvent);
    failPoll = false;
    REQUIRE(!broken->BeginDrain());
    event.event_type = IBV_EVENT_PORT_ERR;
    event.element.port_num = 2;
    Emit(event);
    REQUIRE(healthy->Poll(&done, 1) < 0);
    REQUIRE(healthy->DeviceEvent() == IBV_EVENT_PORT_ERR);
    REQUIRE(healthy->BeginDrain() && healthy->Poll(&done, 1) == 1);
    REQUIRE(done.type == Completion::Type::Drained);
    auto replacement = Connected(*device);
    device.reset();
    REQUIRE(replacement->Poll(&done, 1) == 0);
    event.event_type = IBV_EVENT_DEVICE_FATAL;
    Emit(event);
    REQUIRE(replacement->Poll(&done, 1) < 0 && !replacement->BeginDrain());
    REQUIRE(replacement->DeviceEvent() == IBV_EVENT_DEVICE_FATAL);
}

}  // namespace

int main()
{
    auto device = Open();
    CheckLifetime(*device);
    CheckPosting(*device);
    CheckDrain(*device);
    failDereg = true;
    REQUIRE(!device->ReleaseSendBuffers() && regions == 1);
    failDereg = false;
    REQUIRE(device->ReleaseSendBuffers() && !regions);
    CheckFaultIsolation(std::move(device));
    REQUIRE(!opened && !regions && !queues && !cqs);
}
