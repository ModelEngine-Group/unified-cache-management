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
// Linux RC endpoint for CPU KV traffic. All verbs objects stay behind device.h.
#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <bitset>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <limits>
#include <mutex>
#include <poll.h>
#include <system_error>
#include <thread>
#include <vector>
#include "device.h"

namespace kvclient::cpu_roce {
namespace {

constexpr auto kAccess = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
constexpr unsigned kPsnMask = 0xffffff;
constexpr int kVerbsDepth = static_cast<int>(kSqDepth);

Status Failure(const char* operation, int rc = errno)
{
    const auto error = std::error_code(rc > 0 ? rc : EIO, std::generic_category());
    return Status::Error(StatusCode::IO_ERROR, std::string(operation) + ": " + error.message());
}

bool SourceGid(const std::string& ip, ibv_gid& gid)
{
    // RoCE represents an IPv4 address as an IPv4-mapped IPv6 GID.
    in_addr v4{};
    if (inet_pton(AF_INET, ip.c_str(), &v4) == 1) {
        if (v4.s_addr == INADDR_ANY || IN_MULTICAST(ntohl(v4.s_addr))) { return false; }
        gid.raw[10] = gid.raw[11] = 0xff;
        std::memcpy(gid.raw + 12, &v4, sizeof(v4));
        return true;
    }
    in6_addr v6{};
    if (inet_pton(AF_INET6, ip.c_str(), &v6) != 1 || IN6_IS_ADDR_UNSPECIFIED(&v6) ||
        IN6_IS_ADDR_MULTICAST(&v6)) {
        return false;
    }
    std::memcpy(gid.raw, &v6, sizeof(v6));
    return true;
}

std::uint8_t AckTimeout(std::chrono::milliseconds target)
{
    // RC timeout is 4.096 us * 2^n. Code zero would disable the timeout.
    std::uint8_t code = 1;
    while (code < 31 && (4096LL << code) / 1000000 < target.count()) { ++code; }
    return code;
}

// QPs and application registrations keep the PD and its event consumer alive
// independently of the Device handle returned to the connection manager.
struct Adapter {
    ibv_context* context{};
    ibv_pd* pd{};
    std::uint8_t port{};
    std::uint8_t gidIndex{};
    roce::QpInfo info{};
    std::uint8_t maxInitiator{};
    std::atomic<bool> fatal{false};
    std::atomic<std::uint32_t> portEvent{kNoDeviceEvent};
    std::atomic<std::uint64_t> generation{0};
    std::atomic<bool> stopping{false};
    std::thread events;

    // Non-inline SENDs borrow registered memory in this PD until their SQ
    // sequence is retired. Idle QPs do not pin a private copy of an entire SQ.
    struct SendBlock {
        alignas(64) std::array<std::array<std::byte, kMaxRequest>, kSqDepth> bytes;
        ibv_mr* mr;
    };
    std::mutex sendLock;
    std::vector<std::unique_ptr<SendBlock>> blocks;
    std::vector<ibv_sge> freeSends;

    void AddSlots(SendBlock& block) noexcept
    {
        for (auto& slot : block.bytes) {
            freeSends.push_back({reinterpret_cast<std::uintptr_t>(slot.data()), 0, block.mr->lkey});
        }
    }

    bool Acquire(ibv_sge* out, std::size_t count) noexcept
    {
        if (!count) { return true; }
        std::lock_guard guard(sendLock);
        // One post contains at most kSqDepth WRs. Reserve return capacity
        // before registration so that the CQ path never needs to allocate.
        if (freeSends.size() < count) {
            try {
                freeSends.reserve((blocks.size() + 1) * kSqDepth);
                blocks.push_back(std::make_unique<SendBlock>());
            } catch (const std::bad_alloc&) {
                return false;
            }
            auto& block = *blocks.back();
            block.mr = ibv_reg_mr(pd, block.bytes.data(), sizeof(block.bytes), 0);
            if (!block.mr) {
                blocks.pop_back();
                return false;
            }
            AddSlots(block);
        }
        std::copy_n(freeSends.end() - count, count, out);
        freeSends.resize(freeSends.size() - count);
        return true;
    }

    bool ReleaseSendBuffers() noexcept
    {
        std::lock_guard guard(sendLock);
        if (freeSends.size() != blocks.size() * kSqDepth) { return false; }
        freeSends.clear();
        while (!blocks.empty()) {
            auto& block = *blocks.back();
            if (ibv_dereg_mr(block.mr) != 0) {
                for (auto& remaining : blocks) { AddSlots(*remaining); }
                return false;
            }
            blocks.pop_back();
        }
        return true;
    }

    ~Adapter()
    {
        stopping = true;
        if (events.joinable()) { events.join(); }
        while (!ReleaseSendBuffers()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (pd) { ibv_dealloc_pd(pd); }
        if (context) { ibv_close_device(context); }
    }

    bool Active(ibv_port_attr& attrs) const noexcept
    {
        ibv_gid gid{};
        return ibv_query_port(context, port, &attrs) == 0 && attrs.state == IBV_PORT_ACTIVE &&
               attrs.link_layer == IBV_LINK_LAYER_ETHERNET && gidIndex < attrs.gid_tbl_len &&
               ibv_query_gid(context, port, gidIndex, &gid) == 0 &&
               std::memcmp(info.gid, gid.raw, sizeof(info.gid)) == 0;
    }

    void Handle(const ibv_async_event& event) noexcept
    {
        // Close may already be in ibv_destroy_qp/cq waiting for this event's
        // acknowledgement. Never acquire the queue mutex on this thread.
        switch (event.event_type) {
            case IBV_EVENT_CQ_ERR:
                static_cast<std::atomic<bool>*>(event.element.cq->cq_context)->store(true);
                break;
            case IBV_EVENT_QP_FATAL:
            case IBV_EVENT_QP_ACCESS_ERR:
            case IBV_EVENT_QP_REQ_ERR:
            case IBV_EVENT_PATH_MIG_ERR:
                static_cast<std::atomic<std::uint32_t>*>(event.element.qp->qp_context)
                    ->store(event.event_type);
                break;
            case IBV_EVENT_DEVICE_FATAL: fatal = true; break;
            case IBV_EVENT_PORT_ERR:
            case IBV_EVENT_GID_CHANGE: {
                ibv_port_attr attrs{};
                if (event.element.port_num == port &&
                    (event.event_type == IBV_EVENT_PORT_ERR || !Active(attrs))) {
                    portEvent = event.event_type;
                    ++generation;
                }
                break;
            }
            default: break;
        }
    }

    void Watch() noexcept
    {
        pollfd fd{context->async_fd, POLLIN, 0};
        while (!stopping) {
            const int ready = poll(&fd, 1, 50);
            if (ready == 0 || (ready < 0 && errno == EINTR)) { continue; }
            if (ready < 0 || !(fd.revents & POLLIN)) {
                stopping = true;
                break;
            }
            ibv_async_event event{};
            if (ibv_get_async_event(context, &event) != 0) {
                if (errno == EAGAIN || errno == EINTR) { continue; }
                stopping = true;
                break;
            }
            Handle(event);
            ibv_ack_async_event(&event);
        }
    }
};

class VerbsRegion final : public Region {
public:
    explicit VerbsRegion(std::shared_ptr<Adapter> adapter) : adapter_(std::move(adapter)) {}
    ~VerbsRegion() override
    {
        // Explicit deregistration reports failures to the caller. Destruction
        // cannot return a live rkey to the allocator on a transient failure.
        while (!Deregister()) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    }

    Status Register(const MemoryRegion& memory)
    {
        mr_ = ibv_reg_mr(adapter_->pd, reinterpret_cast<void*>(memory.addr), memory.size, kAccess);
        if (!mr_) {
            // There is no portable verbs capability bit for CUDA or Ascend peer memory.
            // Registration of the actual device pointer is the capability probe. A driver
            // refusal therefore has to be reported as an unsupported buffer instead of a
            // generic transport failure, so callers can select staging or another provider.
            const int error = errno;
            if (memory.memoryType == kv::MemoryType::DEVICE &&
                (error == EINVAL || error == ENODEV || error == ENOSYS ||
                 error == EOPNOTSUPP
#if defined(ENOTSUP) && ENOTSUP != EOPNOTSUPP
                 || error == ENOTSUP
#endif
                 )) {
                return Status::Error(
                    StatusCode::BUFFER_NOT_SUPPORTED,
                    "RoCE device memory is not DMA-visible to this NIC");
            }
            return Failure("ibv_reg_mr(application)", error);
        }
        rkey = mr_->rkey;
        return Status::OK();
    }

    bool Deregister() noexcept override
    {
        if (mr_ && ibv_dereg_mr(mr_) != 0) { return false; }
        mr_ = nullptr;
        rkey = 0;
        return true;
    }

private:
    std::shared_ptr<Adapter> adapter_;
    ibv_mr* mr_{};
};

class VerbsQueue final : public Queue {
public:
    explicit VerbsQueue(std::shared_ptr<Adapter> adapter)
        : adapter_(std::move(adapter)), generation_(adapter_->generation.load())
    {
    }

    ~VerbsQueue() override
    {
        while (!Close()) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    }

    Status Create()
    {
        ibv_port_attr port{};
        if (Faulted() || !adapter_->Active(port) || port.active_mtu < adapter_->info.mtu) {
            return Status::Error(StatusCode::CONNECTION_ERROR, "RoCE source no longer available");
        }
        cq_ = ibv_create_cq(adapter_->context, kVerbsDepth, &cqFailed_, nullptr, 0);
        if (!cq_) { return Failure("ibv_create_cq"); }
        ibv_qp_init_attr request{};
        request.qp_context = &qpEvent_;
        request.qp_type = IBV_QPT_RC;
        request.send_cq = request.recv_cq = cq_;
        request.cap.max_send_wr = kVerbsDepth;
        request.cap.max_send_sge = 1;
        qp_ = ibv_create_qp(adapter_->pd, &request);
        if (!qp_) { return Failure("ibv_create_qp"); }
        inlineBytes_ = request.cap.max_inline_data;
        number_ = qp_->qp_num;
        return Status::OK();
    }

    std::uint32_t Number() const noexcept override { return number_; }

    Status Connect(const roce::QpInfo& local, const roce::QpInfo& peer, std::size_t index) override
    {
        std::lock_guard guard(lock_);
        if (!qp_ || Faulted()) { return {StatusCode::CONNECTION_ERROR, {}}; }
        if (connected_) { return {StatusCode::RESOURCE_BUSY, {}}; }
        if (index >= roce::kMaxQpPerLink || index >= local.totalQpNum || index >= peer.totalQpNum ||
            local.qpn[index] != number_ || !peer.qpn[index] || peer.qpn[index] > kPsnMask ||
            peer.mtu > roce::kMaxMtuCode || peer.startPsn > kPsnMask || local.startPsn > kPsnMask ||
            peer.rnrTimer > 31 || peer.sl > 15 || local.retryCnt > 7 || local.rnrRetryCnt > 7 ||
            local.timeout > 31 ||
            std::all_of(std::begin(peer.gid), std::end(peer.gid), [](auto b) { return !b; })) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid RC handshake parameters");
        }

        ibv_qp_attr init{};
        init.qp_state = IBV_QPS_INIT;
        init.port_num = adapter_->port;
        init.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
        int rc = ibv_modify_qp(
            qp_, &init, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        if (rc) { return ModifyFailed("ibv_modify_qp(INIT)", rc); }

        ibv_qp_attr rtr{};
        rtr.qp_state = IBV_QPS_RTR;
        const auto& info = adapter_->info;
        rtr.path_mtu = static_cast<ibv_mtu>(peer.mtu ? std::min(peer.mtu, info.mtu) : info.mtu);
        rtr.dest_qp_num = peer.qpn[index];
        rtr.rq_psn = peer.startPsn;
        rtr.max_dest_rd_atomic = std::min(info.qpRdAtom, std::max<std::uint8_t>(1, peer.qpRdAtom));
        rtr.min_rnr_timer = peer.rnrTimer;
        auto& ah = rtr.ah_attr;
        ah.is_global = 1;
        ah.dlid = peer.lid ? peer.lid : 0xffff;
        ah.sl = peer.sl;
        ah.port_num = adapter_->port;
        ah.grh.sgid_index = adapter_->gidIndex;
        ah.grh.hop_limit = 64;
        ah.grh.traffic_class = peer.trafficClass;
        std::memcpy(ah.grh.dgid.raw, peer.gid, sizeof(peer.gid));
        rc = ibv_modify_qp(qp_, &rtr,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
        if (rc) { return ModifyFailed("ibv_modify_qp(RTR)", rc); }

        ibv_qp_attr rts{};
        rts.qp_state = IBV_QPS_RTS;
        rts.sq_psn = local.startPsn;
        rts.timeout = local.timeout;
        rts.retry_cnt = local.retryCnt;
        rts.rnr_retry = local.rnrRetryCnt;
        rts.max_rd_atomic = std::min(adapter_->maxInitiator, local.qpRdAtom);
        rc = ibv_modify_qp(qp_, &rts,
                           IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                               IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
        if (rc) { return ModifyFailed("ibv_modify_qp(RTS)", rc); }
        if (Faulted()) { return {StatusCode::CONNECTION_ERROR, {}}; }
        connected_ = true;
        return Status::OK();
    }

    std::uint32_t DeviceEvent() const noexcept override
    {
        if (cqFailed_) { return IBV_EVENT_CQ_ERR; }
        const auto event = qpEvent_.load();
        if (event != kNoDeviceEvent) { return event; }
        if (adapter_->fatal) { return IBV_EVENT_DEVICE_FATAL; }
        if (generation_ != adapter_->generation.load()) { return adapter_->portEvent.load(); }
        return kNoDeviceEvent;
    }

    int Post(const Packet* packets, std::size_t count) noexcept override
    {
        std::lock_guard guard(lock_);
        if (!connected_ || Faulted() || !packets || !count || count > kSqDepth) { return 0; }
        // The sender owns outstanding-sequence accounting. Refuse to alias any
        // slot inside this chain even before handing the first WR to the NIC.
        std::bitset<kSqDepth> used;
        std::array<ibv_sge, kSqDepth> sges;
        std::array<ibv_send_wr, kSqDepth> wr;
        std::size_t needed = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& packet = packets[i];
            const auto slot = packet.sequence % kSqDepth;
            if (!packet.bytes || !packet.sequence ||
                (i && packet.sequence != packets[i - 1].sequence + 1) ||
                packet.sequence - lastPolled_ > kSqDepth || !packet.size ||
                packet.size > kMaxRequest || used[slot] || outstanding_[slot].addr) {
                return 0;
            }
            used[slot] = true;
            if (packet.size > inlineBytes_) { ++needed; }
        }
        std::array<ibv_sge, kSqDepth> borrowed;
        if (!adapter_->Acquire(borrowed.data(), needed)) { return 0; }
        for (std::size_t i = 0; i < count; ++i) {
            const auto& packet = packets[i];
            const bool inlineSend = packet.size <= inlineBytes_;
            if (inlineSend) {
                sges[i] = {reinterpret_cast<std::uintptr_t>(packet.bytes), 0, 0};
            } else {
                auto& slot = outstanding_[packet.sequence % kSqDepth];
                slot = borrowed[--needed];
                std::memcpy(reinterpret_cast<void*>(slot.addr), packet.bytes, packet.size);
                sges[i] = slot;
            }
            sges[i].length = static_cast<std::uint32_t>(packet.size);
            auto& request = wr[i];
            request = {};
            request.wr_id = packet.sequence;
            request.sg_list = &sges[i];
            request.num_sge = 1;
            request.opcode = IBV_WR_SEND;
            request.send_flags = packet.signaled ? IBV_SEND_SIGNALED : 0;
            if (inlineSend) { request.send_flags |= IBV_SEND_INLINE; }
            request.next = i + 1 < count ? &wr[i + 1] : nullptr;
        }
        ibv_send_wr* bad{};
        if (ibv_post_send(qp_, wr.data(), &bad) != 0) {
            std::size_t accepted = 0;
            while (accepted < count && bad != &wr[accepted]) { ++accepted; }
            if (accepted == count) {
                // Unknown accepted extent. Fence DMA before releasing any slots.
                needsClose_ = true;
                return -1;
            }
            Release(packets[accepted].sequence, count - accepted);
            count = accepted;
        }
        for (std::size_t i = 0; i < count; ++i) {
            lastPosted_ = packets[i].sequence;
            if (packets[i].signaled) { lastSignaled_ = lastPosted_; }
        }
        return static_cast<int>(count);
    }

    bool BeginDrain() noexcept override
    {
        std::lock_guard guard(lock_);
        failed_ = true;
        if (!connected_ || CqFailed()) { return false; }
        if (draining_) { return true; }
        ibv_qp_attr error{};
        error.qp_state = IBV_QPS_ERR;
        if (ibv_modify_qp(qp_, &error, IBV_QP_STATE) != 0) { return false; }
        draining_ = true;
        return true;
    }

    int Poll(Completion* out, std::size_t capacity) noexcept override
    {
        std::unique_lock guard(lock_, std::try_to_lock);
        if (!guard) { return 0; }
        if (!connected_ || !out || !capacity) { return -1; }
        // During a drain the QP is intentionally in ERR, but its CQ must work.
        if (draining_ ? CqFailed() : Faulted()) { return -1; }
        std::array<ibv_wc, 32> entries;
        const int count =
            ibv_poll_cq(cq_, static_cast<int>(std::min(capacity, entries.size())), entries.data());
        if (count < 0) {
            needsClose_ = true;
            return -1;
        }
        if (draining_ && !count && !drainDone_) {
            if (lastPolled_ < lastSignaled_) { return 0; }
            // An unsignaled tail may already have succeeded without a CQE.
            // An empty CQ is not a fence. Require successful QP destruction.
            if (lastPolled_ != lastPosted_) {
                needsClose_ = true;
                return -1;
            }
            drainDone_ = true;
            out[0] = {Completion::Type::Drained, 0};
            return 1;
        }
        const auto previous = lastPolled_;
        for (int i = 0; i < count; ++i) {
            const auto& wc = entries[i];
            if (wc.wr_id <= lastPolled_ || wc.wr_id > lastPosted_) {
                needsClose_ = true;
                return -1;
            }
            lastPolled_ = wc.wr_id;
            if (wc.status == IBV_WC_WR_FLUSH_ERR) {
                failed_ = true;
                out[i] = {Completion::Type::Flush, wc.wr_id};
            } else if (wc.status != IBV_WC_SUCCESS || wc.opcode != IBV_WC_SEND) {
                out[i] = {Completion::Type::Error, wc.wr_id};
            } else {
                out[i] = {Completion::Type::Sent, wc.wr_id};
            }
        }
        Release(previous + 1, lastPolled_ - previous);
        return count;
    }

    bool Close() noexcept override
    {
        std::lock_guard guard(lock_);
        failed_ = true;  // A failed destroy permits only another Close.
        connected_ = false;
        if (qp_) {
            if (!draining_) {
                ibv_qp_attr error{};
                error.qp_state = IBV_QPS_ERR;
                ibv_modify_qp(qp_, &error, IBV_QP_STATE);
            }
            // Entering ERR alone does not prove that the last DMA is over.
            if (ibv_destroy_qp(qp_) != 0) { return false; }
            qp_ = nullptr;
            Release(0, kSqDepth);
        }
        if (cq_ && ibv_destroy_cq(cq_) != 0) { return false; }
        cq_ = nullptr;
        return true;
    }

private:
    void Release(std::uint64_t first, std::size_t count) noexcept
    {
        std::unique_lock guard(adapter_->sendLock, std::defer_lock);
        for (std::size_t i = 0; i < count; ++i) {
            auto& slot = outstanding_[(first + i) % kSqDepth];
            if (!slot.addr) { continue; }
            if (!guard) { guard.lock(); }
            adapter_->freeSends.push_back(slot);
            slot = {};
        }
    }

    bool CqFailed() const noexcept
    {
        return needsClose_ || cqFailed_ || adapter_->fatal || adapter_->stopping;
    }

    bool Faulted() const noexcept
    {
        return failed_ || qpEvent_ != kNoDeviceEvent || CqFailed() ||
               generation_ != adapter_->generation.load();
    }

    Status ModifyFailed(const char* name, int rc)
    {
        failed_ = true;
        return Failure(name, rc);
    }

    std::shared_ptr<Adapter> adapter_;
    const std::uint64_t generation_;
    std::mutex lock_;
    std::atomic<std::uint32_t> qpEvent_{kNoDeviceEvent};
    bool failed_{};
    bool needsClose_{};
    std::atomic<bool> cqFailed_{false};
    bool connected_{};
    bool draining_{};
    bool drainDone_{};
    std::uint64_t lastPosted_{};
    std::uint64_t lastSignaled_{};
    std::uint64_t lastPolled_{};
    std::uint32_t number_{};
    ibv_qp* qp_{};
    ibv_cq* cq_{};
    std::uint32_t inlineBytes_{};
    std::array<ibv_sge, kSqDepth> outstanding_{};
};

class VerbsDevice final : public Device {
public:
    explicit VerbsDevice(std::shared_ptr<Adapter> adapter) : adapter_(std::move(adapter)) {}

    bool ReleaseSendBuffers() noexcept override { return adapter_->ReleaseSendBuffers(); }

    void Describe(roce::QpInfo& local) const noexcept override
    {
        const auto& info = adapter_->info;
        std::memcpy(local.gid, info.gid, sizeof(info.gid));
        local.mtu = info.mtu;
        local.lid = info.lid;
        local.sl = info.sl;
        local.trafficClass = info.trafficClass;
        local.timeout = info.timeout;
        local.retryCnt = info.retryCnt;
        local.qpRdAtom = info.qpRdAtom;
    }

    Status Register(const MemoryRegion& memory, std::unique_ptr<Region>& out) override
    {
        if (adapter_->fatal || adapter_->stopping) { return {StatusCode::CONNECTION_ERROR, {}}; }
        if (memory.deviceId < -1) { return {StatusCode::INVALID_ARGUMENT, {}}; }
        if (memory.memoryType != kv::MemoryType::HOST &&
            memory.memoryType != kv::MemoryType::HOST_PINNED &&
            memory.memoryType != kv::MemoryType::DEVICE) {
            return {StatusCode::BUFFER_NOT_SUPPORTED, {}};
        }
        if (!memory.addr || !memory.size ||
            memory.size - 1 > std::numeric_limits<std::uintptr_t>::max() - memory.addr) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        auto region = std::unique_ptr<VerbsRegion>(new (std::nothrow) VerbsRegion(adapter_));
        if (!region) { return {StatusCode::RESOURCE_BUSY, {}}; }
        auto status = region->Register(memory);
        if (status.ok()) { out = std::move(region); }
        return status;
    }

    Status CreateQueue(std::unique_ptr<Queue>& out) override
    {
        auto queue = std::unique_ptr<VerbsQueue>(new (std::nothrow) VerbsQueue(adapter_));
        if (!queue) { return {StatusCode::RESOURCE_BUSY, {}}; }
        auto status = queue->Create();
        if (status.ok()) { out = std::move(queue); }
        return status;
    }

private:
    std::shared_ptr<Adapter> adapter_;
};

}  // namespace

Status OpenDevice(const SourceEndpoint& source, const ConnectionOptions& options,
                  std::shared_ptr<Device>& out)
{
    const auto& ep = source.endpoint;
    ibv_gid gid{};
    if (ep.protocol != kv::Protocol::ROCE || !ep.hcaPort || source.gidIndex > 255 ||
        !SourceGid(ep.ip, gid) || options.rdmaRetryTime > 7 || options.priority > 7 ||
        options.tos > 255 || options.rdmaTimeout.count() <= 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid RoCE source or QP options");
    }
    try {
        const std::unique_ptr<ibv_device*, decltype(&ibv_free_device_list)> devices(
            ibv_get_device_list(nullptr), ibv_free_device_list);
        if (!devices) { return Failure("ibv_get_device_list"); }
        for (auto** cursor = devices.get(); *cursor; ++cursor) {
            const auto* name = ibv_get_device_name(*cursor);
            if (!name || (!ep.hcaName.empty() && ep.hcaName != name)) { continue; }
            auto adapter = std::make_shared<Adapter>();
            adapter->context = ibv_open_device(*cursor);
            if (!adapter->context) {
                if (!ep.hcaName.empty()) { return Failure("ibv_open_device"); }
                continue;
            }
            adapter->port = ep.hcaPort;
            adapter->gidIndex = static_cast<std::uint8_t>(source.gidIndex);
            auto& info = adapter->info;
            std::memcpy(info.gid, gid.raw, sizeof(info.gid));
            ibv_port_attr port{};
            if (!adapter->Active(port)) { continue; }
            ibv_device_attr attr{};
            const int rc = ibv_query_device(adapter->context, &attr);
            if (rc != 0) { return Failure("ibv_query_device", rc); }
            if (attr.max_qp_wr < kVerbsDepth || attr.max_cqe < kVerbsDepth ||
                attr.max_qp_rd_atom < 1 || port.active_mtu < IBV_MTU_256 ||
                port.active_mtu > IBV_MTU_4096) {
                return Status::Error(StatusCode::UNSUPPORTED, "insufficient RC port capabilities");
            }
            info.lid = port.lid;
            info.mtu = static_cast<std::uint8_t>(port.active_mtu);
            info.qpRdAtom = static_cast<std::uint8_t>(std::min(attr.max_qp_rd_atom, 255));
            adapter->maxInitiator =
                static_cast<std::uint8_t>(std::clamp(attr.max_qp_init_rd_atom, 0, 255));
            info.sl = static_cast<std::uint8_t>(options.priority);
            info.trafficClass = static_cast<std::uint8_t>(options.tos);
            info.retryCnt = static_cast<std::uint8_t>(options.rdmaRetryTime);
            info.timeout = AckTimeout(options.rdmaTimeout);
            adapter->pd = ibv_alloc_pd(adapter->context);
            if (!adapter->pd) { return Failure("ibv_alloc_pd"); }
            const auto fd = adapter->context->async_fd;
            const int flags = fcntl(fd, F_GETFL);
            if (flags == -1 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) == -1) {
                return Failure("fcntl(verbs async_fd)");
            }
            adapter->events = std::thread(&Adapter::Watch, adapter.get());
            out = std::make_shared<VerbsDevice>(std::move(adapter));
            return Status::OK();
        }
        return Status::Error(StatusCode::NOT_FOUND, "no active RoCE port matching " + ep.ip +
                                                        " HCA " +
                                                        (ep.hcaName.empty() ? "*" : ep.hcaName) +
                                                        " port " + std::to_string(ep.hcaPort) +
                                                        " GID " + std::to_string(source.gidIndex));
    } catch (const std::bad_alloc&) {
        return {StatusCode::RESOURCE_BUSY, {}};
    } catch (const std::system_error& error) {
        return Status::Error(StatusCode::IO_ERROR, error.what());
    }
}

}  // namespace kvclient::cpu_roce
