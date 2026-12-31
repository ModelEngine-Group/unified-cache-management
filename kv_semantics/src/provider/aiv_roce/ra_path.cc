// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "ra_path.h"
#include <acl/acl_rt.h>
#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <cstring>
#include <dlfcn.h>
#include <hccp.h>
#include <limits>
#include <map>
#include <mutex>
#include <utility>
#include "device.h"
#include "device/in_die.h"

namespace kvclient::aiv_roce {
namespace {

Status Failure(const char* operation, int code)
{
    return Status::Error(StatusCode::CONNECTION_ERROR,
                         std::string(operation) + " failed (" + std::to_string(code) + ")");
}

// HCCP manages the offline network service by physical device. The ACL caller
// and the TSD service use the user-visible device number.
struct Session {
    RaInitConfig init{};
    std::uint32_t user{};
    void* tsd{};
    using CloseTsd = std::uint32_t (*)(std::uint32_t);
    CloseTsd closeTsd{};
    bool initialized{};
    bool owned{};
    void* rdevHandle{};
    std::size_t clients{};

    Status Start(std::uint32_t device, const rdev& nic)
    {
        // A process using HCCL can already have a device handle. Never
        // deinitialize someone else's RA service, device or memory.
        int rc = RaRdevGetHandle(nic.phyId, &rdevHandle);
        if (!rc && rdevHandle) { return Status::OK(); }
        if (rc != -ENODEV) { return Failure("RaRdevGetHandle", rc); }
        user = device;
        owned = true;
        tsd = dlopen("libtsdclient.so", RTLD_NOW | RTLD_LOCAL);
        if (!tsd) { return Status::Error(StatusCode::UNSUPPORTED, "cannot load libtsdclient.so"); }
        using OpenTsd = std::uint32_t (*)(std::uint32_t, std::uint32_t);
        const auto open = reinterpret_cast<OpenTsd>(dlsym(tsd, "TsdOpen"));
        const auto close = reinterpret_cast<CloseTsd>(dlsym(tsd, "TsdClose"));
        if (!open || !close) {
            return Status::Error(StatusCode::UNSUPPORTED, "missing TSD device entry points");
        }
        // This client runs on one local device. Disk endpoints are not TSD ranks.
        if (const auto status = open(user, 1)) { return Failure("TsdOpen", status); }
        closeTsd = close;
        init.phyId = nic.phyId;
        init.nicPosition = NETWORK_OFFLINE;
        init.hdcType = 6;  // HDC_SERVICE_TYPE_RDMA
        rc = RaInit(&init);
        if (rc) { return Failure("RaInit", rc); }
        initialized = true;
        RdevInitInfo options{};
        options.mode = NETWORK_OFFLINE;
        options.notifyType = NOTIFY;
        options.enabled2mbLite = true;
        void* handle{};
        rc = RaRdevInitV2(options, nic, &handle);
        if (rc || !handle) { return Failure("RaRdevInitV2", rc); }
        rdevHandle = handle;
        return Status::OK();
    }

    ~Session()
    {
        if (!owned) { return; }
        if (rdevHandle) { RaRdevDeinit(rdevHandle, NOTIFY); }
        if (initialized) { RaDeinit(&init); }
        if (closeTsd) { closeTsd(user); }
        if (tsd) { dlclose(tsd); }
    }
};

std::mutex sessionLock;
std::map<std::uint32_t, std::unique_ptr<Session>> sessions;

// A port is retained by all its QPs and registrations, even during startup
// rollback. Serialize the last release against concurrent device initialization.
struct Port {
    rdev nic{};
    std::uint32_t device{};
    Session* session{};
    std::array<std::uint8_t, HCCP_GID_RAW_LEN> gid{};
    std::mutex eventLock;
    TimePoint nextPoll{};
    std::uint32_t event{kNoEvent};

    Status Open(const SourceEndpoint& source, int deviceId)
    {
        if (deviceId < 0 || source.endpoint.protocol != kv::Protocol::ROCE ||
            inet_pton(AF_INET, source.endpoint.ip.c_str(), &nic.localIp.addr) != 1) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        std::int32_t physical = -1;
        const auto rc = aclrtGetPhyDevIdByUserDevId(deviceId, &physical);
        if (rc || physical < 0) { return Failure("aclrtGetPhyDevIdByUserDevId", rc); }
        device = static_cast<std::uint32_t>(deviceId);
        nic.family = AF_INET;
        nic.phyId = static_cast<std::uint32_t>(physical);
        // RA derives the RoCE GID from the interface IPv4 address. Check it
        // against every created QP, including handles supplied by HCCL.
        gid[10] = gid[11] = 0xff;
        std::memcpy(gid.data() + 12, &nic.localIp.addr, sizeof(in_addr));
        std::lock_guard guard(sessionLock);
        auto it = sessions.find(nic.phyId);
        if (it == sessions.end()) {
            auto created = std::make_unique<Session>();
            auto status = created->Start(device, nic);
            if (!status.ok()) { return status; }
            it = sessions.emplace(nic.phyId, std::move(created)).first;
        }
        session = it->second.get();
        ++session->clients;
        return Status::OK();
    }

    ~Port()
    {
        std::lock_guard guard(sessionLock);
        if (session && !--session->clients) { sessions.erase(nic.phyId); }
    }

    std::uint32_t Event() noexcept
    {
        // The AIV owns the send CQ. Never run a competing RA CQ consumer.
        // Link loss affects all QPs on this port, so sample it once per interval.
        std::lock_guard guard(eventLock);
        const auto now = std::chrono::steady_clock::now();
        if (now >= nextPoll) {
            PortStatus status{};
            const int rc = RaRdevGetPortStatus(session->rdevHandle, &status);
            // A negative status, including -1, must not alias kNoEvent.
            if (rc) {
                event = static_cast<std::uint32_t>(rc < 0 ? -std::int64_t{rc} : rc);
            } else {
                event =
                    status == PORT_STATUS_ACTIVE ? kNoEvent : static_cast<std::uint32_t>(status);
            }
            nextPoll = now + std::chrono::milliseconds{10};
        }
        return event;
    }
};

class Registration final : public Region {
public:
    explicit Registration(std::shared_ptr<Port> port) : port_(std::move(port)) {}
    ~Registration() override { Deregister(); }

    Status Register(const MemoryRegion& region)
    {
        if (region.memoryType != kv::MemoryType::DEVICE || !region.addr || !region.size ||
            region.addr > std::numeric_limits<std::uintptr_t>::max() - (region.size - 1) ||
            (region.deviceId >= 0 && static_cast<unsigned>(region.deviceId) != port_->device)) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        MrInfoT info{};
        info.addr = reinterpret_cast<void*>(region.addr);
        info.size = region.size;
        info.access = RA_ACCESS_LOCAL_WRITE | RA_ACCESS_REMOTE_WRITE | RA_ACCESS_REMOTE_READ;
        const int rc = RaRegisterMr(port_->session->rdevHandle, &info, &handle_);
        if (rc || !handle_) { return Failure("RaRegisterMr", rc); }
        lkey = info.lkey;
        rkey = info.rkey;
        return Status::OK();
    }

    bool Deregister() noexcept override
    {
        if (handle_ && RaDeregisterMr(port_->session->rdevHandle, handle_)) { return false; }
        handle_ = nullptr;
        return true;
    }

private:
    std::shared_ptr<Port> port_;
    void* handle_{};
};

class AiQueue final : public Queue {
public:
    explicit AiQueue(std::shared_ptr<Port> port) : port_(std::move(port)) {}
    ~AiQueue() override { Close(); }

    Status Create(std::uint32_t sl)
    {
        // One RC SEND per WQE. Software owns the completion queue and
        // requests signaling on individual WQEs.
        QpExtAttrs request{};
        request.version = QP_CREATE_WITH_ATTR_VERSION;
        request.qpMode = HCCP_RDMA_GDR_TMPL_MODE;
        request.cqAttr.sendCqDepth = kWindow;
        request.cqAttr.recvCqDepth = kWindow;
        request.qpAttr.qp_type = IBV_QPT_RC;
        request.qpAttr.cap.max_send_wr = request.cqAttr.sendCqDepth;
        request.qpAttr.cap.max_recv_wr = request.cqAttr.recvCqDepth;
        request.qpAttr.cap.max_send_sge = 1;
        request.qpAttr.cap.max_recv_sge = 1;
        request.dataPlaneFlag.bs.cqCstm = 1;
        AiQpInfo info{};
        int rc = RaAiQpCreate(port_->session->rdevHandle, &request, &info, &handle_);
        if (rc || !handle_) { return Failure("RaAiQpCreate", rc); }
        QpAttr attr{};
        rc = RaGetQpAttr(handle_, &attr);
        if (rc) { return Failure("RaGetQpAttr", rc); }
        const auto& sq = info.dataPlaneInfo.sq;
        const auto& cq = info.dataPlaneInfo.scq;
        resources_ = {sq.bufAddr,   cq.bufAddr, sq.dbReg, cq.dbReg, sq.depth, cq.depth,
                      sq.wqebbSize, cq.cqeSize, sq.wqn,   cq.cqn,   sl,       0};
        // Use the actual ring dimensions for indexing if the driver rounds up.
        // A full window of failed sends can produce one CQE per WQE.
        if (!ValidQueue(resources_) || sq.depth < kWindow || cq.depth < kWindow || !attr.qpn ||
            attr.qpn != sq.wqn || !std::equal(port_->gid.begin(), port_->gid.end(), attr.gid)) {
            return Status::Error(StatusCode::UNSUPPORTED, "incompatible IN_DIE queue or GID");
        }
        gidIndex_ = attr.gidIdx;
        return Status::OK();
    }

    std::uint32_t Number() const noexcept override { return resources_.qpn; }
    const InDieQueue& Resources() const noexcept override { return resources_; }

    Status Connect(const roce::QpInfo& local, const roce::QpInfo& peer, std::size_t i) override
    {
        if (!handle_ || i >= roce::kMaxQpPerLink || i >= local.totalQpNum || i >= peer.totalQpNum ||
            local.qpn[i] != Number() || !peer.qpn[i] || peer.qpn[i] > 0xffffff ||
            local.startPsn > 0xffffff || peer.startPsn > 0xffffff || peer.sl > 7 ||
            peer.rnrTimer > 31 || peer.mtu > roce::kMaxMtuCode || !local.mtu ||
            local.mtu > roce::kMaxMtuCode || local.retryCnt > 7 || !local.timeout ||
            local.timeout > 31 || !std::equal(port_->gid.begin(), port_->gid.end(), local.gid) ||
            std::all_of(std::begin(peer.gid), std::end(peer.gid),
                        [](auto byte) { return !byte; })) {
            return {StatusCode::INVALID_ARGUMENT, {}};
        }
        QosAttr qos{};
        qos.sl = peer.sl;
        qos.tc = peer.trafficClass;
        int rc = RaSetQpAttrQos(handle_, &qos);
        if (rc) { return Failure("RaSetQpAttrQos", rc); }

        // The disk exchanges QPN/PSN/GID over its own control channel. RA's
        // socket-based connect performs a different peer negotiation.
        TypicalQp src{}, dst{};
        src.qpn = Number();
        src.gidIdx = gidIndex_;
        src.psn = local.startPsn;
        src.sl = qos.sl;
        src.tc = qos.tc;
        src.retryCnt = local.retryCnt;
        src.retryTime = local.timeout;
        std::memcpy(src.gid, local.gid, sizeof(src.gid));
        dst.qpn = peer.qpn[i];
        dst.psn = peer.startPsn;
        std::memcpy(dst.gid, peer.gid, sizeof(dst.gid));
        rc = RaTypicalQpModify(handle_, &src, &dst);
        if (rc) { return Failure("RaTypicalQpModify", rc); }
        // The installed HCCP QpAttr exposes QPN, PSN and GID only. MTU is
        // consumed by the typical transition and is not returned by this API.
        // Keep the negotiated limit from the control channel as the source of
        // truth instead of reading a field that is absent in this SDK release.
        QpAttr actual{};
        rc = RaGetQpAttr(handle_, &actual);
        if (rc) { return Failure("RaGetQpAttr", rc); }
        if (actual.qpn != Number()) {
            return Status::Error(StatusCode::CONNECTION_ERROR, "HCCP returned an unexpected QPN");
        }
        resources_.sl = qos.sl;
        return Status::OK();
    }

    std::uint32_t DeviceEvent() const noexcept override { return port_->Event(); }

    bool BeginDrain() noexcept override
    {
        // Offline HCCP exposes PAUSE (RESET), not ERR. RESET can discard
        // pending CQEs. Leave settlement to genuine completions and replies.
        return false;
    }

    bool Close() noexcept override
    {
        // HDC consumes the handle even if the destroy request fails.
        if (auto* handle = std::exchange(handle_, nullptr)) { closed_ = RaQpDestroy(handle) == 0; }
        return closed_;
    }

private:
    std::shared_ptr<Port> port_;
    void* handle_{};
    InDieQueue resources_{};
    std::uint32_t gidIndex_{};
    bool closed_{true};
};

class RaDevice final : public Device {
public:
    RaDevice(std::shared_ptr<Port> port, const ConnectionOptions& options)
        : port_(std::move(port)),
          sl_(options.priority),
          tc_(options.tos),
          retries_(options.rdmaRetryTime)
    {
        // RC ACK timeout is 4.096 microseconds times 2^n.
        while (timeout_ < 31 && (4096LL << timeout_) / 1000000 < options.rdmaTimeout.count()) {
            ++timeout_;
        }
    }

    void Describe(roce::QpInfo& local) const noexcept override
    {
        std::copy(port_->gid.begin(), port_->gid.end(), local.gid);
        local.mtu = roce::kMaxMtuCode;
        local.sl = sl_;
        local.trafficClass = tc_;
        local.retryCnt = retries_;
        local.timeout = timeout_;
    }

    Status Register(const MemoryRegion& region, std::unique_ptr<Region>& out) override
    {
        auto registration = std::make_unique<Registration>(port_);
        auto status = registration->Register(region);
        if (status.ok()) { out = std::move(registration); }
        return status;
    }

    Status CreateQueue(std::unique_ptr<Queue>& out) override
    {
        auto queue = std::make_unique<AiQueue>(port_);
        auto status = queue->Create(sl_);
        if (status.ok()) { out = std::move(queue); }
        return status;
    }

private:
    std::shared_ptr<Port> port_;
    std::uint8_t sl_, tc_, retries_;
    std::uint8_t timeout_{1};
};

}  // namespace

Status OpenDevice(const SourceEndpoint& source, const ConnectionOptions& options, int deviceId,
                  std::shared_ptr<Device>& out)
{
    if (options.priority > 7 || options.tos > 255 || options.rdmaRetryTime > 7 ||
        options.rdmaTimeout.count() <= 0) {
        return {StatusCode::INVALID_ARGUMENT, {}};
    }
    auto port = std::make_shared<Port>();
    auto status = port->Open(source, deviceId);
    if (status.ok()) { out = std::make_shared<RaDevice>(std::move(port), options); }
    return status;
}

}  // namespace kvclient::aiv_roce
