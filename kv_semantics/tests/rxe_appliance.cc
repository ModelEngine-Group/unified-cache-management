// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

// One-shot test peer for an isolated Soft-RoCE network. No SDK, provider or
// in-process data path is linked into this process. It owns the receive queue.
#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <endian.h>
#include <infiniband/verbs.h>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include "kv_types.h"
#include "provider/cpu_roce/roce_tcp_channel.h"
#include "provider/cpu_roce/roce_wire.h"

namespace {
using namespace kvclient::roce;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Key = std::pair<std::uint32_t, std::array<std::byte, 16>>;
constexpr unsigned kDepth = 32;
constexpr unsigned kBatch = 16;
constexpr unsigned kSlotBytes = 64 + kBatch * 36;
constexpr unsigned kValueBytes = 1U << 20;
constexpr unsigned kTimeoutMs = 10000;
constexpr unsigned kStore = 0x45, kLoad = 0x46, kDelete = 0x08, kExist = 0x0c, kProbe = 0xf4;

void Check(bool condition, const char* message)
{
    if (!condition) { throw std::runtime_error(message); }
}

void Check(const kv::Status& status)
{
    if (!status.ok()) { throw std::runtime_error(status.message); }
}

void CheckRc(int rc, const char* operation)
{
    if (rc) {
        throw std::runtime_error(std::string(operation) +
                                 " failed: " + std::strerror(rc > 0 ? rc : errno));
    }
}

unsigned Parse(const char* text, unsigned max)
{
    const auto* end = text + std::strlen(text);
    unsigned value{};
    const auto parsed = std::from_chars(text, end, value);
    Check(parsed.ec == std::errc{} && parsed.ptr == end && value <= max,
          "invalid numeric argument");
    return value;
}

std::uint32_t Word(const std::byte* src)
{
    std::uint32_t word;
    std::memcpy(&word, src, sizeof(word));
    return le32toh(word);
}

std::uint64_t Address(const std::byte* src)
{
    return Word(src) | (std::uint64_t{Word(src + 4)} << 32);
}

Message Receive(const TcpChannel& socket, std::uint8_t command, const std::uint8_t* first = nullptr)
{
    std::string error;
    std::array<std::uint8_t, kWireMaxFrameBytes> frame{};
    if (first) { frame[0] = *first; }
    const std::size_t skip = first ? 1 : 0;
    Check(socket.RecvAll(frame.data() + skip, kWireHeaderBytes - skip, kTimeoutMs, error));
    std::uint32_t length{};
    Check(PeekBodyLength(frame.data(), kWireHeaderBytes, length) && length <= kWireBodyBytes,
          "invalid handshake length");
    if (length) {
        Check(socket.RecvAll(frame.data() + kWireHeaderBytes, length, kTimeoutMs, error));
    }
    Message message;
    Check(DecodeMessage(frame.data(), kWireHeaderBytes + length, message, error));
    Check(message.cmd == command, "unexpected handshake command");
    return message;
}

struct Buffers {
    std::byte receives[kDepth][kSlotBytes];
    std::byte transfer[kValueBytes];
    std::byte reply[16 + kBatch / 2];
};

struct Stats {
    unsigned commands{}, stores{}, loads{}, deletes{}, queries{}, probes{};
    unsigned reads{}, writes{}, replies{};
};

struct Storage {
    std::size_t used{};
    std::map<Key, std::vector<std::byte>> objects;
};

class Appliance {
public:
    Appliance(Stats& stats, Storage& storage) : stats_(stats), storage_(storage) {}

    void Open(const char* address, const char* device, unsigned index)
    {
        in_addr ip{};
        Check(inet_pton(AF_INET, address, &ip) == 1 && ip.s_addr != INADDR_ANY,
              "specify a local IPv4 address");
        std::unique_ptr<ibv_device*, decltype(&ibv_free_device_list)> devices(
            ibv_get_device_list(nullptr), ibv_free_device_list);
        Check(bool(devices), "ibv_get_device_list failed");
        for (auto** d = devices.get(); *d; ++d) {
            if (!std::strcmp(ibv_get_device_name(*d), device)) {
                ctx_.reset(ibv_open_device(*d));
                break;
            }
        }
        Check(bool(ctx_), "cannot open RDMA device");
        ibv_port_attr port{};
        CheckRc(ibv_query_port(ctx_.get(), 1, &port), "ibv_query_port");
        Check(port.state == IBV_PORT_ACTIVE && port.link_layer == IBV_LINK_LAYER_ETHERNET &&
                  port.gid_tbl_len > static_cast<int>(index),
              "invalid RoCE port or GID index");
        ibv_gid gid{};
        CheckRc(ibv_query_gid(ctx_.get(), 1, index, &gid), "ibv_query_gid");
        std::array<std::uint8_t, 16> expected{};
        expected[10] = expected[11] = 0xff;
        std::memcpy(expected.data() + 12, &ip, 4);
        Check(std::memcmp(gid.raw, expected.data(), 16) == 0, "source IPv4 and GID differ");
        std::memcpy(local_.gid, gid.raw, 16);
        index_ = index;
        local_.lid = port.lid;
        local_.mtu = port.active_mtu;
        local_.totalQpNum = 1;
        local_.startPsn = 0x385ea;
        local_.qpRdAtom = 1;

        pd_.reset(ibv_alloc_pd(ctx_.get()));
        Check(bool(pd_), "ibv_alloc_pd failed");
        mr_.reset(ibv_reg_mr(pd_.get(), buffers_.get(), sizeof(Buffers), IBV_ACCESS_LOCAL_WRITE));
        Check(bool(mr_), "ibv_reg_mr failed, check memlock");
        receive_.reset(ibv_create_cq(ctx_.get(), kDepth, nullptr, nullptr, 0));
        send_.reset(ibv_create_cq(ctx_.get(), 2, nullptr, nullptr, 0));
        Check(receive_ && send_, "ibv_create_cq failed");
        ibv_qp_init_attr init{};
        init.qp_type = IBV_QPT_RC;
        init.send_cq = send_.get();
        init.recv_cq = receive_.get();
        init.cap.max_send_wr = 2;
        init.cap.max_recv_wr = kDepth;
        init.cap.max_send_sge = init.cap.max_recv_sge = 1;
        qp_.reset(ibv_create_qp(pd_.get(), &init));
        Check(bool(qp_), "ibv_create_qp failed");
        local_.qpn[0] = qp_->qp_num;
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = 1;
        CheckRc(ibv_modify_qp(qp_.get(), &attr,
                              IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS),
                "ibv_modify_qp INIT");
        for (unsigned i = 0; i < kDepth; ++i) { PostReceive(i); }
    }

    void Run(TcpChannel& listener, bool dropStoreReply)
    {
        std::string error;
        TcpChannel socket;
        Check(TcpChannel::Accept(listener, 60000, socket, error));
        if (!dropStoreReply) { listener.Close(); }
        Handshake(socket);
        auto deadline = Clock::now() + 60s;
        for (;;) {
            ibv_wc wc{};
            if (Poll(receive_.get(), IBV_WC_RECV, wc)) {
                Check(wc.wr_id < kDepth && wc.byte_len <= kSlotBytes, "invalid receive completion");
                Execute(buffers_->receives[wc.wr_id], wc.byte_len, dropStoreReply);
                PostReceive(wc.wr_id);
                deadline = Clock::now() + 60s;
                continue;
            }
            Check(Clock::now() < deadline, "idle session timed out");
            // A single-byte read allows a fragmented FIN without losing a partial frame.
            std::uint8_t first{};
            auto status = socket.RecvAll(&first, 1, 1, error);
            if (status.code == kv::StatusCode::TIMEOUT) { continue; }
            if (status.code == kv::StatusCode::CONNECTION_ERROR) { return; }
            Check(status);
            Receive(socket, kWireCmdDisconnect, &first);
            return;
        }
    }

private:
    void Handshake(const TcpChannel& socket)
    {
        std::vector<std::uint8_t> frame;
        std::string error;
        const auto hello = Receive(socket, kWireCmdCapability);
        Check(!hello.capabilityReply && hello.requestMajorVersion == kWireCapabilityMajorVersion,
              "invalid capability request");
        Capabilities limits;
        limits.keyLength = kv::kCacheKeySizeBytes;
        limits.ioqDepth = limits.ioqKeyBatch = limits.totalKeyBatch = kDepth;
        limits.storeKeyBatch = limits.retrieveKeyBatch = kBatch;
        limits.deleteKeyBatch = limits.existKeyBatch = kBatch;
        limits.bsrMdts = kValueBytes;
        Check(EncodeCapabilityReply(limits, frame));
        Check(socket.SendAll(frame.data(), frame.size(), kTimeoutMs, error));
        const auto peer = Receive(socket, kWireCmdConnectRequest).qp;
        Check(peer.totalQpNum == 1 && peer.qpn[0] && peer.qpn[0] <= 0xffffff &&
                  peer.startPsn <= 0xffffff && peer.mtu && peer.sl <= 15 && peer.rnrTimer <= 31,
              "bad RC peer parameters");
        ibv_qp_attr rtr{};
        rtr.qp_state = IBV_QPS_RTR;
        rtr.path_mtu = static_cast<ibv_mtu>(std::min(peer.mtu, local_.mtu));
        rtr.dest_qp_num = peer.qpn[0];
        rtr.rq_psn = peer.startPsn;
        rtr.max_dest_rd_atomic = 1;
        rtr.min_rnr_timer = peer.rnrTimer;
        rtr.ah_attr.is_global = 1;
        rtr.ah_attr.dlid = peer.lid ? peer.lid : 0xffff;
        rtr.ah_attr.port_num = 1;
        rtr.ah_attr.sl = peer.sl;
        auto& grh = rtr.ah_attr.grh;
        grh.sgid_index = index_;
        grh.hop_limit = 64;
        grh.traffic_class = peer.trafficClass;
        std::memcpy(grh.dgid.raw, peer.gid, 16);
        CheckRc(ibv_modify_qp(qp_.get(), &rtr,
                              IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                  IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
                "ibv_modify_qp RTR");
        ibv_qp_attr rts{};
        rts.qp_state = IBV_QPS_RTS;
        rts.sq_psn = local_.startPsn;
        rts.timeout = local_.timeout;
        rts.retry_cnt = local_.retryCnt;
        rts.rnr_retry = local_.rnrRetryCnt;
        rts.max_rd_atomic = 1;
        CheckRc(ibv_modify_qp(qp_.get(), &rts,
                              IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                  IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC),
                "ibv_modify_qp RTS");
        Check(EncodeConnectRequest(kWireCmdConnectResponse, local_, frame));
        Check(socket.SendAll(frame.data(), frame.size(), kTimeoutMs, error));
        Receive(socket, kWireCmdConnectDone);
        std::cout << "CONNECTED local_qpn=" << local_.qpn[0] << " peer_qpn=" << peer.qpn[0]
                  << std::endl;
    }

    void PostReceive(unsigned slot)
    {
        ibv_sge sge{reinterpret_cast<std::uintptr_t>(buffers_->receives[slot]), kSlotBytes,
                    mr_->lkey};
        ibv_recv_wr request{};
        request.wr_id = slot;
        request.sg_list = &sge;
        request.num_sge = 1;
        ibv_recv_wr* bad{};
        CheckRc(ibv_post_recv(qp_.get(), &request, &bad), "ibv_post_recv");
    }

    static bool Poll(ibv_cq* cq, ibv_wc_opcode opcode, ibv_wc& wc)
    {
        const int n = ibv_poll_cq(cq, 1, &wc);
        Check(n >= 0, "ibv_poll_cq failed");
        if (!n) { return false; }
        if (wc.status != IBV_WC_SUCCESS) { throw std::runtime_error(ibv_wc_status_str(wc.status)); }
        Check(wc.opcode == opcode, "unexpected completion opcode");
        return true;
    }

    // One outstanding data operation at a time. All accesses use remote addresses
    // and keys obtained from the SQE and the local registered scratch space.
    void Transfer(ibv_wr_opcode op, std::byte* data, std::uint32_t length, std::uint64_t remote,
                  std::uint32_t rkey)
    {
        Check(remote && length && remote <= UINT64_MAX - (length - 1), "invalid remote range");
        ibv_sge sge{reinterpret_cast<std::uintptr_t>(data), length, mr_->lkey};
        ibv_send_wr wr{};
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = op;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.wr.rdma.remote_addr = remote;
        wr.wr.rdma.rkey = rkey;
        ibv_send_wr* bad{};
        CheckRc(ibv_post_send(qp_.get(), &wr, &bad), "ibv_post_send");
        const auto deadline = Clock::now() + 5s;
        ibv_wc wc{};
        const bool read = op == IBV_WR_RDMA_READ;
        while (!Poll(send_.get(), read ? IBV_WC_RDMA_READ : IBV_WC_RDMA_WRITE, wc)) {
            Check(Clock::now() < deadline, "RDMA transfer timed out");
            std::this_thread::yield();
        }
        if (read) {
            ++stats_.reads;
        } else {
            ++stats_.writes;
        }
    }

    unsigned Data(const Key& key, const std::byte* entry, bool store)
    {
        const auto offset = Word(entry);
        const auto length = Word(entry + 28) & 0xffffff;
        const auto rkey = (Word(entry + 32) << 8) | (Word(entry + 28) >> 24);
        const auto remote = Address(entry + 20);
        Check(entry[35] == std::byte{0x40} && length && length <= kValueBytes, "bad data pointer");
        if (offset > kValueBytes - length) { return 4; }
        const auto end = offset + length;
        if (store) {
            auto& value = storage_.objects[key];
            Check(storage_.objects.size() <= 4096, "too many test keys");
            if (end > value.size()) {
                storage_.used += end - value.size();
                Check(storage_.used <= 64 * kValueBytes, "test store full");
                value.resize(end);
            }
            Transfer(IBV_WR_RDMA_READ, buffers_->transfer, length, remote, rkey);
            std::memcpy(value.data() + offset, buffers_->transfer, length);
            ++stats_.stores;
            return 0;
        }
        const auto it = storage_.objects.find(key);
        if (it == storage_.objects.end()) { return 3; }
        if (end > it->second.size()) { return 4; }
        std::memcpy(buffers_->transfer, it->second.data() + offset, length);
        Transfer(IBV_WR_RDMA_WRITE, buffers_->transfer, length, remote, rkey);
        ++stats_.loads;
        return 0;
    }

    void Execute(const std::byte* bytes, unsigned length, bool dropStoreReply)
    {
        Check(length >= 64, "truncated SQE");
        const auto op = Word(bytes) & 0xff;
        const auto cid = Word(bytes) >> 16;
        const bool data = op == kStore || op == kLoad;
        const bool probe = op == kProbe;
        Check(data || op == kDelete || op == kExist || probe, "invalid opcode");
        Check(cid && (Word(bytes) & 0xff00) == (probe ? 0x2000U : 0x6000U),
              "missing rflag or bad CID");
        const auto count = Word(bytes + 40) & 0xffff;
        const auto stride = data ? 36U : 16U;
        Check((count == 0) == probe && count <= kBatch && length == 64 + count * stride &&
                  Word(bytes + 32) == count * stride &&
                  Word(bytes + 36) == (probe ? 0U : 0x01000000U) &&
                  (Word(bytes + 40) >> 16) == unsigned(op == kExist),
              "bad batch descriptor");
        const auto remote = Address(bytes + 12);
        const auto rkey = Word(bytes + 20);
        Check(remote && !(remote % 4) && remote <= UINT64_MAX - sizeof(buffers_->reply) && rkey,
              "invalid reply descriptor");
        ++stats_.commands;
        if (probe) { ++stats_.probes; }
        auto& reply = buffers_->reply;
        std::memset(reply, 0, sizeof(reply));
        auto* result = reply + 16;
        unsigned status = 0;
        std::uint32_t hits = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto* entry = bytes + 64 + i * stride;
            Key key{Word(bytes + 4), {}};
            std::memcpy(key.second.data(), entry + (data ? 4 : 0), 16);
            Check(key.second != Key::second_type{}, "invalid all-zero key");
            if (data) {
                const auto code = Data(key, entry, op == kStore);
                if (code) { status = 0x732; }
                result[i / 2] |= static_cast<std::byte>(code << (4 * (i % 2)));
            } else if (op == kExist) {
                ++stats_.queries;
                if (storage_.objects.count(key)) {
                    result[i / 8] |= static_cast<std::byte>(1U << (i % 8));
                    ++hits;
                } else {
                    status = 0x732;
                }
            } else {
                ++stats_.deletes;
                const auto it = storage_.objects.find(key);
                if (it != storage_.objects.end()) {
                    storage_.used -= it->second.size();
                    storage_.objects.erase(it);
                }
            }
        }

        if (dropStoreReply) {
            Check(stats_.commands == 1 && op == kStore && !status, "unexpected replay");
            std::cout << "Store executed, response withheld" << std::endl;
            return;
        }

        // Complete all data transfers and the result bitmap before publishing
        // DWORD3. A SEND completion on the client never serves as the result.
        const auto n = data ? (count + 1) / 2 : (count + 7) / 8;
        const auto header = htole32(hits);
        std::memcpy(reply, &header, sizeof(header));
        Transfer(IBV_WR_RDMA_WRITE, reply, 16 + (status ? n : 0), remote, rkey);
        const auto marker = htole32((status << 17) | cid);
        std::memcpy(reply + 12, &marker, sizeof(marker));
        Transfer(IBV_WR_RDMA_WRITE, reply + 12, 4, remote + 12, rkey);
        ++stats_.replies;
    }

    Stats& stats_;
    QpInfo local_{};
    unsigned index_{};
    Storage& storage_;
    // Reverse destruction releases the QP before CQs, MR and backing memory.
    std::unique_ptr<Buffers> buffers_{std::make_unique<Buffers>()};
    std::unique_ptr<ibv_context, decltype(&ibv_close_device)> ctx_{nullptr, ibv_close_device};
    std::unique_ptr<ibv_pd, decltype(&ibv_dealloc_pd)> pd_{nullptr, ibv_dealloc_pd};
    std::unique_ptr<ibv_mr, decltype(&ibv_dereg_mr)> mr_{nullptr, ibv_dereg_mr};
    std::unique_ptr<ibv_cq, decltype(&ibv_destroy_cq)> receive_{nullptr, ibv_destroy_cq};
    std::unique_ptr<ibv_cq, decltype(&ibv_destroy_cq)> send_{nullptr, ibv_destroy_cq};
    std::unique_ptr<ibv_qp, decltype(&ibv_destroy_qp)> qp_{nullptr, ibv_destroy_qp};
};

}  // namespace

int main(int argc, char** argv)
{
    Stats stats;
    int rc = 0;
    try {
        const bool recover = argc == 6 && std::string_view(argv[5]) == "--recover";
        Check(argc == 5 || recover, "usage: rxe_appliance <ip> <port> <device> <gid> [--recover]");
        const auto port = Parse(argv[2], 65535);
        Check(port, "port zero is invalid");
        Storage storage;
        TcpChannel listener;
        std::string error;
        Check(TcpChannel::Listen(argv[1], port, 1, listener, error));
        for (unsigned session = 0; session < (recover ? 2U : 1U); ++session) {
            Appliance peer(stats, storage);
            peer.Open(argv[1], argv[3], Parse(argv[4], 255));
            if (!session) { std::cout << "READY " << argv[1] << ' ' << port << std::endl; }
            peer.Run(listener, recover && !session);
        }
    } catch (const std::exception& e) {
        std::cerr << "appliance error: " << e.what() << std::endl;
        rc = 1;
    }
    std::cout << "commands=" << stats.commands << " replies=" << stats.replies
              << " stores=" << stats.stores << " loads=" << stats.loads
              << " deletes=" << stats.deletes << " queries=" << stats.queries
              << " probes=" << stats.probes << " rdma_reads=" << stats.reads
              << " rdma_writes=" << stats.writes << std::endl;
    return rc;
}
