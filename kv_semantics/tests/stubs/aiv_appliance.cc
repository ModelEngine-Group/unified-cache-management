// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "aiv_appliance.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <mutex>
#include <thread>
#include "../test_check.h"
#include "provider/aiv_roce/ra_path.h"
#include "provider/cpu_roce/device.h"

namespace kvclient::aiv_roce {
namespace {

namespace cpu = cpu_roce;
std::atomic<AivAppliance*> active{nullptr};
constexpr uint32_t kDepth = 128;

// Check local SEND buffers separately from the peer's remote rkey checks.
struct LocalMemory {
    std::mutex lock;
    std::map<uint32_t, MemoryRegion> regions;

    void Validate(uint32_t key, uint64_t address, uint32_t length)
    {
        std::lock_guard guard(lock);
        const auto it = regions.find(key);
        REQUIRE(it != regions.end());
        const auto& region = it->second;
        REQUIRE(address >= region.addr && length <= region.size);
        REQUIRE(address - region.addr <= region.size - length);
    }
};

struct MappedRegion final : Region {
    MappedRegion(std::shared_ptr<LocalMemory> table, std::unique_ptr<cpu::Region> registration,
                 const MemoryRegion& region)
        : memory(std::move(table)), remote(std::move(registration))
    {
        rkey = remote->rkey;
        lkey = rkey ^ 0x80000000U;
        std::lock_guard guard(memory->lock);
        REQUIRE(memory->regions.emplace(lkey, region).second);
    }
    ~MappedRegion() override { REQUIRE(Deregister()); }

    bool Deregister() noexcept override
    {
        if (!remote) { return true; }
        if (!remote->Deregister()) { return false; }
        std::lock_guard guard(memory->lock);
        REQUIRE(memory->regions.erase(lkey) == 1);
        remote.reset();
        return true;
    }

    std::shared_ptr<LocalMemory> memory;
    std::unique_ptr<cpu::Region> remote;
};

class TestQueue final : public Queue {
public:
    TestQueue(AivAppliance& fixture, std::shared_ptr<LocalMemory> table,
              std::unique_ptr<cpu::Queue> endpoint)
        : fixture_(fixture), memory_(std::move(table)), peer_(std::move(endpoint))
    {
        resource_ = {reinterpret_cast<uint64_t>(sq_),
                     reinterpret_cast<uint64_t>(cq_),
                     reinterpret_cast<uint64_t>(&sqDb_),
                     reinterpret_cast<uint64_t>(&cqDb_),
                     kDepth,
                     kDepth,
                     sizeof(sq_[0]),
                     sizeof(cq_[0]),
                     Number(),
                     Number(),
                     3,
                     0};
    }
    ~TestQueue() override { REQUIRE(Close()); }

    uint32_t Number() const noexcept override { return peer_->Number(); }
    const InDieQueue& Resources() const noexcept override { return resource_; }
    uint32_t DeviceEvent() const noexcept override { return event_.exchange(kNoEvent); }

    Status Connect(const roce::QpInfo& local, const roce::QpInfo& peer, std::size_t index) override
    {
        auto status = peer_->Connect(local, peer, index);
        if (status.ok()) {
            resource_.sl = local.sl;
            nic_ = std::thread([this] { Run(); });
        }
        return status;
    }

    bool BeginDrain() noexcept override
    {
        ++fixture_.drains;
        return peer_->BeginDrain();
    }

    bool Close() noexcept override
    {
        stop_ = true;
        if (nic_.joinable()) { nic_.join(); }
        return peer_->Close();
    }

private:
    // Decode the SQ independently of the code under test. Do not observe a WQE
    // before the AIV publishes its producer index, even if the owner bit matches.
    bool Submit()
    {
        const auto db = __atomic_load_n(&sqDb_, __ATOMIC_ACQUIRE);
        const auto count = static_cast<uint16_t>((db >> 32) - consumed_);
        if (!count || count == heldCount_) { return false; }
        REQUIRE(count <= kDepth && static_cast<uint32_t>(db) == Number());
        REQUIRE((db >> 48) == resource_.sl);
        std::array<cpu::Packet, kDepth> packets;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t index = consumed_ + i;
            const auto* wqe = sq_[index % kDepth];
            REQUIRE((wqe[0] & ~0x100U) == ((index & kDepth) ? 0U : 0x80U));
            REQUIRE(wqe[1] >= 64 && wqe[1] <= cpu::kMaxRequest && wqe[1] == wqe[8]);
            REQUIRE(wqe[2] == 0 && wqe[3] == 0x01000000U);
            REQUIRE(wqe[4] == 0 && wqe[5] == 0 && !wqe[6] && !wqe[7]);
            const uint64_t source = wqe[10] | (uint64_t{wqe[11]} << 32);
            memory_->Validate(wqe[9], source, wqe[8]);
            packets[i] = {index, wqe[8], (wqe[0] & 0x100U) != 0,
                          reinterpret_cast<const std::byte*>(source)};
            if (index && index % kDepth == 0) { ++fixture_.sqWraps; }
        }
        if (fixture_.observeHeld) {
            heldCount_ = count;
            fixture_.observeHeld(packets.data(), count);
            return false;
        }
        REQUIRE(peer_->Post(packets.data(), count) == count);
        consumed_ += count;
        return true;
    }

    void ObserveAck()
    {
        const auto db = __atomic_load_n(&cqDb_, __ATOMIC_ACQUIRE);
        if (!db) { return; }
        REQUIRE(static_cast<uint32_t>(db) == (0x03000000U | resource_.cqn));
        REQUIRE(db >> 56 == 1);
        const auto ack = static_cast<uint32_t>(db >> 32) & 0xffffffU;
        const auto count = (ack - acknowledged_) & 0xffffffU;
        REQUIRE(count <= produced_ - acknowledged_);
        if (count) {
            acknowledged_ += count;
            fixture_.acknowledgments += count;
        }
    }

    bool Complete()
    {
        ObserveAck();
        const auto available = kDepth - (produced_ - acknowledged_);
        if (!available) { return false; }
        cpu::Completion results[16];
        const int count = peer_->Poll(results, std::min(available, 16U));
        REQUIRE(count >= 0);
        for (int i = 0; i < count; ++i) {
            const auto& item = results[i];
            using Type = cpu::Completion::Type;
            // The underlying peer's drain notification is not a hardware CQE.
            if (item.type == Type::Drained) { continue; }
            while (item.type == Type::Flush && fixture_.holdFlush && !stop_) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            const uint32_t status = item.type == Type::Sent ? 0 : item.type == Type::Flush ? 5 : 2;
            auto* entry = cq_[produced_ % kDepth];
            entry[3] = Number();
            const uint32_t owner = (produced_ & kDepth) ? 0 : 0x80;
            const auto index = static_cast<uint32_t>(item.sequence);
            __atomic_store_n(entry, (index << 16) | (status << 8) | owner, __ATOMIC_RELEASE);
            ++produced_;
            if (item.type == Type::Flush) {
                ++fixture_.flushes;
                event_ = 1;  // QP fatal, delivered only after the failed WQE is visible.
            }
        }
        return count > 0;
    }

    void Run()
    {
        while (!stop_.load()) {
            const bool submitted = Submit();
            if (!Complete() && !submitted) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
        }
        ObserveAck();
    }

    AivAppliance& fixture_;
    std::shared_ptr<LocalMemory> memory_;
    std::unique_ptr<cpu::Queue> peer_;
    std::thread nic_;
    std::atomic<bool> stop_{false};
    mutable std::atomic<uint32_t> event_{kNoEvent};
    InDieQueue resource_{};
    alignas(64) uint32_t sq_[kDepth][16]{};
    alignas(64) uint32_t cq_[kDepth][16]{};
    uint64_t sqDb_{};
    uint64_t cqDb_{};
    uint32_t consumed_{};
    uint32_t heldCount_{};
    uint32_t produced_{};
    uint32_t acknowledged_{};
};

struct TestDevice final : Device {
    explicit TestDevice(AivAppliance& owner) : fixture(owner) {}
    void Describe(roce::QpInfo& local) const noexcept override { peer->Describe(local); }

    Status Register(const MemoryRegion& region, std::unique_ptr<Region>& out) override
    {
        REQUIRE(region.memoryType == kv::MemoryType::DEVICE);
        auto mapped = region;
        mapped.memoryType = kv::MemoryType::HOST;
        std::unique_ptr<cpu::Region> registration;
        auto status = peer->Register(mapped, registration);
        if (status.ok()) {
            out = std::make_unique<MappedRegion>(memory, std::move(registration), region);
        }
        return status;
    }

    Status CreateQueue(std::unique_ptr<Queue>& out) override
    {
        std::unique_ptr<cpu::Queue> queue;
        auto status = peer->CreateQueue(queue);
        if (status.ok()) { out = std::make_unique<TestQueue>(fixture, memory, std::move(queue)); }
        return status;
    }

    AivAppliance& fixture;
    std::shared_ptr<cpu::Device> peer;
    std::shared_ptr<LocalMemory> memory{std::make_shared<LocalMemory>()};
};

}  // namespace

AivAppliance::AivAppliance() { REQUIRE(active.exchange(this) == nullptr); }
AivAppliance::~AivAppliance() { REQUIRE(active.exchange(nullptr) == this); }

kv::KvClientConfig AivAppliance::Config() const
{
    kv::KvClientConfig config;
    config.defaultWaitTimeoutMs = 8000;
    config.attrs = {
        {"provider.type",           "aiv_roce"              },
        {"transport.device_id",     "0"                     },
        {"srcIpConfig",             "127.0.0.1,0,master,0,1"},
        {"sge.group.capacity",      "32"                    },
        {"max.inflight.wqe",        "128"                   },
        {"max.inflight.node",       "2"                     },
        {"qp.num",                  "1"                     },
        {"qp.max.inflight.io",      "256"                   },
        {"batch.io.num",            "16"                    },
        {"keepalive.timeout.s",     "0"                     },
        {"io.send.timeout.ms",      "6000"                  },
        {"busy.duration.s",         "0"                     },
        {"reconnection.interval.s", "1"                     }
    };
    auto& node = config.transportConfigs.emplace_back();
    node.nodeId = 1;
    node.deviceId = 0;
    node.providerType = kv::TransProviderType::AIV_ROCE;
    node.attrs["kvns"] = "demo,other";
    auto& dst = node.endpoints.emplace_back();
    dst.ip = "127.0.0.1";
    dst.port = peer.Port();
    return config;
}

Status OpenDevice(const SourceEndpoint& source, const ConnectionOptions& config, int deviceId,
                  std::shared_ptr<Device>& out)
{
    REQUIRE(deviceId == 0 && active.load() != nullptr);
    auto device = std::make_shared<TestDevice>(*active.load());
    auto status = cpu::OpenDevice(source, config, device->peer);
    if (status.ok()) { out = std::move(device); }
    return status;
}

}  // namespace kvclient::aiv_roce
