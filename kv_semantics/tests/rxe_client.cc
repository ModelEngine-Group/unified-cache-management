// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

// Run only against an isolated test appliance. This program writes and deletes test keys.
#include <algorithm>
#include <arpa/inet.h>
#include <charconv>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
#include "kv_client.h"

namespace {
using kv::StatusCode;
constexpr char kNamespace[] = "rxe-test";
constexpr std::size_t kEntries = 4;
using Values = std::vector<std::byte>;

unsigned Number(std::string_view input, unsigned low, unsigned high)
{
    unsigned out{};
    const auto end = input.data() + input.size();
    auto parsed = std::from_chars(input.data(), end, out);
    if (parsed.ec != std::errc{} || parsed.ptr != end || out < low || out > high) {
        throw std::invalid_argument("numeric argument out of range");
    }
    return out;
}

kv::KvClientConfig Config(char** args)
{
    in_addr address{};
    for (int i : {1, 2}) {
        if (inet_pton(AF_INET, args[i], &address) != 1 || !address.s_addr) {
            throw std::invalid_argument("expected a local and a remote IPv4 address");
        }
    }
    kv::KvClientConfig config;
    auto& node = config.transportConfigs.emplace_back();
    node.nodeId = 1;
    node.attrs["kvns"] = kNamespace;
    auto& destination = node.endpoints.emplace_back();
    destination.ip = args[2];
    destination.port = Number(args[3], 1, 65535);
    const auto gid = Number(args[4], 0, 255);
    config.attrs = {
        {"provider.type",                  "cpu_roce"                                                      },
        {"srcIpConfig",                    std::string(args[1]) + ",0,master," + std::to_string(gid) + ",1"},
        {"node.type",                      "M800"                                                          },
        {"qp.num",                         "1"                                                             },
        {"io.prepare.cores.per.send.core", "1"                                                             },
        {"sge.group.capacity",             "32"                                                            },
        {"batch.io.num",                   "4"                                                             },
        {"max.inflight.wqe",               "32"                                                            },
        {"keepalive.timeout.s",            "0"                                                             },
        {"rdma.timeout.ms",                "5000"                                                          },
        {"io.send.timeout.ms",             "10000"                                                         },
        {"reconnection.interval.s",        "1"                                                             }
    };
    return config;
}

void Check(const char* op, const kv::Status& status)
{
    if (!status.ok()) {
        throw std::runtime_error(std::string(op) + " status " +
                                 std::to_string(static_cast<int>(status.code)) + " " +
                                 status.message);
    }
}

kv::TaskResult Wait(kv::KvClient& client, kv::TaskId id, const char* op,
                    StatusCode expected = StatusCode::OK)
{
    kv::TaskResult result;
    const auto status = client.Wait(id, 15000, result);
    if (status.code != expected || result.status.code != expected) {
        for (std::size_t i = 0; i < result.entryStatus.size(); ++i) {
            if (!result.entryStatus[i].ok()) {
                std::cerr << op << " entry " << i << " status "
                          << static_cast<int>(result.entryStatus[i].code) << '\n';
            }
        }
        Check(op, status);
        throw std::runtime_error(std::string(op) + " unexpected task result");
    }
    return result;
}

kv::MemoryRegion Region(Values& values)
{
    kv::MemoryRegion mr;
    mr.addr = reinterpret_cast<std::uintptr_t>(values.data());
    mr.size = values.size();
    return mr;
}

kv::KVBuffer Slice(const kv::RegisteredMemory& mr, const kv::CacheKey& key, std::size_t index,
                   std::size_t bytes)
{
    kv::KVBuffer io;
    io.key = key;
    io.buffer = {mr.region, mr.handle};
    io.buffer.region.addr += index * bytes;
    io.buffer.region.size = bytes;
    io.offset = 16;
    return io;
}

void Run(const kv::KvClientConfig& config, std::size_t bytes, bool recover)
{
    // Keep both MRs alive through shutdown, including exceptions and Wait timeouts.
    Values source(kEntries * bytes), target(source.size());
    auto client = kv::CreateKvClient();
    Check("Init", client->Init(config));
    std::vector<kv::RegisteredMemory> records;
    Check("RegisterRegions", client->RegisterRegions({Region(source), Region(target)}, records));
    if (records.size() != 2) { throw std::runtime_error("expected two registered regions"); }

    std::vector<kv::CacheKey> keys;
    std::vector<kv::KVBuffer> stores, loads;
    for (std::size_t i = 0; i < kEntries; ++i) {
        kv::BinaryKey key{};
        key[0] = std::byte{0x9d};
        key.back() = static_cast<std::byte>(i + 1);
        keys.push_back(kv::CacheKey::FromBytes(key));
        stores.push_back(Slice(records[0], keys.back(), i, bytes));
        loads.push_back(Slice(records[1], keys.back(), i, bytes));
        for (std::size_t j = 0; j < bytes; ++j) {
            source[i * bytes + j] = static_cast<std::byte>(i * 73 + j + (j >> 8) + 1);
        }
    }

    kv::TaskId id{};
    auto query = [&](const std::vector<std::uint8_t>& bitmap, unsigned prefix) {
        Check("QueryAsync", client->QueryAsync(kNamespace, keys, id));
        auto result = Wait(*client, id, "Query");
        if (!result.queryResult || result.queryResult->exists != bitmap ||
            result.queryResult->matchedKeyCount != prefix) {
            throw std::runtime_error("Query bitmap or prefix mismatch");
        }
    };
    const auto start = std::chrono::steady_clock::now();
    Check("StoreAsync", client->StoreAsync(kNamespace, stores, id));
    if (recover) {
        const auto failed = Wait(*client, id, "Store", StatusCode::PARTIAL_FAILED);
        if (failed.entryStatus.size() != kEntries ||
            !std::all_of(failed.entryStatus.begin(), failed.entryStatus.end(),
                         [](const auto& s) { return s.code == StatusCode::CONNECTION_ERROR; }) ||
            std::chrono::steady_clock::now() - start < std::chrono::seconds(1)) {
            throw std::runtime_error("lost response did not trigger expected path timeout");
        }
        // A lost response leaves the write outcome unknown. Read it back on
        // the next connection with the original MRs, without replaying Store.
        std::cout << "RXE missing response reported as connection error" << std::endl;
    } else {
        Wait(*client, id, "Store");
    }
    query({1, 1, 1, 1}, 4);
    Check("LoadAsync", client->LoadAsync(kNamespace, loads, id));
    Wait(*client, id, "Load");
    if (source != target) { throw std::runtime_error("Load bytes differ from Store"); }
    std::cout << "RXE Store/Query/Load verified 4 x " << bytes << " bytes" << std::endl;

    Check("DeleteAsync", client->DeleteAsync(kNamespace, {keys[1], keys[3]}, id));
    Wait(*client, id, "Delete");
    query({1, 0, 1, 0}, 1);
    std::fill(target.begin(), target.end(), std::byte{});
    Check("LoadAsync", client->LoadAsync(kNamespace, loads, id));
    const auto mixed = Wait(*client, id, "mixed Load", StatusCode::PARTIAL_FAILED);
    if (mixed.entryStatus.size() != keys.size()) {
        throw std::runtime_error("missing Load statuses");
    }
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const bool miss = i % 2;
        const auto first = target.begin() + i * bytes;
        const bool matches =
            miss ? std::all_of(first, first + bytes, [](auto b) { return b == std::byte{}; })
                 : std::equal(first, first + bytes, source.begin() + i * bytes);
        if (!matches || mixed.entryStatus[i].code !=
                            (miss ? StatusCode::ENTRY_KEY_NOT_FOUND : StatusCode::OK)) {
            throw std::runtime_error("mixed Load mismatch at entry " + std::to_string(i));
        }
    }
    std::cout << "RXE mixed hits and misses verified" << std::endl;

    // A single QP must retire its signaled SEND and reuse its 128-slot SQ.
    for (unsigned i = 0; i < 128; ++i) { query({1, 0, 1, 0}, 1); }
    Check("DeleteAsync", client->DeleteAsync(kNamespace, {keys[0], keys[2]}, id));
    Wait(*client, id, "final Delete");
    query({0, 0, 0, 0}, 0);
    Check("UnregisterRegions", client->UnregisterRegions(records));
    Check("Shutdown", client->Shutdown());
    std::cout << "RXE client PASS, SQ wrap, deletion and shutdown verified" << std::endl;
}
}  // namespace

int main(int argc, char** argv)
{
    const bool recover = argc == 7 && std::string_view(argv[6]) == "--recover";
    if (argc != 5 && argc != 6 && !recover) {
        std::cerr << "usage: " << argv[0]
                  << " <local-ipv4> <destination-ipv4> <tcp-port> <gid-index> [bytes-per-value "
                     "[--recover]]\n";
        return 2;
    }
    try {
        // The appliance limits values, including the remote offset, to 1 MiB.
        Run(Config(argv), argc >= 6 ? Number(argv[5], 1, (1U << 20) - 16) : 64, recover);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "RXE client failed: " << error.what() << '\n';
        return 1;
    }
}
