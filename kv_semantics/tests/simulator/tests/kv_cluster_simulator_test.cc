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

#include <fstream>
#include <gtest/gtest.h>
#include <set>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include "KVCluster.h"
#include "detail/AgentCommand.h"
#include "detail/Process.h"

using namespace ucm::kv::simulator;
using namespace ucm::kv::simulator::detail;

namespace {

TEST(SyncPointTest, OrdersParticipantsAndResetsEachRound)
{
    SyncPoint sync;
    sync.LoadDependency({
        {{0, "checked"}, {1, "join"}  },
        {{1, "joined"},  {0, "delete"}}
    });
    sync.SetJitter(42, std::chrono::milliseconds(2));
    for (int round = 0; round < 2; ++round) {
        std::vector<int> order;
        ParallelFor({0, 1}, sync, [&](int id) {
            if (id == 0) {
                order.push_back(0);
                sync.Process(0, "checked");
                sync.Process(0, "delete");
                order.push_back(2);
            } else {
                sync.Process(1, "join");
                order.push_back(1);
                sync.Process(1, "joined");
            }
        });
        EXPECT_EQ(order, (std::vector<int>{0, 1, 2}));
    }
}

TEST(SyncPointTest, CancelsWaitersAndRejectsDuplicateWorkers)
{
    SyncPoint sync;
    sync.timeout = std::chrono::milliseconds(100);
    sync.LoadDependency({
        {{1, "missing"}, {0, "wait"}}
    });
    EXPECT_THROW(ParallelFor({0, 0}, sync, [](int) {}), std::invalid_argument);
    EXPECT_THROW(ParallelFor({0, 1}, sync,
                             [&](int id) {
                                 if (id == 1) throw std::logic_error("worker failed");
                                 sync.Process(id, "wait");
                             }),
                 std::logic_error);
    EXPECT_THROW(ParallelFor({0}, sync, [&](int id) { sync.Process(id, "wait"); }),
                 std::runtime_error);
}

TEST(KVClusterTopologyTest, StableIdsAndAddresses)
{
    KVCluster cluster({SIMULATOR_FAKE_AGENT_LIB});
    auto& first = cluster.AddNode();
    auto& second = cluster.AddNode();

    EXPECT_NE(first.Ip(), second.Ip());
    EXPECT_FALSE(first.IsRunning());

    // Removing a node must not renumber survivors or recycle IDs.
    cluster.RemoveNode(0);
    EXPECT_EQ(&second, &cluster.GetNode(1));
    EXPECT_EQ(cluster.AddNode().Id(), 2);
    EXPECT_EQ(cluster.Size(), 2u);
}

TEST(KVClusterTopologyTest, ValidateBeforeDispatch)
{
    KVCluster cluster({SIMULATOR_FAKE_AGENT_LIB});
    auto& first = cluster.AddGroup();
    auto& second = cluster.AddGroup();
    first.CreatePool("data", 2, {"a", "b"});

    EXPECT_THROW(first.CreatePool("data", 1, {}), std::invalid_argument);
    EXPECT_THROW(first.CreatePool("other", 1, {"a"}), std::invalid_argument);
    EXPECT_THROW(second.CreatePool("data", 1, {"a"}), std::invalid_argument);
    EXPECT_THROW(second.CreatePool("other", 0, {}), std::invalid_argument);
    EXPECT_THROW(second.CreatePool("other", 1, {""}), std::invalid_argument);
    EXPECT_THROW(second.CreatePool("other", 1, {"c", "c"}), std::invalid_argument);
    EXPECT_THROW(cluster.RemoveNode(0), std::logic_error);
    EXPECT_EQ(cluster.Size(), 2u);

    // Ordering is immaterial. Each group owns distinct nodes.
    second.CreatePool("data", 2, {"b", "a"});
    EXPECT_EQ(cluster.Size(), 4u);
    first.DeletePool("data");
    EXPECT_EQ(cluster.Size(), 2u);
    EXPECT_EQ(cluster.GetNode(2).Id(), 2);

    KVClusterConfig options{SIMULATOR_FAKE_AGENT_LIB};
    options.first_node_ip = "10.0.0.1";
    EXPECT_THROW(KVCluster{options}, std::invalid_argument);
}

TEST(KVClusterTopologyTest, RecreateSharedPool)
{
    KVCluster cluster({SIMULATOR_FAKE_AGENT_LIB});
    auto& first = cluster.AddGroup();
    auto& second = cluster.AddGroup();
    first.CreatePool("data", 2, {"a", "b"});
    second.CreatePool("data", 2, {"a", "b"});
    first.DeletePool("data");
    EXPECT_EQ(cluster.NodeIds(), std::vector<int>({2, 3}));

    // The surviving group still defines the namespace set.
    EXPECT_THROW(first.CreatePool("data", 1, {"a"}), std::invalid_argument);
    second.DeletePool("data");
    EXPECT_TRUE(cluster.NodeIds().empty());
    first.CreatePool("data", 2, {"a"});
    EXPECT_EQ(cluster.NodeIds(), std::vector<int>({4, 5}));
}

class AgentWorkerTest : public testing::Test {
protected:
    Directory directory;

    std::unique_ptr<Process> start(int id, const fs::path& lib = SIMULATOR_FAKE_AGENT_LIB)
    {
        // Negative IDs select the client observer in this fixture.
        const bool client = id < 0;
        std::vector<std::string> args{
            (resources() / (client ? "kv-client-agent-worker" : "kv-osd-agent-worker")).string(),
            lib.string()};
        auto worker =
            std::make_unique<Process>(directory.path, std::to_string(id), args, 0.5, true);

        Json init = {
            {"host", "127.0.0.1"},
            {"key",  "dummy"    }
        };
        if (client)
            init.update({
                {"refresh", 1},
                {"fetch",   2}
            });
        else
            init.update({
                {"id",        id              },
                {"uuid",      "fixture-uuid"  },
                {"address",   "127.0.0.1:6800"},
                {"heartbeat", 2               }
            });

        worker->call(init, 3);
        return worker;
    }
};

TEST_F(AgentWorkerTest, ResourceCommands)
{
    auto node = start(0);
    Json request;
    request["pool"] = "alpha";
    request["ids"] = {0, 2};
    request["ns"] = "images";

    for (auto op : {cmd::CreatePool, cmd::CreateNamespace, cmd::DeleteNamespace, cmd::DeletePool}) {
        request[cmd::Op] = op;
        EXPECT_EQ(node->call(request, 2), true);
    }

    // Check the ABI calls recorded by the fake Agent, including their order.
    std::ifstream log(directory.path / "commands");
    for (auto expected :
         {"create_crush_root", "create_ceph_pool", "delete_ceph_pool", "delete_crush_root"}) {
        std::string line;
        ASSERT_TRUE(std::getline(log, line));
        EXPECT_EQ(line, expected);
    }

    // The fixture rejects this member list through the completion callback.
    request["ids"] = {0, 3};
    EXPECT_THROW(node->call(request, 2), std::runtime_error);
    EXPECT_TRUE(node->running());
}

TEST_F(AgentWorkerTest, UnknownCommandKeepsChannelUsable)
{
    auto node = start(0);
    Json request;
    request[cmd::Op] = "unknown";
    try {
        node->call(request, 2);
        FAIL() << "Worker accepted an unknown command";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "Unsupported command");
    }

    request[cmd::Op] = cmd::StopHeartbeat;
    EXPECT_EQ(node->call(request, 2), true);
}

TEST_F(AgentWorkerTest, SuspendResumeAndKill)
{
    auto worker = start(0);
    worker->Signal(SIGSTOP);
    int status = 0;
    WaitFor(0.01, 2, "SIGSTOP",
            [&] { return waitpid(worker->pid(), &status, WUNTRACED | WNOHANG) == worker->pid(); });
    ASSERT_TRUE(WIFSTOPPED(status));

    worker->Signal(SIGCONT);
    Json request;
    request[cmd::Op] = cmd::StopHeartbeat;
    EXPECT_EQ(worker->call(request, 2), true);

    worker->Signal(SIGKILL);
    WaitFor(0.01, 2, "worker exit", [&] { return !worker->running(); });
    EXPECT_THROW(worker->Signal(SIGCONT), std::logic_error);
}

TEST_F(AgentWorkerTest, InvalidLibrary)
{
    EXPECT_ANY_THROW(start(0, resources() / "kv-osd-agent-worker"));
}

TEST_F(AgentWorkerTest, IndependentProcessesAndCleanup)
{
    std::map<int, std::unique_ptr<Process>> workers;
    for (int id = -1; id < 4; id++) workers[id] = start(id);

    std::ifstream log(directory.path / "agents");
    std::set<int> actual;
    int id, pid;
    while (log >> id >> pid) {
        ASSERT_GT(pid, 1);
        EXPECT_EQ(workers.at(id)->pid(), pid);
        EXPECT_NE(pid, getpid());
        EXPECT_TRUE(actual.insert(pid).second);
    }
    ASSERT_EQ(actual.size(), 5u);

    // The controller must never load the Agent library into its own process.
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);)
        EXPECT_EQ(line.find("libsimulator_fake_agent"), std::string::npos);

    ASSERT_EQ(kill(workers.at(0)->pid(), SIGKILL), 0);
    Json command;
    command[cmd::Op] = cmd::StopHeartbeat;
    EXPECT_ANY_THROW(workers.at(0)->call(command, 2));

    // A failed worker must not break the other control channels.
    for (auto op : {cmd::StopHeartbeat, cmd::StartHeartbeat}) {
        command[cmd::Op] = op;
        EXPECT_TRUE(workers.at(1)->call(command, 2).get<bool>());
    }
    for (int i : {-1, 1, 2, 3}) EXPECT_TRUE(workers.at(i)->running());

    workers.clear();
    for (auto child : actual) EXPECT_EQ(kill(child, 0), -1);
}

}  // namespace
