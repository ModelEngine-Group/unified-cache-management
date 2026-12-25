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

#pragma once
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ucm::kv::simulator {
class KVCluster;
namespace detail {
class Process;
}

class KVNode {
public:
    ~KVNode();
    void Start();
    void Stop();
    void AddToCluster();
    void RemoveFromCluster();
    void Restart();
    void Suspend();
    void Resume();
    void Kill();
    void StartHeartbeat();
    void StopHeartbeat();
    void MarkIn();
    void MarkOut();
    bool IsRunning() const;
    int Pid() const;
    int Id() const { return id; }
    const std::string& Ip() const { return ip; }

private:
    friend class KVCluster;
    friend class KVGroup;
    void StartWorker(bool markIn);
    std::string pool;
    std::vector<std::string> namespaces;

    KVNode(KVCluster& owner, int id, std::string address);
    detail::Process& Worker();
    void Command(std::string_view op);
    KVCluster& cluster;
    int id;
    std::string ip, uid, key;
    std::unique_ptr<detail::Process> worker;
};

}  // namespace ucm::kv::simulator
