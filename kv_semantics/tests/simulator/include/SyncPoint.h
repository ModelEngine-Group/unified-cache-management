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
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ucm::kv::simulator {

// One instance per isolated cluster. Configure and reset only between batches.
class SyncPoint {
public:
    using Point = std::pair<int, std::string>;
    using Callback = std::function<void(const Point&, std::optional<bool>)>;
    static constexpr int AnyNode = -1;

    void LoadDependency(const std::vector<std::pair<Point, Point>>& edges)
    {
        dependencies.clear();
        for (const auto& [before, after] : edges) dependencies[after].insert(before);
        ClearTrace();
    }

    void SetCallBack(Point point, Callback callback) { callbacks[point] = std::move(callback); }
    void SetJitter(unsigned seed, std::chrono::milliseconds maximum)
    {
        if (maximum.count() < 0) throw std::invalid_argument("Negative jitter");
        maxDelay = maximum;
        randomSeed = seed;
    }
    void ClearTrace()
    {
        reached.clear();
        generators.clear();
        cancelled = false;
    }
    void Cancel()
    {
        std::lock_guard lock(mutex);
        cancelled = true;
        changed.notify_all();
    }

    void Process(int id, const std::string& stage, std::optional<bool> empty = {})
    {
        if (dependencies.empty() && callbacks.empty() && !maxDelay.count()) return;
        Point point{id, stage};
        std::unique_lock lock(mutex);
        auto waitUntil = [&](auto deadline, auto ready) {
            changed.wait_until(lock, deadline, [&] { return cancelled || ready(); });
            if (cancelled) throw std::runtime_error("Membership batch cancelled");
        };
        auto deps = dependencies.find(point);
        if (deps != dependencies.end()) {
            auto ready = [&] {
                for (const auto& prior : deps->second)
                    if (!reached.count(prior)) return false;
                return true;
            };
            waitUntil(std::chrono::steady_clock::now() + timeout, ready);
            if (!ready()) {
                cancelled = true;
                changed.notify_all();
                throw std::runtime_error("Sync timeout at node " + std::to_string(id) + " " +
                                         stage);
            }
        }
        if (cancelled) throw std::runtime_error("Membership batch cancelled");
        if (maxDelay.count()) {
            auto& rng = generators.try_emplace(id, randomSeed + id).first->second;
            auto delay = std::uniform_int_distribution<long long>(0, maxDelay.count())(rng);
            waitUntil(std::chrono::steady_clock::now() + std::chrono::milliseconds(delay),
                      [] { return false; });
        }
        auto callback = callbacks.find(point);
        if (callback == callbacks.end()) callback = callbacks.find({AnyNode, stage});
        if (callback != callbacks.end()) {
            lock.unlock();
            callback->second(point, empty);
            lock.lock();
        }
        reached.insert(point);
        changed.notify_all();
    }

    std::chrono::milliseconds timeout{30000};

private:
    std::mutex mutex;
    std::condition_variable changed;
    std::map<Point, std::set<Point>> dependencies;
    std::set<Point> reached;
    std::map<Point, Callback> callbacks;
    std::map<int, std::mt19937> generators;
    unsigned randomSeed = 0;
    std::chrono::milliseconds maxDelay{0};
    bool cancelled = false;
};

// One task per participant so no blocked predecessor can starve in a pool queue.
template <typename Function>
void ParallelFor(const std::vector<int>& ids, SyncPoint& sync, Function action)
{
    if (std::set<int>(ids.begin(), ids.end()).size() != ids.size())
        throw std::invalid_argument("Duplicate node in batch");
    sync.ClearTrace();
    std::promise<void> start;
    auto gate = start.get_future().share();
    std::vector<std::future<void>> tasks;
    std::mutex errors;
    std::exception_ptr failure;
    try {
        tasks.reserve(ids.size());
        for (int id : ids) {
            tasks.push_back(std::async(std::launch::async, [&, id] {
                try {
                    gate.get();
                    action(id);
                } catch (...) {
                    std::lock_guard lock(errors);
                    if (!failure) failure = std::current_exception();
                    sync.Cancel();
                }
            }));
        }
    } catch (...) {
        start.set_exception(std::current_exception());
        for (auto& task : tasks) task.wait();
        throw;
    }
    start.set_value();
    for (auto& task : tasks) task.get();
    if (failure) std::rethrow_exception(failure);
}

}  // namespace ucm::kv::simulator
