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
// This executable owns exactly one Agent handle for its entire lifetime.
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <nlohmann/json.hpp>
#include "detail/Process.h"

namespace {
using Json = nlohmann::json;
void* library;
template <class T>
T symbol(const char* name)
{
    auto address = dlsym(library, name);
    if (!address) throw std::runtime_error(std::string("Missing symbol ") + name);
    return reinterpret_cast<T>(address);
}
#define API(fn) symbol<decltype(&fn)>(#fn)
void check(int rc)
{
    if (rc) throw std::runtime_error("Agent error " + std::to_string(rc));
}
using ucm::kv::simulator::detail::receivePacket;
using ucm::kv::simulator::detail::sendPacket;
template <class Action>
void serve(int fd, Action action)
{
    sendPacket(fd, {
                       {"result", true}
    });
    for (;;) {
        auto msg = receivePacket(fd, -1);
        if (msg.is_null()) return;
        try {
            sendPacket(fd, {
                               {"result", action(msg)}
            });
        } catch (const std::exception& ex) {
            sendPacket(fd, {
                               {"error", ex.what()}
            });
        }
    }
}

const char* text(const Json& msg, const char* key)
{
    return msg.at(key).get_ref<const std::string&>().c_str();
}
int runWorker(int argc, char** argv, void (*entry)(int, const Json&))
{
    if (argc != 3) return 2;
    int fd = std::atoi(argv[2]);
    try {
        auto init = receivePacket(fd, -1);
        library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!library) throw std::runtime_error(dlerror());
        entry(fd, init);
        return 0;
    } catch (const std::exception& ex) {
        try {
            sendPacket(fd, {
                               {"error", ex.what()}
            });
        } catch (...) {
        }
        return 1;
    }
}

}  // namespace
