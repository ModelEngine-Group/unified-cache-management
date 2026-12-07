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

#include "request/request.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <ctime>
#include <string>
#include <vector>

std::vector<std::uint8_t> BuildValueBlock(const RequestOrc &entry, int testmode,
                                          std::time_t seedTime)
{
    // 只写前缀不补齐：后续内容保持启动 memset 的 'A' 底色或上次写入残留（缓冲复用）；
    // IO 长度由 entry.length 决定，与此处无关
    if (testmode == 2) {
        const std::size_t prefix =
            std::min(entry.value.size(), static_cast<std::size_t>(entry.length));
        return std::vector<std::uint8_t>(entry.value.begin(), entry.value.begin() + prefix);
    }

    std::array<char, 32> timeBuf{};
    std::tm tmNow{};
    // localtime 静态缓冲非线程安全（本函数经 buildTaskRequest 被多 worker 并发调用）；
    // localtime_r 写调用方栈上缓冲（POSIX，与线程命名/绑核同一 Linux 直调先例）
    if (localtime_r(&seedTime, &tmNow) != nullptr) {
        std::strftime(timeBuf.data(), timeBuf.size(), "%Y-%m-%d %H:%M:%S", &tmNow);
    }
    const std::string seed = std::to_string(entry.keyLow64) + " " +
                             std::to_string(entry.keyHigh16) + " " + std::to_string(entry.offset) +
                             " " + std::to_string(entry.length) + " " + timeBuf.data();
    const std::size_t prefix = std::min(seed.size(), static_cast<std::size_t>(entry.length));
    return std::vector<std::uint8_t>(seed.begin(), seed.begin() + prefix);
}
