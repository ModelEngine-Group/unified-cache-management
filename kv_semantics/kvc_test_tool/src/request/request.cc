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
#include <array>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <string>

std::string BuildValueSeed(const RequestOrc &entry, std::int64_t seedTimeMs)
{
    std::array<char, 32> timeBuf{};
    std::tm tmNow{};
    // 毫秒固定 3 位数字 0 补齐（0 毫秒输出 ".000"），保证种子串长度稳定
    const std::time_t seconds = seedTimeMs / 1000;
    const int millis = static_cast<int>(seedTimeMs % 1000);
    // localtime 静态缓冲非线程安全（本函数经 buildTaskRequest 被多 worker 并发调用）；
    // localtime_r 写调用方栈上缓冲（POSIX，与线程命名/绑核同一 Linux 直调先例）
    if (localtime_r(&seconds, &tmNow) != nullptr) {
        const std::size_t secLen =
            std::strftime(timeBuf.data(), timeBuf.size(), "%Y-%m-%d %H:%M:%S", &tmNow);
        if (secLen > 0) {
            std::snprintf(timeBuf.data() + secLen, timeBuf.size() - secLen, ".%03d", millis);
        }
    }
    return entry.rawKey + " " + std::to_string(entry.offset) + " " + std::to_string(entry.length) +
           " " + timeBuf.data();
}
