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

#include <cstdint>
#include <ctime>
#include <string>
#include <vector>
#include "kv_client.h"
#include "request/request_orc.h"

struct KeyParts {
    std::uint16_t high{0};
    std::uint64_t low{0};
};

/** 单个测试任务的执行数据包（由单 key 行或一个 batch 组装，组装在 Scheduler） */
struct Request {
    std::string ns;                     // 经 IoContext.kvns 传递，须与对端 namespace 名一致
    std::string nsId;                   // input 原始数字 nsid（经 test conf ns_id_to_name 置换
                                        // 来源时非空，ns 为文字时为空），仅用于逐行日志回显
    std::vector<kv::CacheKey> keys;     // 完整 80 位 key 的十进制串构造
    std::vector<KeyParts> keyParts;     // 与 keys 逐项对应（明细日志回显用）
    std::vector<std::string> rawKeys;   // input 原文 key，与 keys 逐项对应
    std::vector<kv::KVBuffer> entries;  // 绑定已注册 buffer 与 offset
    bool prefix{false};                 // exist 批前缀开关：true 前缀匹配、false 精确匹配（缺省），
                                        // 仅 QUERY 提交时经 IoContext 下发
};

/** 按 testmode 生成待写入的 value 前缀（不补齐，尺寸 ≤ entry.length）：mode1 以原文 key、
 *  offset/length/毫秒时间戳拼种子串只写一次；mode2 用行尾 value 字段（超长截断，空则不写保持底色）
 */
std::vector<std::uint8_t> BuildValueBlock(const RequestOrc &entry, int testmode,
                                          std::int64_t seedTimeMs);
