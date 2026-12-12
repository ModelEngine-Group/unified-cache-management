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
#include <string>

enum class OrcOp { GET, PUT, EXIST, DELETE };

/** exist/delete 无数据面：请求只按 key 提交（不携带 offset/length/value） */
inline bool IsKeyOnlyOp(OrcOp op) { return op == OrcOp::EXIST || op == OrcOp::DELETE; }

/** input.txt 单条指令的原始解析结果（仅承载输入文件信息，不做执行侧加工）：key 为 80 位内
 *  十进制整数，拆低 64 位（keyLow64）与 bit64-79（keyHigh16，testmode=1 的 value 种子也用），
 *  执行时由两者拼回完整 80 位数值串构造 CacheKey */
struct RequestOrc {
    OrcOp op{OrcOp::GET};
    std::string ns;  // 经 IoOptions.kvns 传递，须与对端 namespace 名一致
    std::uint64_t keyLow64{0};
    std::uint16_t keyHigh16{0};
    std::string rawKey;       // input 原文 key，明细日志用
    std::uint32_t offset{0};  // 块内偏移，入 KVBuffer.offset
    std::uint32_t length{0};  // 值 buffer 需求尺寸
    std::string value;        // 行尾 value 字段，testmode=2 生效
};
