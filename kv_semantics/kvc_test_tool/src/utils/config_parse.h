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

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

/** 配置键值解析工具（ConfigUtil 与 LogConfigUtil 共用）：缺 key / 坏值抛
 * std::runtime_error，由调用方统一 catch */
namespace config_parse {

std::string RequireValue(const std::unordered_map<std::string, std::string> &values,
                         const std::string &key);

int ParseInt(const std::string &key, const std::string &value);

std::int64_t ParseInt64(const std::string &key, const std::string &value);

std::size_t ParseSize(const std::string &key, const std::string &value);

int RequireInt(const std::unordered_map<std::string, std::string> &values, const std::string &key);

int OptionalInt(const std::unordered_map<std::string, std::string> &values, const std::string &key,
                int fallback);

std::string OptionalValue(const std::unordered_map<std::string, std::string> &values,
                          const std::string &key, const std::string &fallback);

std::int64_t RequireInt64(const std::unordered_map<std::string, std::string> &values,
                          const std::string &key);

std::size_t RequireSize(const std::unordered_map<std::string, std::string> &values,
                        const std::string &key);

}  // namespace config_parse
