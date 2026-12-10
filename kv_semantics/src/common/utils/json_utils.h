/**
 * MIT License
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
#include <map>
#include <string>
#include <string_view>
#include <vector>
#include "kv_types.h"

namespace kv {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue>;

// Self-contained minimal JSON AST (zero external dependencies).
// Supports objects, arrays, strings, booleans, null, and unsigned decimal integers.
struct JsonValue {
    enum class Type { NULL_VALUE, BOOL, UINT, STRING, ARRAY, OBJECT };

    Type type{Type::NULL_VALUE};
    bool boolValue{false};
    std::uint64_t uintValue{0};
    std::string stringValue;
    JsonArray arrayValue;
    JsonObject objectValue;
};

// Parses a JSON string into a JsonValue AST.
Status ParseJson(std::string_view input, JsonValue& out);

// Reads and parses a JSON file into a JsonValue AST.
Status ParseJsonFile(const std::string& filePath, JsonValue& out);

// Required field getter: fails when `key` is missing, empty, or has a mismatched type.
Status GetField(const JsonObject& obj, const std::string& key, std::string& out);

// Optional field getters: leave `out` untouched and return OK when `key` is absent;
// fail when `key` is present with a mismatched type or out-of-range value.
Status TryGetField(const JsonObject& obj, const std::string& key, bool& out);
Status TryGetField(const JsonObject& obj, const std::string& key, std::uint32_t& out);
Status TryGetField(const JsonObject& obj, const std::string& key, std::uint64_t& out);
Status TryGetField(const JsonObject& obj, const std::string& key, std::string& out);
Status TryGetField(const JsonObject& obj, const std::string& key,
                   std::vector<std::uint32_t>& out);

}  // namespace kv
