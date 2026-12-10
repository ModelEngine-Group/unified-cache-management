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
#include "json_utils.h"

#include <cctype>
#include <charconv>
#include <fstream>
#include <limits>
#include <sstream>
#include <utility>

namespace kv {
namespace {

constexpr std::size_t kMaxJsonNestingDepth = 64;

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    Status Parse(JsonValue& out)
    {
        SkipWhitespace();
        auto status = ParseValue(out, 0);
        if (!status.ok()) { return status; }
        SkipWhitespace();
        if (pos_ != input_.size()) {
            return Error("unexpected trailing characters in JSON");
        }
        return Status::OK();
    }

private:
    Status Error(const std::string& detail) const
    {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "JSON parse error at offset " + std::to_string(pos_) + ": " + detail);
    }

    void SkipWhitespace()
    {
        while (pos_ < input_.size() &&
               std::isspace(static_cast<unsigned char>(input_[pos_])) != 0) {
            ++pos_;
        }
    }

    bool Consume(char expected)
    {
        if (pos_ < input_.size() && input_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    Status ParseValue(JsonValue& out, std::size_t depth)
    {
        if (depth > kMaxJsonNestingDepth) {
            return Error("JSON nesting depth exceeds limit");
        }
        SkipWhitespace();
        if (pos_ >= input_.size()) { return Error("unexpected end of input"); }
        const char ch = input_[pos_];
        if (ch == '{') { return ParseObject(out, depth + 1); }
        if (ch == '[') { return ParseArray(out, depth + 1); }
        if (ch == '"') {
            out = JsonValue{};
            out.type = JsonValue::Type::STRING;
            return ParseString(out.stringValue);
        }
        if (ch == 't' && input_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Type::BOOL;
            out.boolValue = true;
            return Status::OK();
        }
        if (ch == 'f' && input_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out = JsonValue{};
            out.type = JsonValue::Type::BOOL;
            out.boolValue = false;
            return Status::OK();
        }
        if (ch == 'n' && input_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Type::NULL_VALUE;
            return Status::OK();
        }
        if (std::isdigit(static_cast<unsigned char>(ch)) != 0) {
            return ParseUint(out);
        }
        return Error(std::string("unexpected token starting with '") + ch + "'");
    }

    Status ParseString(std::string& out)
    {
        if (!Consume('"')) { return Error("expected '\"'"); }
        out.clear();
        while (pos_ < input_.size()) {
            const char ch = input_[pos_++];
            if (ch == '"') { return Status::OK(); }
            if (static_cast<unsigned char>(ch) < 0x20U) {
                return Error("unescaped control character in string");
            }
            if (ch == '\\') {
                if (pos_ >= input_.size()) { return Error("unterminated escape sequence"); }
                const char esc = input_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: return Error("unsupported escape sequence");
                }
                continue;
            }
            out.push_back(ch);
        }
        return Error("unterminated string literal");
    }

    Status ParseUint(JsonValue& out)
    {
        const std::size_t start = pos_;
        while (pos_ < input_.size() &&
               std::isdigit(static_cast<unsigned char>(input_[pos_])) != 0) {
            ++pos_;
        }
        if (pos_ == start) { return Error("expected unsigned integer"); }
        if (pos_ - start > 1 && input_[start] == '0') {
            return Error("leading zeros are not allowed in JSON numbers");
        }
        if (pos_ < input_.size() &&
            (input_[pos_] == '.' || input_[pos_] == 'e' || input_[pos_] == 'E')) {
            return Error("floating-point values are not supported");
        }
        std::uint64_t parsed = 0;
        const auto* beginPtr = input_.data() + start;
        const auto* endPtr = input_.data() + pos_;
        const auto [rest, err] = std::from_chars(beginPtr, endPtr, parsed);
        if (err != std::errc{} || rest != endPtr) {
            return Error("integer out of range");
        }
        out = JsonValue{};
        out.type = JsonValue::Type::UINT;
        out.uintValue = parsed;
        return Status::OK();
    }

    Status ParseArray(JsonValue& out, std::size_t depth)
    {
        if (!Consume('[')) { return Error("expected '['"); }
        out = JsonValue{};
        out.type = JsonValue::Type::ARRAY;
        SkipWhitespace();
        if (Consume(']')) { return Status::OK(); }
        while (true) {
            JsonValue elem;
            auto status = ParseValue(elem, depth);
            if (!status.ok()) { return status; }
            out.arrayValue.emplace_back(std::move(elem));
            SkipWhitespace();
            if (Consume(']')) { return Status::OK(); }
            if (!Consume(',')) { return Error("expected ',' or ']' in array"); }
        }
    }

    Status ParseObject(JsonValue& out, std::size_t depth)
    {
        if (!Consume('{')) { return Error("expected '{'"); }
        out = JsonValue{};
        out.type = JsonValue::Type::OBJECT;
        SkipWhitespace();
        if (Consume('}')) { return Status::OK(); }
        while (true) {
            SkipWhitespace();
            std::string key;
            auto status = ParseString(key);
            if (!status.ok()) { return status; }
            SkipWhitespace();
            if (!Consume(':')) { return Error("expected ':' after object key"); }
            JsonValue val;
            status = ParseValue(val, depth);
            if (!status.ok()) { return status; }
            if (!out.objectValue.emplace(std::move(key), std::move(val)).second) {
                return Error("duplicate object key");
            }
            SkipWhitespace();
            if (Consume('}')) { return Status::OK(); }
            if (!Consume(',')) { return Error("expected ',' or '}' in object"); }
        }
    }

    std::string_view input_;
    std::size_t pos_{0};
};

}  // namespace

Status ParseJson(std::string_view input, JsonValue& out)
{
    JsonParser parser(input);
    return parser.Parse(out);
}

Status ParseJsonFile(const std::string& filePath, JsonValue& out)
{
    std::ifstream file(filePath);
    if (!file.is_open()) {
        return Status::Error(StatusCode::NOT_FOUND, "failed to open JSON file: " + filePath);
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return ParseJson(buffer.str(), out);
}

Status GetField(const JsonObject& obj, const std::string& key, std::string& out)
{
    const auto it = obj.find(key);
    if (it == obj.end() || it->second.type != JsonValue::Type::STRING ||
        it->second.stringValue.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "field '" + key + "' must be a non-empty string");
    }
    out = it->second.stringValue;
    return Status::OK();
}

Status TryGetField(const JsonObject& obj, const std::string& key, std::string& out)
{
    const auto it = obj.find(key);
    if (it == obj.end()) { return Status::OK(); }
    if (it->second.type != JsonValue::Type::STRING) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "field '" + key + "' must be a string");
    }
    out = it->second.stringValue;
    return Status::OK();
}

Status TryGetField(const JsonObject& obj, const std::string& key, bool& out)
{
    const auto it = obj.find(key);
    if (it == obj.end()) { return Status::OK(); }
    if (it->second.type != JsonValue::Type::BOOL) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "field '" + key + "' must be a boolean");
    }
    out = it->second.boolValue;
    return Status::OK();
}

Status TryGetField(const JsonObject& obj, const std::string& key, std::uint32_t& out)
{
    const auto it = obj.find(key);
    if (it == obj.end()) { return Status::OK(); }
    if (it->second.type != JsonValue::Type::UINT ||
        it->second.uintValue > std::numeric_limits<std::uint32_t>::max()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "field '" + key + "' must be a uint32");
    }
    out = static_cast<std::uint32_t>(it->second.uintValue);
    return Status::OK();
}

Status TryGetField(const JsonObject& obj, const std::string& key, std::uint64_t& out)
{
    const auto it = obj.find(key);
    if (it == obj.end()) { return Status::OK(); }
    if (it->second.type != JsonValue::Type::UINT) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "field '" + key + "' must be a uint64");
    }
    out = it->second.uintValue;
    return Status::OK();
}

Status TryGetField(const JsonObject& obj, const std::string& key,
                   std::vector<std::uint32_t>& out)
{
    const auto it = obj.find(key);
    if (it == obj.end()) { return Status::OK(); }
    if (it->second.type != JsonValue::Type::ARRAY) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "field '" + key + "' must be a uint32 array");
    }
    out.clear();
    out.reserve(it->second.arrayValue.size());
    for (const auto& elem : it->second.arrayValue) {
        if (elem.type != JsonValue::Type::UINT ||
            elem.uintValue > std::numeric_limits<std::uint32_t>::max()) {
            return Status::Error(StatusCode::INVALID_ARGUMENT,
                                 "array '" + key + "' contains non-uint32 element");
        }
        out.push_back(static_cast<std::uint32_t>(elem.uintValue));
    }
    return Status::OK();
}

}  // namespace kv
