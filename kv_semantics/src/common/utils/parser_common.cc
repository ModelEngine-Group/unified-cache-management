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
#include "parser_common.h"
#include <algorithm>
#include <cctype>
#include <charconv>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include "key_resolver.h"
#define XXH_INLINE_ALL
#include "../third_party/xxhash/xxhash.h"

namespace kv {
namespace {

std::uint64_t ParseUnsignedConfigValue(const std::string& value, std::size_t* consumed)
{
    return std::stoull(value, consumed, 0);
}

template <typename Integer>
bool TryParseDecimalInteger(const std::string& text, Integer& value)
{
    if (text.empty()) { return false; }
    Integer parsed{};
    const auto* end = text.data() + text.size();
    const auto [rest, error] = std::from_chars(text.data(), end, parsed);
    if (error != std::errc{} || rest != end) { return false; }
    value = parsed;
    return true;
}

void ApplyTransportEndpointField(NodeEndpoint& endpoint, const std::string& key,
                                 const std::string& value)
{
    if (key == "ip" || key == "local.comm_id" || key == "localCommId") {
        endpoint.ip = value;
    } else if (key == "port") {
        endpoint.port = static_cast<std::uint16_t>(ParseConfigUint64(value));
    } else if (key == "protocol") {
        endpoint.protocol = ParseConfigProtocol(value);
    } else if (key == "numa_node" || key == "numaNode") {
        endpoint.numaNode = static_cast<std::int32_t>(ParseConfigUint64(value));
    } else if (key == "hca_name" || key == "hcaName") {
        endpoint.hcaName = value;
    } else if (key == "hca_port" || key == "hcaPort") {
        endpoint.hcaPort = static_cast<std::uint8_t>(ParseConfigUint64(value));
    } else {
        endpoint.attrs[key] = value;
    }
}

}  // namespace

std::string TrimConfigValue(const std::string& value)
{
    const auto begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) { return ""; }
    const auto end = value.find_last_not_of(" \t\r\n");
    return value.substr(begin, end - begin + 1);
}

std::vector<std::string> SplitConfigValue(const std::string& value, char delimiter)
{
    std::vector<std::string> parts;
    std::stringstream stream{value};
    std::string part;
    while (std::getline(stream, part, delimiter)) {
        part = TrimConfigValue(part);
        if (!part.empty()) { parts.emplace_back(std::move(part)); }
    }
    return parts;
}

std::uint32_t HashNamespace(std::string_view kvns) { return XXH32(kvns.data(), kvns.size(), 5381); }

Status ParseNamespaceValueSizes(const std::string& value,
                                std::unordered_map<std::string, std::size_t>& sizes)
{
    for (const auto& entry : SplitConfigValue(value, ',')) {
        const auto pos = entry.rfind(':');
        const auto name = TrimConfigValue(entry.substr(0, pos));
        std::size_t bytes;
        if (pos == std::string::npos || name.empty() ||
            !TryParseDecimalInteger(TrimConfigValue(entry.substr(pos + 1)), bytes) || bytes == 0) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid namespace size: " + entry);
        }
        if (!sizes.emplace(name, bytes).second) {
            return Status::Error(StatusCode::INVALID_ARGUMENT, "duplicate namespace: " + name);
        }
    }
    return Status::OK();
}

std::uint64_t ParseConfigUint64(const std::string& value)
{
    return ParseUnsignedConfigValue(value, nullptr);
}

std::uint64_t ParseConfigUint64(const std::string& value, std::uint64_t fallback)
{
    try {
        std::size_t consumed = 0;
        const auto parsed = ParseUnsignedConfigValue(value, &consumed);
        // Match the previous strtoull end-pointer check, including embedded NULs.
        return value.c_str()[consumed] == '\0' ? parsed : fallback;
    } catch (const std::invalid_argument&) {
        return fallback;
    } catch (const std::out_of_range&) {
        return fallback;
    }
}

std::uint32_t ParseConfigUint32(const std::string& value, std::uint32_t fallback)
{
    const auto parsed = ParseConfigUint64(value, fallback);
    return parsed > std::numeric_limits<std::uint32_t>::max() ? fallback
                                                              : static_cast<std::uint32_t>(parsed);
}

std::uint16_t ParseConfigUint16(const std::string& value, std::uint16_t fallback)
{
    const auto parsed = ParseConfigUint32(value, fallback);
    return parsed > std::numeric_limits<std::uint16_t>::max() ? fallback
                                                              : static_cast<std::uint16_t>(parsed);
}

bool GetAttr(const std::unordered_map<std::string, std::string>& attrs, const std::string& key,
             std::string& value)
{
    const auto it = attrs.find(key);
    if (it == attrs.end()) { return false; }
    value = it->second;
    return true;
}

std::string GetAttr(const std::unordered_map<std::string, std::string>& attrs,
                    std::initializer_list<const char*> names)
{
    std::string value;
    for (const auto* name : names) {
        if (GetAttr(attrs, name, value)) { return value; }
    }
    return {};
}

std::string GetConfigAttr(const TransportConfig& config, std::initializer_list<const char*> names)
{
    return GetAttr(config.attrs, names);
}

std::string GetEndpointAttr(const NodeEndpoint* endpoint, std::initializer_list<const char*> names)
{
    return endpoint == nullptr ? std::string{} : GetAttr(endpoint->attrs, names);
}

bool TryParseConfigInteger(const std::string& text, std::uint64_t& value)
{
    return TryParseDecimalInteger(text, value);
}

bool TryParseConfigInteger(const std::string& text, std::uint32_t& value)
{
    return TryParseDecimalInteger(text, value);
}

bool TryParseConfigBool(const std::string& text, bool& value)
{
    const auto lower = ToLower(text);
    if (lower == "1" || lower == "true") {
        value = true;
        return true;
    }
    if (lower == "0" || lower == "false") {
        value = false;
        return true;
    }
    return false;
}

Status ParseInferenceEngine(const std::string& value, InferenceEngine& engine)
{
    if (value == "vllm_ascend") {
        engine = InferenceEngine::VLLM_ASCEND;
    } else if (value == "sglang") {
        engine = InferenceEngine::SGLANG;
    } else if (value == "generic") {
        engine = InferenceEngine::GENERIC;
    } else {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "Unrecognized inference.engine='" + value + "'");
    }
    return Status::OK();
}

Protocol ParseConfigProtocol(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    if (value == "UB" || value == "UBOE" || value == "UBG") { return Protocol::UB; }
    if (value == "ROCE") { return Protocol::ROCE; }
    if (value == "TCP") { return Protocol::TCP; }
    return Protocol::TCP;
}

std::string ToLower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

TransProviderType ParseConfigTransProviderType(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    if (value == "FAKE") { return TransProviderType::FAKE; }
    if (value == "AIV") { return TransProviderType::AIV; }
    if (value == "AICPU") { return TransProviderType::AICPU; }
    return TransProviderType::UNSUPPORTED;
}

bool ApplyTransportBufferConfigField(TransportConfig& config, const std::string& key,
                                     const std::string& value)
{
    if (key == "sendBufferSlotSize" || key == "send_buffer_slot_size" ||
        key == "ioBuffer.sendBufferSlotSize" || key == "io_buffer.send_buffer_slot_size") {
        config.sendBufferSlotSize = static_cast<std::size_t>(ParseConfigUint64(value));
    } else if (key == "sendBufferSlotNum" || key == "send_buffer_slot_num" ||
               key == "ioBuffer.sendBufferSlotNum" || key == "io_buffer.send_buffer_slot_num") {
        config.sendBufferSlotNum = static_cast<std::size_t>(ParseConfigUint64(value));
    } else if (key == "flagBufferSlotSize" || key == "flag_buffer_slot_size" ||
               key == "ioBuffer.flagBufferSlotSize" || key == "io_buffer.flag_buffer_slot_size") {
        config.flagBufferSlotSize = static_cast<std::size_t>(ParseConfigUint64(value));
    } else if (key == "flagBufferSlotNum" || key == "flag_buffer_slot_num" ||
               key == "ioBuffer.flagBufferSlotNum" || key == "io_buffer.flag_buffer_slot_num") {
        config.flagBufferSlotNum = static_cast<std::size_t>(ParseConfigUint64(value));
    } else {
        return false;
    }
    return true;
}

bool ApplyTransportIoNumConfigField(TransportConfig& config, const std::string& key,
                                    const std::string& value)
{
    if (key == "batchLoadIoNum" || key == "batch_load_io_num") {
        config.batchLoadIoNum = static_cast<std::size_t>(ParseConfigUint64(value));
    } else if (key == "batchStoreIoNum" || key == "batch_store_io_num") {
        config.batchStoreIoNum = static_cast<std::size_t>(ParseConfigUint64(value));
    } else if (key == "deleteIoNum" || key == "delete_io_num") {
        config.deleteIoNum = static_cast<std::size_t>(ParseConfigUint64(value));
    } else if (key == "queryIoNum" || key == "query_io_num") {
        config.queryIoNum = static_cast<std::size_t>(ParseConfigUint64(value));
    } else {
        return false;
    }
    return true;
}

bool ApplyTransportCompletionConfigField(TransportConfig& config, const std::string& key,
                                         const std::string& value)
{
    if (key != "completionPollSpinLimit" && key != "completion_poll_spin_limit") { return false; }
    config.completionPollSpinLimit = static_cast<std::size_t>(ParseConfigUint64(value));
    return true;
}

bool ApplyTransportProviderConfigField(TransportConfig& config, const std::string& key,
                                       const std::string& value)
{
    if (key == "providerBackend" || key == "provider_backend" || key == "transProviderBackend" ||
        key == "trans_provider_backend" || key == "providerType" || key == "provider_type" ||
        key == "transProviderType" || key == "trans_provider_type") {
        config.providerType = ParseConfigTransProviderType(value);
    } else {
        return false;
    }
    return true;
}

bool ApplyTransportDeviceConfigField(TransportConfig& config, const std::string& key,
                                     const std::string& value)
{
    if (key == "deviceId" || key == "device_id") {
        config.deviceId = static_cast<std::int32_t>(ParseConfigUint64(value));
        return true;
    }
    return false;
}

NodeEndpoint ParseTransportEndpoint(const std::string& value)
{
    NodeEndpoint endpoint;
    if (value.find('=') == std::string::npos) {
        auto parts = SplitConfigValue(value, ':');
        if (!parts.empty()) { endpoint.ip = parts[0]; }
        if (parts.size() > 1) {
            endpoint.port = static_cast<std::uint16_t>(ParseConfigUint64(parts[1]));
        }
        if (parts.size() > 2) { endpoint.protocol = ParseConfigProtocol(parts[2]); }
        return endpoint;
    }

    for (const auto& item : SplitConfigValue(value, ',')) {
        const auto pos = item.find('=');
        if (pos == std::string::npos) { continue; }
        ApplyTransportEndpointField(endpoint, TrimConfigValue(item.substr(0, pos)),
                                    TrimConfigValue(item.substr(pos + 1)));
    }
    return endpoint;
}

}  // namespace kv
