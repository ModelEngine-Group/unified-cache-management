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
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>
#include "key_resolver.h"
#include "model_layout.h"
#include "model_spec.h"
#include "parser_common.h"

namespace {

kv::Status LoadToolConfig(const std::string& path, kv::KvClientConfig& config)
{
    std::ifstream file(path);
    if (!file.is_open()) {
        return kv::Status::Error(kv::StatusCode::NOT_FOUND, "failed to open config file: " + path);
    }
    std::string line;
    while (std::getline(file, line)) {
        line = kv::TrimConfigValue(line);
        if (line.empty() || line[0] == '#') { continue; }
        const auto pos = line.find('=');
        if (pos == std::string::npos) { continue; }
        const auto key = kv::TrimConfigValue(line.substr(0, pos));
        const auto value = kv::TrimConfigValue(line.substr(pos + 1));
        if (key == "inference.engine") {
            auto status = kv::ParseInferenceEngine(value, config.keyResolution.engine);
            if (!status.ok()) { config.keyResolution.engine = kv::InferenceEngine::GENERIC; }
        } else if (key.rfind("model.", 0) == 0) {
            config.attrs[key] = value;
        }
    }
    return kv::Status::OK();
}

kv::Status CollectNamespaceSizes(const kv::KvClientConfig& config,
                                 std::vector<std::pair<std::string, std::size_t>>& ordered)
{
    const auto engine = config.keyResolution.engine;
    kv::KvModelConfig model;
    auto status = kv::BuildModelConfigFromAttrs(config.attrs, engine, model);
    if (!status.ok()) { return status; }
    const kv::ModelGeometrySpec* spec = nullptr;
    status = kv::ResolveModelSpec(engine, model, spec);
    if (!status.ok()) { return status; }
    std::vector<kv::NamespaceSlicePlan> plans;
    status = kv::ComputeModelLayout(engine, model, *spec, plans);
    if (!status.ok()) { return status; }
    std::unordered_set<std::uint32_t> emitted;
    for (const auto& plan : plans) {
        const auto id = kv::HashNamespace(plan.namespaceName);
        if (!emitted.insert(id).second) {
            return kv::Status::Error(
                kv::StatusCode::INVALID_ARGUMENT,
                "duplicate namespace or hash collision: " + plan.namespaceName);
        }
        std::size_t bytes = 0;
        status = kv::ComputeNamespaceSize(plan, bytes);
        if (!status.ok()) { return status; }
        ordered.emplace_back(plan.namespaceName, bytes);
    }
    return kv::Status::OK();
}

void PrintUsage(const char* prog)
{
    std::cerr << "Calculate namespace value sizes for ASU DM configuration.\n\n"
              << "Usage:\n"
              << "  " << prog << " --config <path>\n\n"
              << "Options:\n"
              << "  --config <path>  Path to the KVClient configuration file.\n"
              << "  -h, --help       Show this help message and exit.\n\n"
              << "Example:\n"
              << "  " << prog << " --config kv_test_aicpu.conf\n\n"
              << "Output:\n"
              << "  <namespace>:<value_size_in_bytes>\n";
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && (std::string_view(argv[1]) == "-h" || std::string_view(argv[1]) == "--help")) {
        PrintUsage(argv[0]);
        return 0;
    }
    if (argc != 3 || std::string_view(argv[1]) != "--config" || argv[2][0] == '\0') {
        PrintUsage(argv[0]);
        return 2;
    }

    kv::KvClientConfig clientConfig;
    auto status = LoadToolConfig(argv[2], clientConfig);
    if (!status.ok()) {
        std::cerr << "Error: " << status.message << "\n";
        return 1;
    }

    std::vector<std::pair<std::string, std::size_t>> ordered;
    status = CollectNamespaceSizes(clientConfig, ordered);
    if (!status.ok()) {
        std::cerr << "Error: " << status.message << "\n";
        return 1;
    }
    for (const auto& [name, bytes] : ordered) { std::cout << name << ":" << bytes << "\n"; }
    return 0;
}
