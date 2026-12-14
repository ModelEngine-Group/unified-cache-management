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
#include "posix_layout.h"
#include <fmt/format.h>

namespace UC::Store {

namespace {

constexpr const char* kShardOfActivatedBlock = ".active";
constexpr const char* kExtensionOfActivatedBlock = ".tmp";

std::vector<std::string> NormalizeRoots(std::vector<std::string> roots)
{
    for (auto& root : roots) {
        if (!root.empty() && root.back() != '/') { root.push_back('/'); }
    }
    return roots;
}

std::vector<std::string> GenerateShards(std::size_t shardBytes)
{
    const std::size_t nCombinations = 1ULL << (shardBytes * 4);  // Each hex digit represents 4 bits
    std::vector<std::string> shards;
    shards.reserve(nCombinations);
    constexpr char hexDigits[] = "0123456789abcdef";
    for (std::size_t i = 0; i < nCombinations; ++i) {
        std::string shard;
        shard.reserve(shardBytes);
        for (std::size_t j = 0; j < shardBytes; ++j) {
            shard.push_back(hexDigits[(i >> ((shardBytes - j - 1) * 4)) & 0xF]);
        }
        shards.push_back(shard);
    }
    return shards;
}

}  // namespace

PosixLayout::PosixLayout(std::string uniqueId, std::vector<std::string> roots,
                         std::size_t shardBytes, bool suffixMode)
    : uniqueId_(std::move(uniqueId)),
      roots_(NormalizeRoots(std::move(roots))),
      shardBytes_(shardBytes),
      suffixMode_(suffixMode)
{
    shards_ = GenerateShards(shardBytes_);
}

std::string PosixLayout::GetBlockPath(const BlockId& blockId, bool active) const
{
    auto root = roots_[static_cast<std::size_t>(blockId.bytes.front()) % roots_.size()];
    auto file = blockId.ToString();
    auto shard = (!suffixMode_ && active) ? kShardOfActivatedBlock : file.substr(0, shardBytes_);
    auto extension = (suffixMode_ && active) ? kExtensionOfActivatedBlock : "";
    return fmt::format("{}{}/{}{}", root, shard, file, extension);
}

std::vector<std::string> PosixLayout::GetAllShardPaths() const
{
    std::vector<std::string> paths;
    paths.reserve(shards_.size() + 1);  // +1 for the activated block shard
    const auto& root = roots_.front();
    for (const auto& shard : shards_) { paths.push_back(fmt::format("{}{}", root, shard)); }
    if (!suffixMode_) { paths.push_back(fmt::format("{}{}", root, kShardOfActivatedBlock)); }
    return paths;
}

std::vector<std::string> PosixLayout::GetProbeFilePaths() const
{
    std::vector<std::string> paths;
    paths.reserve(roots_.size());
    for (const auto& root : roots_) {
        paths.push_back(fmt::format("{}.probe_{}", root, uniqueId_));
    }
    return paths;
}

}  // namespace UC::Store
