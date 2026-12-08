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

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace UC {

/**
 * @brief Content-addressed identifier of a KV cache block, carried as a 16-byte hash.
 */
struct BlockId {
    std::array<std::byte, 16> bytes{};
    bool operator==(const BlockId& other) const noexcept { return Equal(other.bytes.data()); }
    bool operator==(const uint8_t (&raw)[16]) const noexcept
    {
        return Equal(reinterpret_cast<const std::byte*>(raw));
    }
    bool operator!=(const BlockId& other) const noexcept { return !(*this == other); }
    bool operator!=(const uint8_t (&raw)[16]) const noexcept { return !(*this == raw); }
    std::string ToString() const
    {
        static constexpr char kHexDigits[] = "0123456789abcdef";
        std::string encoded;
        encoded.reserve(bytes.size() * 2);
        for (const std::byte byte : bytes) {
            const auto value = static_cast<std::uint8_t>(byte);
            encoded.push_back(kHexDigits[value >> 4]);
            encoded.push_back(kHexDigits[value & 0x0f]);
        }
        return encoded;
    }

private:
    /** Compares the ID against 16 raw bytes without data-dependent branches. */
    bool Equal(const std::byte* raw) const noexcept
    {
        uint64_t x0, x1, y0, y1;
        __builtin_memcpy(&x0, bytes.data(), 8);
        __builtin_memcpy(&x1, bytes.data() + 8, 8);
        __builtin_memcpy(&y0, raw, 8);
        __builtin_memcpy(&y1, raw + 8, 8);
        return ((x0 ^ y0) | (x1 ^ y1)) == 0;
    }
};

/**
 * @brief Resolved content of a KV cache block, ready for transfer.
 */
struct BlockPayload {
    /** Resolved xPU byte pointers of the block. */
    std::vector<void*> pointers;
    /** Byte length of each pointer. */
    std::vector<std::size_t> sizes;
    /** Offset of each pointer within the object, one-to-one with pointers/sizes. */
    std::vector<std::size_t> offsets;
};

}  // namespace UC
namespace std {

/** @brief Enables BlockId as a key in std::unordered_map / std::unordered_set. */
template <>
struct hash<UC::BlockId> {
    std::size_t operator()(const UC::BlockId& blockId) const noexcept
    {
        constexpr uint64_t kHashMult1 = 0xa0761d6478bd642full;
        constexpr uint64_t kHashMult2 = 0xe7037ed1a0b428dbull;
        uint64_t lo, hi;
        __builtin_memcpy(&lo, blockId.bytes.data(), 8);
        __builtin_memcpy(&hi, blockId.bytes.data() + 8, 8);
        const __uint128_t product = static_cast<__uint128_t>(lo ^ kHashMult1) * (hi ^ kHashMult2);
        return static_cast<uint64_t>(product >> 64) ^ static_cast<uint64_t>(product) ^
               0x9e3779b97f4a7c15ull;
    }
};

}  // namespace std
