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

#include <any>
#include <cstdint>
#include <cstdlib>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <initializer_list>
#include <optional>
#include <string>
#include <type_traits>
#include <typeindex>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__GNUG__)
#include <cxxabi.h>
#endif

#include "status/status.h"

// static_assert requires a string literal, so the messages are short-lived macros,
// undefined at the end of this file.
#define UC_DICT_SUPPORTED_SET_TYPES                                                           \
    "UC::Dict supports: bool, int64_t, double, std::string, std::vector<int64_t>, "           \
    "std::vector<bool>, std::vector<double>, std::vector<std::string>, UC::Dict, or pointer " \
    "T* (use std::string for char* and string literals)"
#define UC_DICT_SUPPORTED_GET_TYPES                                                             \
    "UC::Dict supports: bool, int64_t, uint64_t (signed-to-unsigned read of int64_t), double, " \
    "std::string, std::vector<int64_t>, std::vector<bool>, std::vector<double>, "               \
    "std::vector<std::string>, UC::Dict, or pointer T*"
#define UC_DICT_NUMERIC_ONLY "check tag applies to numeric types only (int64_t/uint64_t/double)"
#define UC_DICT_NON_EMPTY_ONLY "check tag applies to std::string and array types only"
#define UC_DICT_STRING_ARRAY_ONLY "check tag applies to std::vector<std::string> only"
#define UC_DICT_NO_CHAR_POINTER "char*/const char* are not supported as pointers; use std::string"
#define UC_DICT_POINTER_CHECKS "pointer Get supports the UC::Dict::Optional check tag only"
#define UC_DICT_STRING_ONLY "check tag applies to std::string only"

namespace UC {

/**
 * @brief A strictly typed key-value dictionary with fail-fast batch reads.
 *
 * A Dict holds a closed set of value types (bool, int64_t, double, std::string,
 * the four array types, and a nested Dict); values are strictly type-matched and
 * unsupported types are rejected at compile time. Pointers of any type can be
 * stored and are type-checked on read.
 *
 * Write: Set() overwrites any previous entry under the same key.
 *
 * Read (fail-fast):
 *  - Get()s run in call order. The first failure (key missing / type mismatch /
 *    value check rejected) records the first error and clears the out parameter;
 *    all subsequent Get()s are skipped and leave their out parameters untouched.
 *  - Result() concludes one round: Status::Ok() or the first recorded error; the
 *    error is taken and cleared, so a new round may start.
 *  - Check tags (Dict::Optional / Positive / NonNegative / NonEmpty / NonAnyEmpty / Range / In)
 *    are appended to Get() and combine freely; inapplicable combinations are
 *    rejected by static_assert at compile time.
 *  - Dict::Optional exempts absence only: a missing key keeps the caller's
 *    initial out value; a present-but-wrong-typed or rejected value still fails.
 *  - Reading a nested Dict copies it out; errors of the nested level are
 *    concluded by Result() on that copy.
 *
 * Thread-safety: Set/Get/Result on the same instance are not synchronized;
 * concurrent access requires external locking.
 *
 * Example:
 * @code
 *  UC::Dict dict;
 *  dict.Set("port", int64_t{8080});
 *  uint64_t port = 0;
 *  dict.Get("port", port, UC::Dict::Range(1ULL, 65535ULL));
 *  int64_t timeoutMs = 3000;  // optional, caller default
 *  dict.Get("timeout_ms", timeoutMs, UC::Dict::Optional, UC::Dict::Range(0, 60000));
 *  if (auto st = dict.Result(); st.Failure()) {
 *      return st;  // e.g. "key 'port' out of range: 70000 not in [1, 65535]"
 *  }
 * @endcode
 */
class Dict {
public:
    // ── Check tags ───────────────────────────────────────────────────────────────
    struct Optional_t {};
    struct Positive_t {};
    struct NonNegative_t {};
    struct NonEmpty_t {};
    struct NonAnyEmpty_t {};

    static constexpr Optional_t Optional{};
    static constexpr Positive_t Positive{};
    static constexpr NonNegative_t NonNegative{};
    static constexpr NonEmpty_t NonEmpty{};
    static constexpr NonAnyEmpty_t NonAnyEmpty{};

    /// Inclusive range [lo, hi] for numeric values.
    template <typename T>
    struct Range_t {
        T lo;
        T hi;
    };
    template <typename T>
    static constexpr Range_t<T> Range(T lo, T hi)
    {
        return {lo, hi};
    }

    /// Restricts a std::string value to the given candidate set.
    struct In_t {
        std::vector<std::string> values;
    };
    static In_t In(std::initializer_list<std::string> values)
    {
        return In_t{std::vector<std::string>(values)};
    }

    // ── Write side ─────────────────────────────────────────────────────────────
    template <typename T>
    void Set(const std::string& key, T value)
    {
        static_assert(IsValue<T>, UC_DICT_SUPPORTED_SET_TYPES);
        data_[key] = std::move(value);
    }

    /// String literal convenience: stores std::string (never a pointer).
    void Set(const std::string& key, const char* value)
    {
        data_[key] = std::string(value == nullptr ? "" : value);
    }

    /// Arbitrary typed pointer; retrieved type-safely by Get(key, T*& out).
    template <typename T,
              std::enable_if_t<!std::is_same_v<T, char> && !std::is_same_v<T, const char>, int> = 0>
    void Set(const std::string& key, T* pointer)
    {
        data_[key] = PointerEntry{pointer, typeid(T)};
    }

    /// Shallow merge: copies every entry of `overlay` into this dict,
    /// overwriting this dict's value on a key collision; keys absent from
    /// the overlay are kept as they are. A nested Dict value is replaced
    /// wholesale, never merged recursively. Pointer entries are copied as
    /// they are.
    void Merge(const Dict& overlay)
    {
        for (const auto& entry : overlay.data_) { data_[entry.first] = entry.second; }
    }

    // ── Read side (fail-fast, see class comment) ─────────────────────────────────
    template <typename T, std::enable_if_t<!std::is_pointer_v<T>, int> = 0, typename... Checks>
    void Get(const std::string& key, T& out, Checks... checks) const
    {
        static_assert(IsValue<T> || std::is_same_v<T, uint64_t>, UC_DICT_SUPPORTED_GET_TYPES);
        if (err_) { return; }
        constexpr bool optional = (std::is_same_v<Checks, Optional_t> || ...);
        auto it = data_.find(key);
        if (it == data_.end()) {
            if constexpr (!optional) {
                Fail(Status::NotFound("key '{}' not found", key));
                out = T{};
            }
            return;  // optional missing key: keep the caller's initial out value
        }
        T value{};
        if (!Load(key, it->second, value)) {
            out = T{};
            return;
        }
        (ApplyCheck(key, value, checks), ...);
        if (err_) {
            out = T{};
            return;
        }
        out = std::move(value);
    }

    /// Typed pointer read; only the Dict::Optional check tag applies here.
    template <typename T, typename... Checks>
    void Get(const std::string& key, T*& out, Checks...) const
    {
        static_assert(!std::is_same_v<T, char> && !std::is_same_v<T, const char>,
                      UC_DICT_NO_CHAR_POINTER);
        static_assert((std::is_same_v<Checks, Optional_t> && ...), UC_DICT_POINTER_CHECKS);
        if (err_) { return; }
        constexpr bool optional = (std::is_same_v<Checks, Optional_t> || ...);
        auto it = data_.find(key);
        if (it == data_.end()) {
            if constexpr (!optional) {
                Fail(Status::NotFound("key '{}' not found", key));
                out = nullptr;
            }
            return;
        }
        const auto* entry = std::any_cast<PointerEntry>(&it->second);
        if (entry == nullptr) {
            Fail(Status::InvalidParam("key '{}' type mismatch: expected pointer, actual {}", key,
                                      StoredTypeName(it->second.type())));
            out = nullptr;
            return;
        }
        if (entry->type != typeid(T)) {
            Fail(Status::InvalidParam("key '{}' pointer type mismatch: expected {}, actual {}", key,
                                      Demangle(typeid(T).name()), Demangle(entry->type.name())));
            out = nullptr;
            return;
        }
        out = static_cast<T*>(entry->raw);
    }

    /// Concludes one read round: Status::Ok() or the first recorded error; clears it.
    Status Result() const
    {
        if (!err_) { return Status::Ok(); }
        Status st = std::move(*err_);
        err_.reset();
        return st;
    }

    bool Contains(const std::string& key) const noexcept { return data_.find(key) != data_.end(); }

private:
    template <typename T>
    static constexpr bool IsValue =
        std::is_same_v<T, bool> || std::is_same_v<T, int64_t> || std::is_same_v<T, double> ||
        std::is_same_v<T, std::string> || std::is_same_v<T, std::vector<int64_t>> ||
        std::is_same_v<T, std::vector<bool>> || std::is_same_v<T, std::vector<double>> ||
        std::is_same_v<T, std::vector<std::string>> || std::is_same_v<T, Dict>;

    template <typename T>
    static constexpr bool IsArray =
        std::is_same_v<T, std::vector<int64_t>> || std::is_same_v<T, std::vector<bool>> ||
        std::is_same_v<T, std::vector<double>> || std::is_same_v<T, std::vector<std::string>>;

    template <typename T>
    static constexpr bool IsNumber = std::is_arithmetic_v<T> && !std::is_same_v<T, bool>;

    struct PointerEntry {
        void* raw;
        std::type_index type;
    };

    std::unordered_map<std::string, std::any> data_;
    mutable std::optional<Status> err_;  // first error of the current read round

    void Fail(Status st) const
    {
        if (!err_) { err_ = std::move(st); }
    }

    /// Fetches the stored value into `value`; records type/conversion errors on failure.
    template <typename T>
    bool Load(const std::string& key, const std::any& slot, T& value) const
    {
        if constexpr (std::is_same_v<T, uint64_t>) {  // int64_t → uint64_t with negative check
            const auto* v = std::any_cast<int64_t>(&slot);
            if (v == nullptr) {
                Fail(Status::InvalidParam("key '{}' type mismatch: expected int, actual {}", key,
                                          StoredTypeName(slot.type())));
                return false;
            }
            if (*v < 0) {
                Fail(Status::InvalidParam("key '{}' negative value {} cannot convert to unsigned",
                                          key, *v));
                return false;
            }
            value = static_cast<uint64_t>(*v);
            return true;
        } else {
            const auto* v = std::any_cast<T>(&slot);
            if (v == nullptr) {
                Fail(Status::InvalidParam("key '{}' type mismatch: expected {}, actual {}", key,
                                          ExpectedTypeName<T>(), StoredTypeName(slot.type())));
                return false;
            }
            value = *v;
            return true;
        }
    }

    // ── Value checks: record the first failure; skipped once err_ is set ─────────
    template <typename T>
    void ApplyCheck(const std::string&, const T&, Optional_t) const
    {
    }

    template <typename T>
    void ApplyCheck(const std::string& key, T value, Positive_t) const
    {
        static_assert(IsNumber<T>, UC_DICT_NUMERIC_ONLY);
        if (value <= T{}) {
            Fail(Status::InvalidParam("key '{}' must be positive, got {}", key, value));
        }
    }

    template <typename T>
    void ApplyCheck(const std::string& key, T value, NonNegative_t) const
    {
        static_assert(IsNumber<T>, UC_DICT_NUMERIC_ONLY);
        if constexpr (!std::is_same_v<T, uint64_t>) {
            if (value < T{}) {
                Fail(Status::InvalidParam("key '{}' must be non-negative, got {}", key, value));
            }
        }
    }

    template <typename T, typename U>
    void ApplyCheck(const std::string& key, T value, Range_t<U> r) const
    {
        static_assert(IsNumber<T> && IsNumber<U>, UC_DICT_NUMERIC_ONLY);
        if constexpr (std::is_unsigned_v<T>) {
            if (r.lo < U{} || r.hi < U{}) {
                Fail(Status::InvalidParam(
                    "key '{}' range bounds must be non-negative for unsigned value, got "
                    "[{}, {}]",
                    key, r.lo, r.hi));
                return;
            }
        }
        if (value < static_cast<T>(r.lo) || value > static_cast<T>(r.hi)) {
            Fail(Status::InvalidParam("key '{}' out of range: {} not in [{}, {}]", key, value, r.lo,
                                      r.hi));
        }
    }

    template <typename T>
    void ApplyCheck(const std::string& key, const T& value, NonEmpty_t) const
    {
        static_assert(std::is_same_v<T, std::string> || IsArray<T>, UC_DICT_NON_EMPTY_ONLY);
        if (value.empty()) { Fail(Status::InvalidParam("key '{}' must be non-empty", key)); }
    }

    template <typename T>
    void ApplyCheck(const std::string& key, const T& value, NonAnyEmpty_t) const
    {
        static_assert(std::is_same_v<T, std::vector<std::string>>, UC_DICT_STRING_ARRAY_ONLY);
        for (std::size_t i = 0; i < value.size(); ++i) {
            if (value[i].empty()) {
                Fail(Status::InvalidParam("key '{}' element [{}] must be non-empty", key, i));
                return;
            }
        }
    }

    template <typename T>
    void ApplyCheck(const std::string& key, const T& value, const In_t& allowed) const
    {
        static_assert(std::is_same_v<T, std::string>, UC_DICT_STRING_ONLY);
        for (const auto& v : allowed.values) {
            if (value == v) { return; }
        }
        Fail(Status::InvalidParam("key '{}' value '{}' not allowed, must be one of [{}]", key,
                                  value, fmt::join(allowed.values, ", ")));
    }

    // ── Type names for error messages ────────────────────────────────────────────
    static std::string Demangle(const char* name)
    {
#if defined(__GNUG__)
        int status = 0;
        char* demangled = abi::__cxa_demangle(name, nullptr, nullptr, &status);
        if (status == 0 && demangled != nullptr) {
            std::string result(demangled);
            std::free(demangled);
            return result;
        }
#endif
        return name;
    }

    static std::string StoredTypeName(const std::type_info& type)
    {
        if (type == typeid(bool)) { return "bool"; }
        if (type == typeid(int64_t)) { return "int"; }
        if (type == typeid(double)) { return "float"; }
        if (type == typeid(std::string)) { return "string"; }
        if (type == typeid(std::vector<int64_t>)) { return "int array"; }
        if (type == typeid(std::vector<bool>)) { return "bool array"; }
        if (type == typeid(std::vector<double>)) { return "float array"; }
        if (type == typeid(std::vector<std::string>)) { return "string array"; }
        if (type == typeid(Dict)) { return "dictionary"; }
        if (type == typeid(PointerEntry)) { return "pointer"; }
        return Demangle(type.name());
    }

    template <typename T>
    static std::string ExpectedTypeName()
    {
        if constexpr (std::is_same_v<T, bool>) {
            return "bool";
        } else if constexpr (std::is_same_v<T, int64_t>) {
            return "int";
        } else if constexpr (std::is_same_v<T, uint64_t>) {
            return "unsigned int";
        } else if constexpr (std::is_same_v<T, double>) {
            return "float";
        } else if constexpr (std::is_same_v<T, std::string>) {
            return "string";
        } else if constexpr (std::is_same_v<T, std::vector<int64_t>>) {
            return "int array";
        } else if constexpr (std::is_same_v<T, std::vector<bool>>) {
            return "bool array";
        } else if constexpr (std::is_same_v<T, std::vector<double>>) {
            return "float array";
        } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
            return "string array";
        } else if constexpr (std::is_same_v<T, Dict>) {
            return "dictionary";
        } else {
            return Demangle(typeid(T).name());
        }
    }
};

}  // namespace UC

#undef UC_DICT_SUPPORTED_SET_TYPES
#undef UC_DICT_SUPPORTED_GET_TYPES
#undef UC_DICT_NUMERIC_ONLY
#undef UC_DICT_NON_EMPTY_ONLY
#undef UC_DICT_STRING_ARRAY_ONLY
#undef UC_DICT_NO_CHAR_POINTER
#undef UC_DICT_POINTER_CHECKS
#undef UC_DICT_STRING_ONLY
