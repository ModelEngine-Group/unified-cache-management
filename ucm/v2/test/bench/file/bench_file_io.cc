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

/**
 * File read/write bandwidth benchmark on top of the IoEngine
 * abstraction.
 *
 * A round submits --jobs batch jobs at once -- each carrying
 * --count-per-file segments in every one of --files files, every segment
 * --io-size bytes -- then drains them with Wait or GetFinished and
 * reports the wall time of the whole round as a GB/s figure. Job t owns
 * stripe t of every file and a contiguous arena slice, so no two
 * segments of the workload alias.
 *
 * The bench owns its files: a fresh throwaway directory under --root
 * (the first O_DIRECT-capable candidate of /var/tmp, $TMPDIR and .),
 * --dirs one-level subdirectories, and the files placed in them by a
 * --seed SplitMix64 draw -- the same seed lays out the same tree, so
 * numbers compare across runs. --direction read first prepares the
 * working set with unmeasured plain writes and fsync, so measured reads
 * return written data instead of sparse holes.
 *
 * A bench must not measure what it did not ask for: an incapable root, a
 * misaligned io size under --direct on, an unraisable descriptor limit
 * and mid-round engine failures are all fatal. --direct off keeps the
 * page cache in the path; only --direct on reports the device, and the
 * aio engine reaches true asynchrony only there.
 */

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <exception>
#include <fcntl.h>
#include <fmt/format.h>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>
#include "file/io/io_engine.h"
#include "file/io/io_engine_registry.h"
#include "status/status.h"

namespace {

using UC::Expected;
using UC::Status;
using UC::Transfer::IoEngine;
using IoJob = IoEngine::IoJob;

/** @brief Direct-IO alignment contract: addresses, offsets and sizes must
 *         all sit on this boundary while O_DIRECT is on. */
constexpr std::size_t kDirectAlignment = 512;
/** @brief Size of the O_DIRECT write that probes a candidate root. */
constexpr std::size_t kProbeBlock = 4096;
/** @brief Descriptor slack over --files for stdio and the engine's own fds. */
constexpr std::size_t kFdMargin = 16;

enum class Direction {
    Read,  /* file -> arena */
    Write, /* arena -> file */
};

/** @brief Drain path: Wait blocks per job, poll spins GetFinished. */
enum class Completion {
    Wait,
    Poll,
};

/** @brief Command line state of the bench, one field per option; the
 *         defaults mirror the --help text and must stay in sync with it. */
struct Options {
    std::string engine{}; /* empty takes this build's default engine */
    std::string root{};   /* empty takes the first capable candidate */
    Direction direction{Direction::Read};
    Completion completion{Completion::Wait};
    bool direct{true};
    std::size_t ioSize{4UL << 20};
    std::size_t countPerFile{1};
    std::size_t files{1024};
    std::size_t dirs{4096}; /* one-level subdirectories under the root */
    std::size_t seed{1};    /* layout seed of the random file placement */
    std::size_t ioDepth{16};
    std::size_t jobs{1};
    std::size_t warmup{3};
    std::size_t rounds{10};
    bool help{false};
};

/** @brief Parses one decimal unsigned integer; blanks, signs, garbage and
 *         out-of-range values reject. */
Expected<std::size_t> ParseUnsigned(std::string_view text)
{
    std::size_t value = 0;
    const char* const begin = text.data();
    const auto [ptr, ec] = std::from_chars(begin, begin + text.size(), value);
    if (text.empty() || ec != std::errc{} || ptr != begin + text.size()) {
        return Status::InvalidParam("expected an unsigned integer, got '{}'", text);
    }
    return value;
}

/**
 * @brief Parses one io size: a byte count with an optional binary unit
 *        suffix -- k/K, m/M or g/G, each optionally followed by b/B --
 *        so 512, 4k, 64KB, 1M and 2G all parse; zero rejects.
 */
Expected<std::size_t> ParseIoSize(std::string_view text)
{
    while (!text.empty() && text.front() == ' ') { text.remove_prefix(1); }
    while (!text.empty() && text.back() == ' ') { text.remove_suffix(1); }
    std::size_t numberEnd = 0;
    while (numberEnd < text.size() && text[numberEnd] >= '0' && text[numberEnd] <= '9') {
        ++numberEnd;
    }
    const auto number = ParseUnsigned(text.substr(0, numberEnd));
    if (!number.HasValue()) { return Status::InvalidParam("io size '{}' has no byte count", text); }
    std::string_view suffix = text.substr(numberEnd);
    unsigned unitShift = 0;
    if (!suffix.empty()) {
        const char unit = suffix.front();
        if (unit == 'k' || unit == 'K') {
            unitShift = 10;
        } else if (unit == 'm' || unit == 'M') {
            unitShift = 20;
        } else if (unit == 'g' || unit == 'G') {
            unitShift = 30;
        } else {
            return Status::InvalidParam("io size '{}' carries an unknown unit", text);
        }
        suffix.remove_prefix(1);
        if (!suffix.empty() && (suffix.front() == 'b' || suffix.front() == 'B')) {
            suffix.remove_prefix(1);
        }
        if (!suffix.empty()) {
            return Status::InvalidParam("io size '{}' carries trailing characters", text);
        }
    }
    const std::size_t sizeMax = std::numeric_limits<std::size_t>::max();
    if (number.Value() > (sizeMax >> unitShift)) {
        return Status::InvalidParam("io size '{}' overflows size_t", text);
    }
    const std::size_t size = number.Value() << unitShift;
    if (size == 0) { return Status::InvalidParam("io size '{}' is zero", text); }
    return size;
}

/**
 * @brief Parses one positive count, wrapping rejects with the option
 *        name that wants it.
 */
Expected<std::size_t> ParseCount(std::string_view text, std::string_view option)
{
    const auto parsed = ParseUnsigned(text);
    if (!parsed.HasValue()) {
        return Status::InvalidParam("{}: {}", option, parsed.Error().ToString());
    }
    if (parsed.Value() == 0) { return Status::InvalidParam("{} must be at least 1", option); }
    return parsed;
}

/** @brief Prints the usage; the defaults cited live in Options and must
 *         stay in sync with this text. */
void PrintHelp(std::string_view program)
{
    fmt::println("IO engine file read/write benchmark (UC::Transfer::IoEngine).");
    fmt::println("");
    fmt::println("Usage: {} [options]", program);
    fmt::println("");
    fmt::println("Options:");
    fmt::println("  --engine <name>         io engine name: psync | aio (default: build default)");
    fmt::println(
        "  --root <dir>            storage root: with --direct on it must support O_DIRECT");
    fmt::println(
        "                          writes (default: first capable of /var/tmp, $TMPDIR, .)");
    fmt::println(
        "  --direction <dir>       read | write (default: read); read prepares the working");
    fmt::println("                          set with unmeasured writes and fsync first");
    fmt::println(
        "  --completion <mode>     job completion mode: wait | poll (default: wait); poll");
    fmt::println(
        "                          consumes completions through GetFinished instead of Wait");
    fmt::println("  --direct <on|off>       O_DIRECT file IO (default: on); the io size must be a");
    fmt::println("                          multiple of 512; off keeps the page cache in the path");
    fmt::println("  --io-size <size>        segment size with k/m/g suffixes, a multiple of 512");
    fmt::println("                          under --direct on (default: 4M)");
    fmt::println("  --count-per-file <n>    segments per job per file (default: 1)");
    fmt::println("  --files <n>             files the workload spreads over (default: 1024); the");
    fmt::println(
        "                          bench raises RLIMIT_NOFILE to the hard limit when it must");
    fmt::println(
        "  --dirs <n>              one-level subdirectories under the root that the files");
    fmt::println("                          are placed in (default: 4096)");
    fmt::println(
        "  --seed <n>              layout seed of the random file placement: the same seed");
    fmt::println("                          builds the same tree (default: 1)");
    fmt::println("  --io-depth <n>          the engine's io depth (default: 16)");
    fmt::println(
        "  --jobs <n>              concurrent batch jobs in flight per round (default: 1)");
    fmt::println("  --warmup <n>            warmup rounds before measuring (default: 3)");
    fmt::println("  --rounds <n>            measured rounds (default: 10)");
    fmt::println("  --help                  print this help");
}

/** @brief Parses the command line; every reject names the offending option. */
Expected<Options> ParseOptions(int argc, char const* const argv[])
{
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        const auto takeValue = [&argv, &i, argc, &arg]() -> Expected<std::string_view> {
            if (i + 1 >= argc) { return Status::InvalidParam("option '{}' needs a value", arg); }
            return std::string_view{argv[++i]};
        };
        if (arg == "--help") {
            options.help = true;
        } else if (arg == "--engine") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            options.engine.assign(value.Value());
        } else if (arg == "--root") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            options.root.assign(value.Value());
        } else if (arg == "--direction") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            if (value.Value() == "read") {
                options.direction = Direction::Read;
            } else if (value.Value() == "write") {
                options.direction = Direction::Write;
            } else {
                return Status::InvalidParam("unknown direction '{}' (valid: read, write)",
                                            value.Value());
            }
        } else if (arg == "--completion") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            if (value.Value() == "wait") {
                options.completion = Completion::Wait;
            } else if (value.Value() == "poll") {
                options.completion = Completion::Poll;
            } else {
                return Status::InvalidParam("unknown completion mode '{}' (valid: wait, poll)",
                                            value.Value());
            }
        } else if (arg == "--direct") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            if (value.Value() == "on") {
                options.direct = true;
            } else if (value.Value() == "off") {
                options.direct = false;
            } else {
                return Status::InvalidParam("unknown --direct mode '{}' (valid: on, off)",
                                            value.Value());
            }
        } else if (arg == "--io-size") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseIoSize(value.Value());
            if (!parsed.HasValue()) {
                return Status::InvalidParam("--io-size: {}", parsed.Error().ToString());
            }
            options.ioSize = parsed.Value();
        } else if (arg == "--count-per-file") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--count-per-file");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.countPerFile = parsed.Value();
        } else if (arg == "--files") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--files");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.files = parsed.Value();
        } else if (arg == "--dirs") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--dirs");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.dirs = parsed.Value();
        } else if (arg == "--seed") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseUnsigned(value.Value());
            if (!parsed.HasValue()) {
                return Status::InvalidParam("--seed: {}", parsed.Error().ToString());
            }
            options.seed = parsed.Value();
        } else if (arg == "--io-depth") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--io-depth");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.ioDepth = parsed.Value();
        } else if (arg == "--jobs") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--jobs");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.jobs = parsed.Value();
        } else if (arg == "--warmup") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseUnsigned(value.Value());
            if (!parsed.HasValue()) {
                return Status::InvalidParam("--warmup: {}", parsed.Error().ToString());
            }
            options.warmup = parsed.Value();
        } else if (arg == "--rounds") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--rounds");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.rounds = parsed.Value();
        } else {
            return Status::InvalidParam("unknown option '{}' (try --help)", arg);
        }
    }
    return options;
}

/** @brief Byte layout of one round, derived from the options. */
struct Layout {
    std::size_t segmentsPerJob{0};
    std::size_t bytesPerJob{0};
    std::size_t bytesPerRound{0};
    std::size_t jobBytesPerFile{0}; /* one job's stripe in one file */
    std::size_t bytesPerFile{0};    /* every job's stripe in one file */
};

/**
 * @brief Computes the round layout; every product is overflow checked.
 *        Under --direct on the io size must be a multiple of the
 *        direct-IO alignment, which keeps every segment's address,
 *        offset and length aligned by construction.
 */
Expected<Layout> ComputeLayout(const Options& options)
{
    if (options.direct && options.ioSize % kDirectAlignment != 0) {
        return Status::InvalidParam(
            "--direct on requires the io size to be a multiple of {}, got {}", kDirectAlignment,
            options.ioSize);
    }
    const std::size_t sizeMax = std::numeric_limits<std::size_t>::max();
    Layout layout;
    if (options.files > sizeMax / options.countPerFile) {
        return Status::InvalidParam("{} files x {} segments per file overflows size_t",
                                    options.files, options.countPerFile);
    }
    layout.segmentsPerJob = options.files * options.countPerFile;
    if (layout.segmentsPerJob > sizeMax / options.ioSize) {
        return Status::InvalidParam("{} segments x {} bytes per segment overflows size_t",
                                    layout.segmentsPerJob, options.ioSize);
    }
    layout.bytesPerJob = layout.segmentsPerJob * options.ioSize;
    layout.jobBytesPerFile = options.countPerFile * options.ioSize;
    if (options.jobs > sizeMax / layout.bytesPerJob) {
        return Status::InvalidParam("{} jobs x {} bytes per job overflows size_t", options.jobs,
                                    layout.bytesPerJob);
    }
    layout.bytesPerRound = layout.bytesPerJob * options.jobs;
    if (options.jobs > sizeMax / layout.jobBytesPerFile) {
        return Status::InvalidParam("{} jobs x {} bytes per file stripe overflows size_t",
                                    options.jobs, layout.jobBytesPerFile);
    }
    layout.bytesPerFile = layout.jobBytesPerFile * options.jobs;
    return layout;
}

/** @brief Fills a buffer with the deterministic pattern of one seed --
 *         not zeros, which a compressing filesystem would optimize away. */
void FillPattern(std::byte* data, std::size_t size, std::uint64_t seed)
{
    std::uint64_t state = seed * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
    std::size_t off = 0;
    for (; off + sizeof(state) <= size; off += sizeof(state)) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        std::memcpy(data + off, &state, sizeof(state));
    }
    if (off < size) { std::memcpy(data + off, &state, size - off); }
}

/** @brief One SplitMix64 step, advancing state. Drives the random file
 *         placement; a power-of-two directory count keeps the modulo unbiased. */
std::uint64_t Mix64(std::uint64_t& state)
{
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t mixed = state;
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
    return mixed ^ (mixed >> 31);
}

/** @brief Whether the directory takes a 4 KiB O_DIRECT write: measured,
 *         not assumed -- tmpfs gained O_DIRECT only in recent kernels
 *         and overlayfs depends on its upper layer. */
bool DirectCapable(const std::string& directory)
{
    if (directory.empty()) { return false; }
    std::string pattern = directory + "/bench_file_io_probe_XXXXXX";
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    char* const created = ::mkdtemp(buffer.data());
    if (created == nullptr) { return false; }
    const std::string probe = std::string(created) + "/probe";
    bool capable = false;
    void* block = nullptr;
    do {
        if (::posix_memalign(&block, kDirectAlignment, kProbeBlock) != 0) { break; }
        const int plain = ::open(probe.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (plain < 0) { break; }  // not even buffered-writable
        ::close(plain);
        const int direct = ::open(probe.c_str(), O_WRONLY | O_DIRECT);
        if (direct < 0) { break; }
        capable = ::write(direct, block, kProbeBlock) == static_cast<ssize_t>(kProbeBlock);
        ::close(direct);
    } while (false);
    ::free(block);
    ::unlink(probe.c_str());
    ::rmdir(created);
    return capable;
}

/**
 * @brief The bench's throwaway storage root: a fresh directory under a
 *        capable base -- O_DIRECT-capable under --direct on, merely
 *        writable otherwise -- removed recursively at teardown. A
 *        requested base that fails is fatal: a bench must not measure a
 *        root it did not ask for.
 */
class TempRoot {
public:
    TempRoot() = default;
    TempRoot(const TempRoot&) = delete;
    TempRoot& operator=(const TempRoot&) = delete;
    ~TempRoot() { RemoveTree(path_); }

    Status Create(const std::string& requested, bool direct)
    {
        std::vector<std::string> bases;
        if (!requested.empty()) {
            bases.push_back(requested);
        } else {
            const char* const tmpdir = ::getenv("TMPDIR");
            const std::vector<std::string> candidates{"/var/tmp", tmpdir != nullptr ? tmpdir : "",
                                                      "."};
            for (const std::string& candidate : candidates) {
                if (!candidate.empty()) { bases.push_back(candidate); }
            }
        }
        for (const std::string& base : bases) {
            if (direct && !DirectCapable(base)) {
                if (!requested.empty()) {
                    return Status::InvalidParam(
                        "root '{}' does not take O_DIRECT writes, which --direct on requires",
                        requested);
                }
                continue;
            }
            std::string pattern = base + "/bench_file_io_XXXXXX";
            std::vector<char> buffer(pattern.begin(), pattern.end());
            buffer.push_back('\0');
            char* const created = ::mkdtemp(buffer.data());
            if (created == nullptr) {
                if (!requested.empty()) {
                    return Status::OsApiError("mkdtemp under {} failed: {}", base,
                                              std::strerror(errno));
                }
                continue;
            }
            path_ = created;
            return Status::Ok();
        }
        return Status::OsApiError("no {} directory among /var/tmp, $TMPDIR and .; pass --root",
                                  direct ? "O_DIRECT-capable" : "writable");
    }

    const std::string& Path() const { return path_; }

private:
    static void RemoveTree(const std::string& path)
    {
        ::DIR* dir = ::opendir(path.c_str());
        if (dir == nullptr) { return; }
        while (const ::dirent* entry = ::readdir(dir)) {
            const std::string name = entry->d_name;
            if (name == "." || name == "..") { continue; }
            const std::string child = path + "/" + name;
            bool directory = entry->d_type == DT_DIR;
            if (entry->d_type == DT_UNKNOWN) {
                struct ::stat info{};
                directory = ::stat(child.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
            }
            if (directory) {
                RemoveTree(child);
            } else {
                ::unlink(child.c_str());
            }
        }
        ::closedir(dir);
        ::rmdir(path.c_str());
    }

    std::string path_;
};

/**
 * @brief The bench's working set: one 512-aligned block of a whole round,
 *        patterned and mlocked so no measured round pays a page fault.
 *        Job t owns the contiguous slice [t x bytesPerJob, (t+1) x
 *        bytesPerJob).
 */
class Arena {
public:
    Arena() = default;
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    ~Arena() { Release(); }

    Status Allocate(std::size_t bytes);
    void Release() noexcept;

    std::byte* Base() const noexcept { return base_; }

private:
    std::byte* base_{nullptr};
    std::size_t bytes_{0};
};

Status Arena::Allocate(std::size_t bytes)
{
    Release();
    void* base = nullptr;
    if (::posix_memalign(&base, kDirectAlignment, bytes) != 0) {
        return Status::OsApiError(
            "allocating the {} byte arena failed (lower --jobs, --files, --count-per-file or "
            "--io-size)",
            bytes);
    }
    FillPattern(static_cast<std::byte*>(base), bytes, 1);
    ::mlock(base, bytes); /* best effort: keep the pages resident */
    base_ = static_cast<std::byte*>(base);
    bytes_ = bytes;
    return Status::Ok();
}

void Arena::Release() noexcept
{
    if (base_ == nullptr) { return; }
    ::free(base_);
    base_ = nullptr;
    bytes_ = 0;
}

/** @brief Full positional write, EINTR-safe; a short or failed write is
 *         an error carrying errno. */
Status WriteAt(int32_t fd, const void* data, std::size_t size, std::size_t offset)
{
    const char* const cursor = static_cast<const char*>(data);
    std::size_t done = 0;
    while (done < size) {
        const ssize_t moved =
            ::pwrite(fd, cursor + done, size - done, static_cast<off_t>(offset + done));
        if (moved < 0) {
            if (errno == EINTR) { continue; }
            return Status::OsApiError("pwrite(fd={}, offset={}, length={}) failed: {}", fd,
                                      offset + done, size - done, std::strerror(errno));
        }
        if (moved == 0) {
            return Status::OsApiError("pwrite(fd={}, offset={}) stopped after {} bytes", fd, offset,
                                      done);
        }
        done += static_cast<std::size_t>(moved);
    }
    return Status::Ok();
}

/**
 * @brief The bench's working files: --dirs one-level subdirectories under
 *        the throwaway root, --files O_RDWR descriptors placed in them
 *        by a --seed draw -- one directory may take several files and
 *        some stay empty. O_RDWR for both directions: read's unmeasured
 *        prepare still writes, and the engine path is the same.
 */
class FileSet {
public:
    FileSet() = default;
    FileSet(const FileSet&) = delete;
    FileSet& operator=(const FileSet&) = delete;
    ~FileSet() { Release(); }

    Status Open(const std::string& root, std::size_t count, std::size_t dirs, std::size_t seed,
                bool direct);
    /**
     * @brief Writes every job's stripe of every file from the arena and
     *         fsyncs, so measured reads return written data instead of
     *         sparse holes. Plain writes, never the engine: the bench
     *         must not warm the path it measures.
     */
    Status Prepare(const Arena& arena, const Layout& layout, std::size_t jobs);
    void Release() noexcept;

    const std::vector<int32_t>& Handles() const noexcept { return fds_; }

private:
    std::vector<int32_t> fds_{};
};

Status FileSet::Open(const std::string& root, std::size_t count, std::size_t dirs, std::size_t seed,
                     bool direct)
{
    Release();
    /* all subdirectories exist, occupied or not: an empty one costs nothing */
    for (std::size_t d = 0; d < dirs; ++d) {
        const std::string path = fmt::format("{}/d_{:04}", root, d);
        if (::mkdir(path.c_str(), 0755) != 0) {
            return Status::OsApiError("creating {} failed: {}", path, std::strerror(errno));
        }
    }
    fds_.reserve(count);
    std::uint64_t state = seed;
    const int extraFlags = direct ? O_DIRECT : 0;
    for (std::size_t f = 0; f < count; ++f) {
        const std::size_t dir = static_cast<std::size_t>(Mix64(state)) % dirs;
        const std::string path = fmt::format("{}/d_{:04}/file_{}", root, dir, f);
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | extraFlags, 0644);
        if (fd < 0) {
            const int err = errno;
            Release();
            return Status::OsApiError("opening {} failed: {}", path, std::strerror(err));
        }
        fds_.push_back(static_cast<int32_t>(fd));
    }
    return Status::Ok();
}

Status FileSet::Prepare(const Arena& arena, const Layout& layout, std::size_t jobs)
{
    for (std::size_t f = 0; f < fds_.size(); ++f) {
        const std::size_t stripeBase = f * layout.jobBytesPerFile;
        for (std::size_t t = 0; t < jobs; ++t) {
            const std::byte* source = arena.Base() + t * layout.bytesPerJob + stripeBase;
            const Status written =
                WriteAt(fds_[f], source, layout.jobBytesPerFile, t * layout.jobBytesPerFile);
            if (written.Failure()) { return written; }
        }
        if (::fsync(fds_[f]) != 0) {
            return Status::OsApiError("fsync of file {} failed: {}", f, std::strerror(errno));
        }
    }
    return Status::Ok();
}

void FileSet::Release() noexcept
{
    for (int32_t fd : fds_) { ::close(fd); }
    fds_.clear();
}

/** @brief Raises a soft RLIMIT_NOFILE below the need to the hard limit;
 *         a hard limit below the need is fatal, not a smaller workload. */
Status EnsureFileLimit(std::size_t fileCount)
{
    const std::size_t needed = fileCount + kFdMargin;
    struct rlimit limit{};
    if (::getrlimit(RLIMIT_NOFILE, &limit) != 0) {
        return Status::OsApiError("getrlimit(RLIMIT_NOFILE) failed: {}", std::strerror(errno));
    }
    if (limit.rlim_cur >= needed) { return Status::Ok(); }
    if (limit.rlim_max != RLIM_INFINITY && limit.rlim_max < needed) {
        return Status::InvalidParam(
            "--files {} needs {} file descriptors but the hard limit is {}; raise the limit "
            "(ulimit -n) or lower --files",
            fileCount, needed, static_cast<std::size_t>(limit.rlim_max));
    }
    struct rlimit raised = limit;
    raised.rlim_cur = limit.rlim_max == RLIM_INFINITY ? needed : limit.rlim_max;
    if (::setrlimit(RLIMIT_NOFILE, &raised) != 0) {
        return Status::OsApiError("raising the file descriptor limit from {} to {} failed: {}",
                                  static_cast<std::size_t>(limit.rlim_cur),
                                  static_cast<std::size_t>(raised.rlim_cur), std::strerror(errno));
    }
    return Status::Ok();
}

/**
 * @brief Prebuilt transfer plan of one round: job t owns stripe t of
 *        every file and a contiguous arena slice, so no two segments
 *        alias. Resubmitted under the same ids every round.
 */
struct Workload {
    std::vector<IoJob> jobs;
    std::size_t bytesPerRound{0};
};

Workload BuildWorkload(const Options& options, const Layout& layout, const Arena& arena,
                       const FileSet& files)
{
    Workload workload;
    workload.jobs.resize(options.jobs);
    workload.bytesPerRound = layout.bytesPerRound;
    auto* const cursor = arena.Base();
    for (std::size_t t = 0; t < options.jobs; ++t) {
        IoJob& job = workload.jobs[t];
        job.fileHandles.reserve(layout.segmentsPerJob);
        job.offsets.reserve(layout.segmentsPerJob);
        job.lengths.reserve(layout.segmentsPerJob);
        job.addresses.reserve(layout.segmentsPerJob);
        const std::size_t stripeBase = t * layout.jobBytesPerFile;
        std::size_t offset = 0; /* arena offset within the job's slice */
        for (std::size_t f = 0; f < options.files; ++f) {
            for (std::size_t c = 0; c < options.countPerFile; ++c) {
                job.fileHandles.push_back(files.Handles()[f]);
                job.offsets.push_back(stripeBase + c * options.ioSize);
                job.lengths.push_back(options.ioSize);
                job.addresses.push_back(cursor + t * layout.bytesPerJob + offset);
                offset += options.ioSize;
            }
        }
    }
    return workload;
}

/** @brief One measured quantity of a round: bytes moved and seconds spent. */
struct RoundResult {
    std::size_t bytes{0};
    double seconds{0.0};
};

/**
 * @brief Runs one round: submits every job at once, then consumes every
 *        completion -- in id order through Wait, or by spinning
 *        GetFinished until the round's jobs are home. Failures surface
 *        through the drain, either path carrying the verdict's detail.
 *        Submissions overlap in flight, so the round measures bandwidth,
 *        not per-call latency.
 */
Expected<RoundResult> RunRound(IoEngine& engine, const Workload& workload, Direction direction,
                               Completion completion)
{
    const auto begin = std::chrono::steady_clock::now();
    for (std::size_t t = 0; t < workload.jobs.size(); ++t) {
        const Status submitted = direction == Direction::Write
                                     ? engine.SubmitWriteV(t, workload.jobs[t])
                                     : engine.SubmitReadV(t, workload.jobs[t]);
        if (submitted.Failure()) { return submitted; }
    }
    if (completion == Completion::Wait) {
        for (std::size_t t = 0; t < workload.jobs.size(); ++t) {
            const Status settled = engine.Wait(t);
            if (settled.Failure()) { return settled; }
        }
    } else {
        std::size_t consumed = 0;
        while (consumed < workload.jobs.size()) {
            const auto finished = engine.GetFinished();
            if (!finished.HasValue()) { return finished.Error(); }
            for (const std::pair<std::size_t, Status>& entry : finished.Value()) {
                if (entry.second.Failure()) {
                    return Status::OsApiError("job {} failed: {}", entry.first,
                                              entry.second.ToString());
                }
                ++consumed;
            }
        }
    }
    const auto end = std::chrono::steady_clock::now();
    return RoundResult{workload.bytesPerRound, std::chrono::duration<double>(end - begin).count()};
}

/** @brief GB/s -- 10^9 bytes per second -- of one round. */
double Bandwidth(const RoundResult& round)
{
    return static_cast<double>(round.bytes) / round.seconds / 1e9;
}

/** @brief Echoes the effective configuration before the first byte moves. */
void PrintConfig(const Options& options, const Layout& layout, const std::string& root)
{
    fmt::println("engine           : {}",
                 options.engine.empty() ? "(build default)" : options.engine);
    fmt::println("root             : {}", root);
    fmt::println("direction        : {}", options.direction == Direction::Read ? "read" : "write");
    fmt::println("completion       : {}", options.completion == Completion::Wait ? "wait" : "poll");
    fmt::println("direct           : {}", options.direct ? "on (O_DIRECT)" : "off (buffered)");
    fmt::println("files            : {}", options.files);
    fmt::println("dirs             : {}", options.dirs);
    fmt::println("seed             : {}", options.seed);
    fmt::println("count per file   : {}", options.countPerFile);
    fmt::println("io size (bytes)  : {}", options.ioSize);
    fmt::println("io depth         : {}", options.ioDepth);
    fmt::println("jobs             : {}", options.jobs);
    fmt::println("segments per job : {}", layout.segmentsPerJob);
    fmt::println("bytes per job    : {}", layout.bytesPerJob);
    fmt::println("bytes per round  : {}", layout.bytesPerRound);
    fmt::println("bytes per file   : {}", layout.bytesPerFile);
    fmt::println("warmup rounds    : {}", options.warmup);
    fmt::println("test rounds      : {}", options.rounds);
    fmt::println("");
}

/**
 * @brief Aggregates the measured rounds: byte and wall totals plus the
 *         bandwidth spread. The average weighs rounds by byte count,
 *         which is the plain mean here.
 */
void PrintSummary(const std::vector<RoundResult>& results)
{
    std::size_t bytes = 0;
    double seconds = 0.0;
    double best = 0.0;
    double worst = std::numeric_limits<double>::max();
    for (const RoundResult& round : results) {
        bytes += round.bytes;
        seconds += round.seconds;
        best = std::max(best, Bandwidth(round));
        worst = std::min(worst, Bandwidth(round));
    }
    const double average = static_cast<double>(bytes) / seconds / 1e9;
    fmt::println("");
    fmt::println("total    : {} bytes ({:.2f} GiB) in {:.3f} ms", bytes,
                 static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0), seconds * 1000.0);
    fmt::println("bandwidth: {:.2f} GB/s avg, {:.2f} GB/s min, {:.2f} GB/s max", average, worst,
                 best);
}

/** @brief Reports a fatal status on stderr; the bench has no recovery path. */
int Fail(const Status& status)
{
    fmt::println(stderr, "bench_file_io: {}", status.ToString());
    return EXIT_FAILURE;
}

/** @brief Benchmark body: parse, prepare, warm up, measure, report. */
int Run(int argc, char const* const argv[])
{
    const auto parsed = ParseOptions(argc, argv);
    if (!parsed.HasValue()) {
        fmt::println(stderr, "bench_file_io: {}", parsed.Error().ToString());
        fmt::println(stderr, "run with --help for usage");
        return EXIT_FAILURE;
    }
    const Options& options = parsed.Value();
    if (options.help) {
        PrintHelp(argv[0]);
        return EXIT_SUCCESS;
    }

    const auto layoutCreated = ComputeLayout(options);
    if (!layoutCreated.HasValue()) { return Fail(layoutCreated.Error()); }
    const Layout layout = layoutCreated.Value();

    /* reject an unknown engine name before any resource moves */
    if (!options.engine.empty()) {
        const auto kind = UC::Transfer::IoEngineKindFromName(options.engine);
        if (!kind.HasValue()) { return Fail(kind.Error()); }
    }

    if (const Status st = EnsureFileLimit(options.files); st.Failure()) { return Fail(st); }

    TempRoot root;
    if (const Status st = root.Create(options.root, options.direct); st.Failure()) {
        return Fail(st);
    }

    PrintConfig(options, layout, root.Path());

    Arena arena;
    if (const Status st = arena.Allocate(layout.bytesPerRound); st.Failure()) { return Fail(st); }

    FileSet files;
    if (const Status st =
            files.Open(root.Path(), options.files, options.dirs, options.seed, options.direct);
        st.Failure()) {
        return Fail(st);
    }

    if (options.direction == Direction::Read) {
        if (const Status st = files.Prepare(arena, layout, options.jobs); st.Failure()) {
            return Fail(st);
        }
        fmt::println("prepare          : {} bytes over {} files", layout.bytesPerRound,
                     options.files);
    }

    const Workload workload = BuildWorkload(options, layout, arena, files);

    auto created = UC::Transfer::IoEngineRegistry::Instance().Create(options.engine);
    if (!created.HasValue()) { return Fail(created.Error()); }
    std::unique_ptr<IoEngine> engine{created.Value()};
    if (const Status st = engine->Setup(IoEngine::InitParam{options.ioDepth}); st.Failure()) {
        return Fail(st);
    }

    for (std::size_t w = 1; w <= options.warmup; ++w) {
        const auto round = RunRound(*engine, workload, options.direction, options.completion);
        if (!round.HasValue()) { return Fail(round.Error()); }
        fmt::println("warmup {}/{}: {} bytes in {:.3f} ms", w, options.warmup, round.Value().bytes,
                     round.Value().seconds * 1000.0);
    }

    std::vector<RoundResult> results;
    results.reserve(options.rounds);
    for (std::size_t r = 1; r <= options.rounds; ++r) {
        const auto round = RunRound(*engine, workload, options.direction, options.completion);
        if (!round.HasValue()) { return Fail(round.Error()); }
        results.push_back(round.Value());
        fmt::println("round {}/{}: {} bytes in {:.3f} ms, {:.2f} GB/s", r, options.rounds,
                     round.Value().bytes, round.Value().seconds * 1000.0, Bandwidth(round.Value()));
    }
    PrintSummary(results);
    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char const* argv[])
{
    try {
        return Run(argc, argv);
    } catch (const std::bad_alloc&) {
        fmt::println(stderr, "bench_file_io: out of memory");
        return EXIT_FAILURE;
    } catch (const std::exception& error) {
        fmt::println(stderr, "bench_file_io: {}", error.what());
        return EXIT_FAILURE;
    }
}
