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
 * Storage environment validator: run it before benchmarking any software
 * IO stack, so the software's numbers are read against the environment's
 * real ceiling instead of a wish. Everything is measured with plain
 * positional reads and writes -- no IoEngine, no code shared with the
 * stack under test -- so a defect of the measured stack cannot bias the
 * reference.
 *
 * Six phases:
 *   1. probe         O_DIRECT capability and the root's filesystem type
 *   2. compression   an incompressible pattern file and its
 *                    zeroed twin are written and read back; a clearly
 *                    faster zero read means the storage stack optimizes
 *                    compressible data, and zero-based references (dd of
 *                    /dev/zero) report that fast path, not the device
 *   3. read ceiling  incompressible data, O_DIRECT, thread sweep
 *   4. ram ceiling   buffered read of the cached file: memcpy speed
 *   5. stability     round-to-round spread and drift of the threaded read,
 *                    measured before the write phase so recent writes
 *                    cannot masquerade as environment noise
 *   6. write ceiling incompressible writes, single- and multi-threaded
 *
 * Exit codes: 0 clean, 1 warnings (compression detected, spread or drift
 * over threshold, O_DIRECT unavailable), 2 fatal (cannot run at all).
 */

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>
#include "status/status.h"

namespace {

using UC::Expected;
using UC::Status;

/** @brief Direct-IO alignment contract: addresses, offsets and sizes must
 *         sit on this boundary while O_DIRECT is on. */
constexpr std::size_t kDirectAlignment = 512;
/** @brief Transfer granularity of every measured stream. */
constexpr std::size_t kSegment = 4UL << 20;
/** @brief Size of the O_DIRECT write that probes a candidate root. */
constexpr std::size_t kProbeBlock = 4096;
/** @brief Thread cap: every worker owns one 4 MiB scratch slot. */
constexpr std::size_t kMaxThreads = 64;
/** @brief A zero read this much faster than a pattern read means the
 *         storage stack optimizes compressible data. */
constexpr double kCompressionRatio = 1.5;
/** @brief Stability thresholds of the read spread and half-to-half drift. */
constexpr double kCvWarnPercent = 10.0;
constexpr double kDriftWarnFraction = 0.10;

/** @brief Command line state; defaults mirror the --help text. */
struct Options {
    std::string root{}; /* empty takes the first capable candidate */
    std::size_t gib{4}; /* large enough to separate compressed fast paths
                           from their fixed overheads: at 1 GiB a compressing
                           stack can hide behind a 1.3x ratio */
    std::size_t threads{16};
    std::size_t rounds{5};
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

/** @brief Prints the usage; the defaults cited live in Options. */
void PrintHelp(std::string_view program)
{
    fmt::println("storage environment validator (run before software IO benchmarks).");
    fmt::println("");
    fmt::println("Usage: {} [options]", program);
    fmt::println("");
    fmt::println("Options:");
    fmt::println("  --root <dir>     storage root (default: first O_DIRECT-capable of /var/tmp,");
    fmt::println("                   $TMPDIR, .; a root without O_DIRECT degrades to buffered)");
    fmt::println("  --gib <n>        size of every working file in GiB (default: 4; smaller files");
    fmt::println("                   can hide a compressing stack behind fixed overheads)");
    fmt::println("  --threads <n>    worker threads of the ceiling sweeps (default: 16, max {})",
                 kMaxThreads);
    fmt::println("  --rounds <n>     rounds of the write and stability phases (default: 5)");
    fmt::println("  --help           print this help");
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
        } else if (arg == "--root") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            options.root.assign(value.Value());
        } else if (arg == "--gib") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseUnsigned(value.Value());
            if (!parsed.HasValue()) {
                return Status::InvalidParam("--gib: {}", parsed.Error().ToString());
            }
            options.gib = parsed.Value();
        } else if (arg == "--threads") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseUnsigned(value.Value());
            if (!parsed.HasValue()) {
                return Status::InvalidParam("--threads: {}", parsed.Error().ToString());
            }
            options.threads = parsed.Value();
        } else if (arg == "--rounds") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseUnsigned(value.Value());
            if (!parsed.HasValue()) {
                return Status::InvalidParam("--rounds: {}", parsed.Error().ToString());
            }
            options.rounds = parsed.Value();
        } else {
            return Status::InvalidParam("unknown option '{}' (try --help)", arg);
        }
    }
    return options;
}

/** @brief statfs type name of the common filesystems, the hex magic otherwise. */
std::string FsTypeName(const std::string& path)
{
    struct ::statfs info{};
    if (::statfs(path.c_str(), &info) != 0) {
        return fmt::format("unknown (statfs failed: {})", std::strerror(errno));
    }
    switch (info.f_type) {
        case 0x794c7630: return "overlay";
        case 0xef53: return "ext2/3/4";
        case 0x01021994: return "tmpfs";
        case 0x58465342: return "xfs";
        case 0x9123683e: return "btrfs";
        case 0x6969: return "nfs";
        default: return fmt::format("magic {:#x}", info.f_type);
    }
}

/** @brief One unbroken xorshift stream: the state lives in the caller so
 *         segment boundaries do not reset it. */
class PatternStream {
public:
    explicit PatternStream(std::uint64_t seed)
        : state_(seed * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL)
    {
    }

    void Fill(void* data, std::size_t size)
    {
        char* const cursor = static_cast<char*>(data);
        std::size_t off = 0;
        for (; off + sizeof(state_) <= size; off += sizeof(state_)) {
            Step();
            std::memcpy(cursor + off, &state_, sizeof(state_));
        }
        if (off < size) {
            Step();
            std::memcpy(cursor + off, &state_, size - off);
        }
    }

private:
    void Step()
    {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 7;
        state_ ^= state_ << 17;
    }

    std::uint64_t state_;
};

/** @brief Whether the directory takes a 4 KiB O_DIRECT write: measured, not
 *         assumed -- tmpfs gained O_DIRECT only in recent kernels and
 *         overlayfs depends on its upper layer. */
bool DirectCapable(const std::string& directory)
{
    if (directory.empty()) { return false; }
    std::string pattern = directory + "/bench_env_io_probe_XXXXXX";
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
        if (plain < 0) { break; }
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
 * @brief The validator's throwaway storage root: a fresh directory under a
 *        base picked by capability -- O_DIRECT-capable when possible, else
 *        the first merely writable one (buffered mode, reported as a
 *        warning) -- removed recursively at teardown.
 */
class TempRoot {
public:
    TempRoot() = default;
    TempRoot(const TempRoot&) = delete;
    TempRoot& operator=(const TempRoot&) = delete;
    ~TempRoot() { RemoveTree(path_); }

    Status Create(const std::string& requested, bool& direct)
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
        std::string fallback; /* first merely writable candidate */
        for (const std::string& base : bases) {
            if (DirectCapable(base)) {
                if (const Status st = MakeTemp(base); st.Failure()) { return st; }
                direct = true;
                return Status::Ok();
            }
            if (fallback.empty()) { fallback = base; }
        }
        if (fallback.empty()) {
            return Status::OsApiError(
                "no writable directory among /var/tmp, $TMPDIR and .; pass --root");
        }
        if (const Status st = MakeTemp(fallback); st.Failure()) { return st; }
        direct = false;
        return Status::Ok();
    }

    const std::string& Path() const { return path_; }

private:
    Status MakeTemp(const std::string& base)
    {
        std::string pattern = base + "/bench_env_io_XXXXXX";
        std::vector<char> buffer(pattern.begin(), pattern.end());
        buffer.push_back('\0');
        char* const created = ::mkdtemp(buffer.data());
        if (created == nullptr) {
            return Status::OsApiError("mkdtemp under {} failed: {}", base, std::strerror(errno));
        }
        path_ = created;
        return Status::Ok();
    }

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

/** @brief 512-aligned scratch slots, one segment each: readers land their
 *         data in them, and the prepare and write phases source their data
 *         out of them. */
class Slots {
public:
    Slots() = default;
    Slots(const Slots&) = delete;
    Slots& operator=(const Slots&) = delete;
    ~Slots() { Release(); }

    Status Allocate(std::size_t count)
    {
        Release();
        if (::posix_memalign(reinterpret_cast<void**>(&base_), kDirectAlignment,
                             count * kSegment) != 0) {
            return Status::OsApiError("allocating {} scratch slots failed (lower --threads)",
                                      count);
        }
        count_ = count;
        return Status::Ok();
    }
    void Release() noexcept
    {
        ::free(base_);
        base_ = nullptr;
        count_ = 0;
    }
    char* At(std::size_t index) const noexcept { return base_ + index * kSegment; }
    std::size_t Count() const noexcept { return count_; }

private:
    char* base_{nullptr};
    std::size_t count_{0};
};

/** @brief Owning descriptor; the tool holds at most three at a time. */
class FileHandle {
public:
    FileHandle() = default;
    FileHandle(const FileHandle&) = delete;
    FileHandle& operator=(const FileHandle&) = delete;
    ~FileHandle() { Reset(); }

    void Adopt(int32_t fd) noexcept
    {
        Reset();
        fd_ = fd;
    }
    void Reset() noexcept
    {
        if (fd_ >= 0) { ::close(fd_); }
        fd_ = -1;
    }
    int32_t Fd() const noexcept { return fd_; }

private:
    int32_t fd_{-1};
};

double NowSec()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/** @brief Full positional read, EINTR-safe; a short or failed read is an error. */
Status ReadAt(int32_t fd, void* data, std::size_t size, std::size_t offset)
{
    char* const cursor = static_cast<char*>(data);
    std::size_t done = 0;
    while (done < size) {
        const ssize_t moved =
            ::pread(fd, cursor + done, size - done, static_cast<off_t>(offset + done));
        if (moved < 0) {
            if (errno == EINTR) { continue; }
            return Status::OsApiError("pread(fd={}, offset={}, length={}) failed: {}", fd,
                                      offset + done, size - done, std::strerror(errno));
        }
        if (moved == 0) {
            return Status::OsApiError("pread(fd={}, offset={}) hit end of file after {} bytes", fd,
                                      offset, done);
        }
        done += static_cast<std::size_t>(moved);
    }
    return Status::Ok();
}

/** @brief Full positional write, EINTR-safe; a short or failed write is an error. */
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
 * @brief Reads the whole file with `threads` concurrent segment readers
 *        drawing indices from a shared atomic counter; worker t lands its
 *        data in slot t. Returns the wall seconds of the whole run.
 */
Expected<double> ReadFileThreaded(int32_t fd, std::size_t segments, std::size_t threads,
                                  const Slots& slots)
{
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex errorMutex;
    std::string error;
    const auto worker = [&](std::size_t slot) {
        char* const dst = slots.At(slot);
        while (!failed.load(std::memory_order_relaxed)) {
            const std::size_t seg = next.fetch_add(1, std::memory_order_relaxed);
            if (seg >= segments) { return; }
            const Status st = ReadAt(fd, dst, kSegment, seg * kSegment);
            if (st.Failure()) {
                {
                    const std::lock_guard<std::mutex> lock(errorMutex);
                    if (error.empty()) { error = st.ToString(); }
                }
                failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    };
    std::vector<std::thread> workers;
    workers.reserve(threads);
    const double begin = NowSec();
    try {
        for (std::size_t t = 0; t < threads; ++t) { workers.emplace_back(worker, t); }
    } catch (const std::system_error& spawn) {
        for (std::thread& worker : workers) { worker.join(); }
        return Status::OsApiError("spawning {} read workers failed: {}", threads, spawn.what());
    }
    for (std::thread& worker : workers) { worker.join(); }
    const double seconds = NowSec() - begin;
    if (failed.load()) { return Status::OsApiError("segment read failed: {}", error); }
    return seconds;
}

/** @brief Writes the whole file from one stream: untimed preparation. */
Status WriteFilePatterned(int32_t fd, std::size_t segments, PatternStream& stream, void* scratch)
{
    for (std::size_t seg = 0; seg < segments; ++seg) {
        stream.Fill(scratch, kSegment);
        const Status st = WriteAt(fd, scratch, kSegment, seg * kSegment);
        if (st.Failure()) { return st; }
    }
    return Status::Ok();
}

/** @brief Writes the whole file sequentially, segment n from slot n mod count. */
Expected<double> WriteFileSequential(int32_t fd, std::size_t segments, const Slots& slots)
{
    const double begin = NowSec();
    for (std::size_t seg = 0; seg < segments; ++seg) {
        const Status st = WriteAt(fd, slots.At(seg % slots.Count()), kSegment, seg * kSegment);
        if (st.Failure()) { return st; }
    }
    return NowSec() - begin;
}

/** @brief Concurrent writers draw segments from an atomic counter: shared
 *         read-only sources, disjoint offsets, so one descriptor never races. */
Expected<double> WriteFileThreaded(int32_t fd, std::size_t segments, std::size_t threads,
                                   const Slots& slots)
{
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex errorMutex;
    std::string error;
    const auto worker = [&]() {
        while (!failed.load(std::memory_order_relaxed)) {
            const std::size_t seg = next.fetch_add(1, std::memory_order_relaxed);
            if (seg >= segments) { return; }
            const Status st = WriteAt(fd, slots.At(seg % slots.Count()), kSegment, seg * kSegment);
            if (st.Failure()) {
                {
                    const std::lock_guard<std::mutex> lock(errorMutex);
                    if (error.empty()) { error = st.ToString(); }
                }
                failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    };
    std::vector<std::thread> workers;
    workers.reserve(threads);
    const double begin = NowSec();
    try {
        for (std::size_t t = 0; t < threads; ++t) { workers.emplace_back(worker); }
    } catch (const std::system_error& spawn) {
        for (std::thread& worker : workers) { worker.join(); }
        return Status::OsApiError("spawning {} write workers failed: {}", threads, spawn.what());
    }
    for (std::thread& worker : workers) { worker.join(); }
    const double seconds = NowSec() - begin;
    if (failed.load()) { return Status::OsApiError("segment write failed: {}", error); }
    return seconds;
}

/** @brief Opens one working file; readOnly never creates. */
Expected<int32_t> OpenFile(const std::string& path, bool direct, bool readOnly)
{
    const int flags =
        (readOnly ? O_RDONLY : O_RDWR | O_CREAT) | O_CLOEXEC | (direct ? O_DIRECT : 0);
    const int fd = ::open(path.c_str(), flags, 0644);
    if (fd < 0) { return Status::OsApiError("opening {} failed: {}", path, std::strerror(errno)); }
    return static_cast<int32_t>(fd);
}

double Mean(const std::vector<double>& values)
{
    double sum = 0.0;
    for (const double value : values) { sum += value; }
    return values.empty() ? 0.0 : sum / values.size();
}

double Stdev(const std::vector<double>& values)
{
    if (values.size() < 2) { return 0.0; }
    const double mean = Mean(values);
    double acc = 0.0;
    for (const double value : values) { acc += (value - mean) * (value - mean); }
    return std::sqrt(acc / values.size());
}

/** @brief GB/s -- 10^9 bytes per second -- of one timed pass. */
double GbSecs(std::size_t bytes, double seconds)
{
    return static_cast<double>(bytes) / seconds / 1e9;
}

/** @brief Echoes the effective configuration before the first byte moves. */
void PrintConfig(const Options& options, const std::string& root, const std::string& fsType,
                 bool direct)
{
    fmt::println("root             : {}", root);
    fmt::println("filesystem       : {}", fsType);
    fmt::println("direct           : {}",
                 direct ? "on (O_DIRECT)" : "off (buffered; O_DIRECT unavailable on this root)");
    fmt::println("file size        : {} GiB", options.gib);
    fmt::println("threads          : {}", options.threads);
    fmt::println("rounds           : {}", options.rounds);
    fmt::println("");
}

/** @brief Reports a fatal status on stderr and yields the fatal exit code. */
int Fail(const Status& status)
{
    fmt::println(stderr, "bench_env_io: {}", status.ToString());
    return 2;
}

/** @brief Validator body: probe, measure, judge. */
int Run(int argc, char const* const argv[])
{
    const auto parsed = ParseOptions(argc, argv);
    if (!parsed.HasValue()) {
        fmt::println(stderr, "bench_env_io: {}", parsed.Error().ToString());
        fmt::println(stderr, "run with --help for usage");
        return 2;
    }
    const Options& options = parsed.Value();
    if (options.help) {
        PrintHelp(argv[0]);
        return 0;
    }
    if (options.gib == 0) { return Fail(Status::InvalidParam("--gib must be at least 1")); }
    if (options.gib > (std::numeric_limits<std::size_t>::max() >> 30)) {
        return Fail(Status::InvalidParam("--gib {} overflows size_t", options.gib));
    }
    if (options.threads == 0) { return Fail(Status::InvalidParam("--threads must be at least 1")); }
    if (options.threads > kMaxThreads) {
        return Fail(Status::InvalidParam("--threads must be at most {}", kMaxThreads));
    }
    if (options.rounds == 0) { return Fail(Status::InvalidParam("--rounds must be at least 1")); }

    const std::size_t segments = (options.gib << 30) / kSegment;
    const std::size_t fileBytes = segments * kSegment;

    std::vector<std::string> warnings;
    TempRoot root;
    bool direct = false;
    if (const Status st = root.Create(options.root, direct); st.Failure()) { return Fail(st); }
    if (!direct) {
        warnings.push_back(
            "O_DIRECT unavailable: buffered path only, the device is not measured directly");
    }
    const std::string fsType = FsTypeName(root.Path());

    PrintConfig(options, root.Path(), fsType, direct);
    fmt::println("[1/6] probe         : O_DIRECT {}, filesystem {}",
                 direct ? "available" : "unavailable", fsType);

    Slots slots;
    if (const Status st = slots.Allocate(options.threads); st.Failure()) { return Fail(st); }

    /* the file takes the stream's first bytes; phase 6 continues past them,
     * so read and write content stay disjoint */
    PatternStream stream(1);
    FileHandle pattern;
    {
        const auto opened = OpenFile(root.Path() + "/pattern.bin", direct, false);
        if (!opened.HasValue()) { return Fail(opened.Error()); }
        pattern.Adopt(opened.Value());
    }
    {
        const Status st = WriteFilePatterned(pattern.Fd(), segments, stream, slots.At(0));
        if (st.Failure()) { return Fail(st); }
        if (::fsync(pattern.Fd()) != 0) {
            return Fail(
                Status::OsApiError("fsync of pattern file failed: {}", std::strerror(errno)));
        }
    }

    /* [2/6] compression: read a zeroed twin back and compare */
    double patternReadGbSecs = 0.0;
    double zeroReadGbSecs = 0.0;
    {
        FileHandle zero;
        {
            const auto opened = OpenFile(root.Path() + "/zeros.bin", direct, false);
            if (!opened.HasValue()) { return Fail(opened.Error()); }
            zero.Adopt(opened.Value());
        }
        {
            /* the sequential writer sources any slot, so all must be zeros */
            for (std::size_t t = 0; t < slots.Count(); ++t) {
                std::memset(slots.At(t), 0, kSegment);
            }
            const auto written = WriteFileSequential(zero.Fd(), segments, slots);
            if (!written.HasValue()) { return Fail(written.Error()); }
            if (::fsync(zero.Fd()) != 0) {
                return Fail(
                    Status::OsApiError("fsync of zero file failed: {}", std::strerror(errno)));
            }
        }
        const auto patternSeconds =
            ReadFileThreaded(pattern.Fd(), segments, options.threads, slots);
        if (!patternSeconds.HasValue()) { return Fail(patternSeconds.Error()); }
        const auto zeroSeconds = ReadFileThreaded(zero.Fd(), segments, options.threads, slots);
        if (!zeroSeconds.HasValue()) { return Fail(zeroSeconds.Error()); }
        patternReadGbSecs = GbSecs(fileBytes, patternSeconds.Value());
        zeroReadGbSecs = GbSecs(fileBytes, zeroSeconds.Value());
        zero.Reset();
        ::unlink((root.Path() + "/zeros.bin").c_str());
    }
    const double ratio = patternReadGbSecs > 0.0 ? zeroReadGbSecs / patternReadGbSecs : 0.0;
    const bool compressed = direct && ratio >= kCompressionRatio;
    if (compressed) {
        warnings.push_back(fmt::format(
            "compression detected: zero reads run {:.1f}x faster than pattern reads; "
            "zero-based references (dd of /dev/zero) report that fast path, not the device",
            ratio));
    }
    fmt::println(
        "[2/6] compression   : pattern {:.2f} GB/s, zeros {:.2f} GB/s, ratio {:.1f}x -- {}",
        patternReadGbSecs, zeroReadGbSecs, ratio,
        direct ? (compressed ? "DETECTED" : "not detected") : "not assessed (buffered)");

    /* [3/6] read ceiling: thread sweep on the pattern file */
    std::vector<std::size_t> sweep{1, std::min<std::size_t>(4, options.threads), options.threads};
    std::sort(sweep.begin(), sweep.end());
    sweep.erase(std::unique(sweep.begin(), sweep.end()), sweep.end());
    double bestReadGbSecs = 0.0;
    std::size_t bestReadThreads = 0;
    std::string sweepCells;
    for (const std::size_t t : sweep) {
        const auto seconds = ReadFileThreaded(pattern.Fd(), segments, t, slots);
        if (!seconds.HasValue()) { return Fail(seconds.Error()); }
        const double gbSecs = GbSecs(fileBytes, seconds.Value());
        sweepCells += fmt::format("{}t {:.2f}, ", t, gbSecs);
        if (gbSecs > bestReadGbSecs) {
            bestReadGbSecs = gbSecs;
            bestReadThreads = t;
        }
    }
    if (!sweepCells.empty()) { sweepCells.resize(sweepCells.size() - 2); }
    fmt::println("[3/6] read ceiling  : {} GB/s (best {:.2f} @ {}t)", sweepCells, bestReadGbSecs,
                 bestReadThreads);

    /* [4/6] ram ceiling: buffered read of the cached pattern file */
    double ramColdGbSecs = 0.0;
    double ramCachedGbSecs = 0.0;
    {
        const auto opened = OpenFile(root.Path() + "/pattern.bin", false, true);
        if (!opened.HasValue()) { return Fail(opened.Error()); }
        FileHandle buffered;
        buffered.Adopt(opened.Value());
        double bestCached = 0.0;
        for (int pass = 1; pass <= 3; ++pass) {
            const double begin = NowSec();
            for (std::size_t seg = 0; seg < segments; ++seg) {
                const Status st = ReadAt(buffered.Fd(), slots.At(0), kSegment, seg * kSegment);
                if (st.Failure()) { return Fail(st); }
            }
            const double gbSecs = GbSecs(fileBytes, NowSec() - begin);
            if (pass == 1) {
                ramColdGbSecs = gbSecs;
            } else {
                bestCached = std::max(bestCached, gbSecs);
            }
        }
        ramCachedGbSecs = bestCached;
    }
    fmt::println("[4/6] ram ceiling   : cold {:.2f}, cached {:.2f} GB/s (memcpy)", ramColdGbSecs,
                 ramCachedGbSecs);

    /* [5/6] stability: round-to-round spread and drift of the threaded read,
     * measured before any measured write so a write-recovery period cannot
     * masquerade as environment noise */
    std::vector<double> readRoundsGbSecs;
    readRoundsGbSecs.reserve(options.rounds);
    fmt::println("[5/6] stability     : {}t read rounds:", options.threads);
    for (std::size_t r = 1; r <= options.rounds; ++r) {
        const auto seconds = ReadFileThreaded(pattern.Fd(), segments, options.threads, slots);
        if (!seconds.HasValue()) { return Fail(seconds.Error()); }
        const double gbSecs = GbSecs(fileBytes, seconds.Value());
        readRoundsGbSecs.push_back(gbSecs);
        fmt::println("  round {}/{}: {:.2f} GB/s", r, options.rounds, gbSecs);
    }
    const double cvPercent = Mean(readRoundsGbSecs) > 0.0
                                 ? 100.0 * Stdev(readRoundsGbSecs) / Mean(readRoundsGbSecs)
                                 : 0.0;
    double driftFraction = 0.0;
    bool hasDrift = false;
    {
        const std::size_t half = readRoundsGbSecs.size() / 2;
        if (half >= 1 && readRoundsGbSecs.size() - half >= 1) {
            const double first = Mean(
                std::vector<double>(readRoundsGbSecs.begin(), readRoundsGbSecs.begin() + half));
            const double second =
                Mean(std::vector<double>(readRoundsGbSecs.begin() + half, readRoundsGbSecs.end()));
            if (first > 0.0) {
                driftFraction = (second - first) / first;
                hasDrift = true;
            }
        }
    }
    const bool unstable = cvPercent > kCvWarnPercent;
    const bool degrading = hasDrift && driftFraction <= -kDriftWarnFraction;
    if (unstable) {
        warnings.push_back(
            fmt::format("read spread CV {:.1f}% over {} rounds: the environment is "
                        "noisy, benchmark numbers will not compare",
                        cvPercent, options.rounds));
    }
    if (degrading) {
        warnings.push_back(fmt::format(
            "read throughput drifts {:.0f}% from first to second half: the environment is "
            "warming down, later rounds are not comparable",
            100.0 * driftFraction));
    }
    fmt::println("  CV {:.1f}%, drift {} -- {}", cvPercent,
                 hasDrift ? fmt::format("{:+.1f}%", 100.0 * driftFraction) : "n/a",
                 unstable ? "noisy" : (cvPercent > 5.0 ? "moderate" : "stable"));

    /* [6/6] write ceiling: patterned writes, single then threaded rounds */
    for (std::size_t t = 0; t < slots.Count(); ++t) { stream.Fill(slots.At(t), kSegment); }
    FileHandle writes;
    {
        const auto opened = OpenFile(root.Path() + "/writes.bin", direct, false);
        if (!opened.HasValue()) { return Fail(opened.Error()); }
        writes.Adopt(opened.Value());
    }
    double writeSingleGbSecs = 0.0;
    {
        const auto seconds = WriteFileSequential(writes.Fd(), segments, slots);
        if (!seconds.HasValue()) { return Fail(seconds.Error()); }
        writeSingleGbSecs = GbSecs(fileBytes, seconds.Value());
    }
    std::vector<double> writeRoundsGbSecs;
    writeRoundsGbSecs.reserve(options.rounds);
    fmt::println("[6/6] write ceiling : 1t {:.2f} GB/s; {}t rounds:", writeSingleGbSecs,
                 options.threads);
    for (std::size_t r = 1; r <= options.rounds; ++r) {
        const auto seconds = WriteFileThreaded(writes.Fd(), segments, options.threads, slots);
        if (!seconds.HasValue()) { return Fail(seconds.Error()); }
        const double gbSecs = GbSecs(fileBytes, seconds.Value());
        writeRoundsGbSecs.push_back(gbSecs);
        fmt::println("  round {}/{}: {:.2f} GB/s", r, options.rounds, gbSecs);
        ::fsync(writes.Fd()); /* untimed: rounds start from a settled file */
    }

    /* verdict */
    const std::string mode = direct ? "direct" : "buffered";
    const double writeAvg = Mean(writeRoundsGbSecs);
    fmt::println("");
    fmt::println(
        "compression  : {}",
        direct
            ? (compressed ? fmt::format("DETECTED -- zeros read {:.1f}x faster; dd(/dev/zero) "
                                        "references are NOT device speed",
                                        ratio)
                          : fmt::format("not detected (zero read {:.1f}x of pattern read)", ratio))
            : std::string("not assessed (buffered mode)"));
    fmt::println("read ceiling : {:.2f} GB/s @ {}t ({}, incompressible)", bestReadGbSecs,
                 bestReadThreads, mode);
    fmt::println("write ceiling: {:.2f} GB/s ({}, incompressible, 1t {:.2f})", writeAvg, mode,
                 writeSingleGbSecs);
    fmt::println("ram ceiling  : {:.2f} GB/s (buffered, cached)", ramCachedGbSecs);
    fmt::println("stability    : CV {:.1f}%, drift {}", cvPercent,
                 hasDrift ? fmt::format("{:+.1f}%", 100.0 * driftFraction) : "n/a");
    for (const std::string& warning : warnings) { fmt::println("warning      : {}", warning); }
    fmt::println(
        "verdict      : environment usable; expect at most ~{:.1f} GB/s reads and ~{:.1f} GB/s "
        "writes from this storage",
        bestReadGbSecs, writeAvg);
    fmt::println("result       : {}",
                 warnings.empty() ? "clean" : fmt::format("warnings ({})", warnings.size()));
    return warnings.empty() ? 0 : 1;
}

}  // namespace

int main(int argc, char const* argv[])
{
    try {
        return Run(argc, argv);
    } catch (const std::bad_alloc&) {
        fmt::println(stderr, "bench_env_io: out of memory");
        return 2;
    } catch (const std::exception& error) {
        fmt::println(stderr, "bench_env_io: {}", error.what());
        return 2;
    }
}
