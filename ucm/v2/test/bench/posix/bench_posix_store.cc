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
 * PosixStore interface benchmark: drives both planes of one shared POSIX
 * storage through their paces and reports per-phase timings.
 *
 * Topology: one scheduler-role instance carries the metadata plane
 * (Lookup, LookupOnPrefix, LookupOnReverse, Touch, PrepareDump,
 * FinishDump) and one worker-role instance the data plane (PrepareLoad,
 * FinishLoad, Load, Dump, GetFinished, Wait) over the same fresh root,
 * the two cooperating only through the storage itself.
 *
 * Phases: every measured round decomposes into named phases -- prepare,
 * submit, complete, finish, conclude, drain, verify -- each timed on
 * its own, so the summaries attribute the round time to the interface
 * that spent it.
 *
 * Scenarios: dump writes never-seen blocks every round, roundtrip walks
 * the full offload-then-reload arc over fresh blocks, load reads the
 * resident set back verifying a sample, and lookup, prefix and reverse
 * probe one --hit-ratio mix while touch refreshes the resident set's
 * hotness. Both growth scenarios echo their byte growth up front.
 *
 * The bench owns its storage root: a fresh throwaway directory under
 * --root or the first O_DIRECT-capable candidate of /var/tmp, $TMPDIR
 * and ., removed at teardown.
 *
 * Config-mirroring options are optional: an unnamed key never enters
 * the store's dictionary, so the store's own defaults govern what the
 * bench measures and this file cannot drift behind them (see Options).
 *
 * Read the absolute figures from a Release build: -O0 both lowers and
 * distorts them. The metrics plane is silenced by interposition (see
 * the Report definition below the includes).
 */

#include <algorithm>
#include <array>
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
#include <fmt/ranges.h>
#include <limits>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "file/io/io_engine_registry.h"
#include "posix_config.h"
#include "posix_layout.h"
#include "posix_store.h"
#include "status/status.h"
#include "type/block.h"
#include "type/dict.h"

namespace {

using UC::BlockId;
using UC::BlockPayload;
using UC::Dict;
using UC::Expected;
using UC::Status;
using UC::Store::JobDescriptor;
using UC::Store::PosixConfig;
using UC::Store::PosixLayout;
using UC::Store::PosixStore;

/** @brief The reactor's direct-IO alignment contract: payload addresses,
 *         offsets and sizes -- and so the block size and the arena's
 *         slices -- must sit on 512-byte boundaries. */
constexpr std::size_t kDirectAlignment = 512;
/** @brief Size of the O_DIRECT write that probes a candidate root. */
constexpr std::size_t kProbeBlock = 4096;
/** @brief Blocks sampled by the load scenario's verify phase. */
constexpr std::size_t kVerifySamples = 8;
/** @brief Deadline of every drain the bench waits out. */
constexpr std::chrono::seconds kDrainTimeout{120};
constexpr auto kDrainPollSleep = std::chrono::milliseconds(1);
constexpr auto kCompletionPollSleep = std::chrono::microseconds(200);
/** @brief Seed base of the never-written keys the miss mix probes. */
constexpr std::uint64_t kMissSeedBase = 0xDEAD000000000000ULL;

/** @brief The measured scenarios, in canonical execution order. */
enum class Scenario {
    Dump,
    Load,
    Lookup,
    Prefix,
    Reverse,
    Touch,
    Roundtrip,

    /** sentinel: the number of scenarios, not a scenario itself */
    Count
};

constexpr std::size_t kScenarioCount = static_cast<std::size_t>(Scenario::Count);

constexpr std::array<std::string_view, kScenarioCount> kScenarioNames{
    "dump", "load", "lookup", "prefix", "reverse", "touch", "roundtrip"};

/** @brief Reverse of the canonical names; "all" is handled by the list parser. */
Expected<Scenario> ScenarioFromName(std::string_view name)
{
    for (std::size_t i = 0; i < kScenarioCount; ++i) {
        if (name == kScenarioNames[i]) { return static_cast<Scenario>(i); }
    }
    return Status::InvalidParam("unknown scenario '{}' (valid: {} or all)", name,
                                fmt::join(kScenarioNames, ", "));
}

/** @brief Command line state of the bench, one field per option. The
 *         posix-config mirrors are optionals: a key rides into the
 *         store's dictionary only when the option named it, so the
 *         store's own defaults govern the rest and this file never
 *         pins a stale copy of them. The workload fields keep
 *         bench-local defaults, cited in the --help text. */
struct Options {
    std::string root{};     /* empty takes the first capable candidate */
    std::string ioEngine{}; /* empty takes this build's default engine */
    std::optional<std::size_t> ioDepth{};
    std::optional<bool> direct{};
    std::optional<std::size_t> chunkMb{};
    std::optional<std::uint32_t> shardBytes{};
    std::optional<bool> suffixMode{};
    std::size_t blockSize{4UL << 20};
    std::size_t blocks{256};
    std::size_t batch{16};
    std::size_t freshBlocks{64};
    std::size_t warmup{2};
    std::size_t rounds{10};
    std::optional<std::size_t> openThreads{};
    std::optional<std::size_t> lookupThreads{};
    std::optional<std::size_t> refreshThreads{};
    std::optional<std::size_t> finalizeThreads{};
    unsigned hitRatio{100}; /* leading percentage of a query that hits */
    bool pollCompletion{false};
    std::vector<Scenario> scenarios{}; /* canonical order by default */
    bool help{false};
};

/** @brief Parses one decimal unsigned integer, consuming the whole text. */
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
 * @brief Parses one byte count with an optional binary unit suffix --
 *        k/K, m/M or g/G, each optionally followed by b/B -- so 512, 4k,
 *        64KB, 1M and 2G all parse; zero rejects.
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
    if (!number.HasValue()) { return Status::InvalidParam("byte count '{}' has no number", text); }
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
            return Status::InvalidParam("byte count '{}' carries an unknown unit", text);
        }
        suffix.remove_prefix(1);
        if (!suffix.empty() && (suffix.front() == 'b' || suffix.front() == 'B')) {
            suffix.remove_prefix(1);
        }
        if (!suffix.empty()) {
            return Status::InvalidParam("byte count '{}' carries trailing characters", text);
        }
    }
    const std::size_t sizeMax = std::numeric_limits<std::size_t>::max();
    if (number.Value() > (sizeMax >> unitShift)) {
        return Status::InvalidParam("byte count '{}' overflows size_t", text);
    }
    const std::size_t size = number.Value() << unitShift;
    if (size == 0) { return Status::InvalidParam("byte count '{}' is zero", text); }
    return size;
}

/** @brief Parses one positive count, rejecting with the option's name. */
Expected<std::size_t> ParseCount(std::string_view text, std::string_view option)
{
    const auto parsed = ParseUnsigned(text);
    if (!parsed.HasValue()) {
        return Status::InvalidParam("{}: {}", option, parsed.Error().ToString());
    }
    if (parsed.Value() == 0) { return Status::InvalidParam("{} must be at least 1", option); }
    return parsed;
}

/** @brief Parses one workforce width: 1..64, the config's own range. */
Expected<std::size_t> ParseThreads(std::string_view text, std::string_view option)
{
    const auto parsed = ParseCount(text, option);
    if (!parsed.HasValue()) { return parsed.Error(); }
    if (parsed.Value() > 64) { return Status::InvalidParam("{} must be at most 64", option); }
    return parsed;
}

/** @brief Parses one leading-hit percentage: 0..100. */
Expected<unsigned> ParseHitRatio(std::string_view text)
{
    const auto parsed = ParseUnsigned(text);
    if (!parsed.HasValue()) {
        return Status::InvalidParam("--hit-ratio: {}", parsed.Error().ToString());
    }
    if (parsed.Value() > 100) {
        return Status::InvalidParam("--hit-ratio must be 0..100, got {}", parsed.Value());
    }
    return static_cast<unsigned>(parsed.Value());
}

/** @brief Parses the comma-separated scenario list; "all" expands to the
 *        canonical order, blank entries reject.
 */
Expected<std::vector<Scenario>> ParseScenarios(std::string_view text)
{
    std::vector<Scenario> selected;
    bool all = false;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::size_t end = comma == std::string_view::npos ? text.size() : comma;
        std::string_view entry = text.substr(start, end - start);
        while (!entry.empty() && entry.front() == ' ') { entry.remove_prefix(1); }
        while (!entry.empty() && entry.back() == ' ') { entry.remove_suffix(1); }
        if (entry.empty()) { return Status::InvalidParam("--bench carries a blank scenario name"); }
        if (entry == "all") {
            all = true;
        } else {
            const auto scenario = ScenarioFromName(entry);
            if (!scenario.HasValue()) { return scenario.Error(); }
            selected.push_back(scenario.Value());
        }
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    if (all) {
        selected.clear();
        for (std::size_t i = 0; i < kScenarioCount; ++i) {
            selected.push_back(static_cast<Scenario>(i));
        }
        return selected;
    }
    if (selected.empty()) {
        return Status::InvalidParam("--bench must name at least one scenario");
    }
    return selected;
}

/** @brief Prints the usage. The bench-local defaults cited live in
 *         Options and must stay in sync with this text. */
void PrintHelp(std::string_view program)
{
    fmt::println("PosixStore interface benchmark (metadata + data planes over one shared root).");
    fmt::println("");
    fmt::println("Usage: {} [options]", program);
    fmt::println("");
    fmt::println("Options:");
    fmt::println("  --root <dir>           storage root: must exist and support O_DIRECT writes");
    fmt::println("                         (default: first capable of /var/tmp, $TMPDIR, .)");
    fmt::println("  --io-engine <name>     io engine name: psync | aio (default: build default)");
    fmt::println("  --io-depth <n>         posix_io_depth, the engine's IO depth");
    fmt::println("                         (default: the posix config's own)");
    fmt::println("  --direct <on|off>      O_DIRECT payload IO (default: the posix config's own)");
    fmt::println(
        "  --chunk-mb <n>         posix_io_chunk_mb payload cut budget; 0 keeps payloads whole");
    fmt::println("                         (default: the posix config's own)");
    fmt::println(
        "  --shard-bytes <n>      leading hex chars of the file name as the shard directory,");
    fmt::println("                         1..4 (default: the posix config's own)");
    fmt::println("  --suffix-mode <on|off> co-locate active files behind a \".tmp\" name suffix");
    fmt::println("                         (default: the posix config's own)");
    fmt::println(
        "  --block-size <size>    fixed block size with k/m/g suffixes, a multiple of 512");
    fmt::println("                         (default: 4M)");
    fmt::println(
        "  --blocks <n>           blocks every dump round writes, and size of the resident set");
    fmt::println("                         load and the metadata scenarios reuse (default: 256)");
    fmt::println("  --batch <n>            blocks per dump/load job (default: 16)");
    fmt::println(
        "  --fresh-blocks <n>     new blocks per roundtrip round, at most --blocks (default: 64);");
    fmt::println(
        "                         the roundtrip scenario grows the store by fresh-blocks x");
    fmt::println("                         (warmup + rounds) x block-size bytes");
    fmt::println("  --warmup <n>           warmup rounds per scenario (default: 2)");
    fmt::println("  --rounds <n>           measured rounds per scenario (default: 10)");
    fmt::println(
        "  --open-threads <n>     open workforce lanes, 1..64 (default: the posix config's own)");
    fmt::println(
        "  --lookup-threads <n>   probe workforce lanes, 1..64 (default: the posix config's own)");
    fmt::println(
        "  --refresh-threads <n>  hotness refresh workforce lanes, 1..64 (default: the posix "
        "config's own)");
    fmt::println("  --finalize-threads <n> dump conclusion workforce lanes, 1..64");
    fmt::println("                         (default: the posix config's own)");
    fmt::println("  --hit-ratio <pct>      leading percentage of a lookup query that hits, 0..100");
    fmt::println("                         (default: 100); the rest of the query probes keys that");
    fmt::println("                         were never written");
    fmt::println(
        "  --completion <mode>    job completion mode: wait | poll (default: wait); poll consumes");
    fmt::println("                         completions through GetFinished instead of Wait");
    fmt::println("  --bench <list>         comma-separated scenarios, or all (default: all):");
    fmt::println("                         dump, load, lookup, prefix, reverse, touch, roundtrip");
    fmt::println("  --help                 print this help");
}

/**
 * @brief Parses the command line; every reject names the offending
 *        option, and --help prints the syntax instead of running.
 */
Expected<Options> ParseOptions(int argc, char const* const argv[])
{
    Options options;
    for (std::size_t i = 0; i < kScenarioCount; ++i) {
        options.scenarios.push_back(static_cast<Scenario>(i));
    }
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
        } else if (arg == "--io-engine") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            options.ioEngine.assign(value.Value());
        } else if (arg == "--io-depth") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--io-depth");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.ioDepth = parsed.Value();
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
        } else if (arg == "--chunk-mb") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseUnsigned(value.Value());
            if (!parsed.HasValue()) {
                return Status::InvalidParam("--chunk-mb: {}", parsed.Error().ToString());
            }
            if (parsed.Value() > 64) {
                return Status::InvalidParam("--chunk-mb must be at most 64, got {}",
                                            parsed.Value());
            }
            options.chunkMb = parsed.Value();
        } else if (arg == "--shard-bytes") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--shard-bytes");
            if (!parsed.HasValue()) { return parsed.Error(); }
            if (parsed.Value() > 4) {
                return Status::InvalidParam("--shard-bytes must be 1..4, got {}", parsed.Value());
            }
            options.shardBytes = static_cast<std::uint32_t>(parsed.Value());
        } else if (arg == "--suffix-mode") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            if (value.Value() == "on") {
                options.suffixMode = true;
            } else if (value.Value() == "off") {
                options.suffixMode = false;
            } else {
                return Status::InvalidParam("unknown --suffix-mode mode '{}' (valid: on, off)",
                                            value.Value());
            }
        } else if (arg == "--block-size") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseIoSize(value.Value());
            if (!parsed.HasValue()) {
                return Status::InvalidParam("--block-size: {}", parsed.Error().ToString());
            }
            options.blockSize = parsed.Value();
        } else if (arg == "--blocks") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--blocks");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.blocks = parsed.Value();
        } else if (arg == "--batch") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--batch");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.batch = parsed.Value();
        } else if (arg == "--fresh-blocks") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseCount(value.Value(), "--fresh-blocks");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.freshBlocks = parsed.Value();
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
        } else if (arg == "--open-threads") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseThreads(value.Value(), "--open-threads");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.openThreads = parsed.Value();
        } else if (arg == "--lookup-threads") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseThreads(value.Value(), "--lookup-threads");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.lookupThreads = parsed.Value();
        } else if (arg == "--refresh-threads") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseThreads(value.Value(), "--refresh-threads");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.refreshThreads = parsed.Value();
        } else if (arg == "--finalize-threads") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseThreads(value.Value(), "--finalize-threads");
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.finalizeThreads = parsed.Value();
        } else if (arg == "--hit-ratio") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseHitRatio(value.Value());
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.hitRatio = parsed.Value();
        } else if (arg == "--completion") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            if (value.Value() == "wait") {
                options.pollCompletion = false;
            } else if (value.Value() == "poll") {
                options.pollCompletion = true;
            } else {
                return Status::InvalidParam("unknown --completion mode '{}' (valid: wait, poll)",
                                            value.Value());
            }
        } else if (arg == "--bench") {
            const auto value = takeValue();
            if (!value.HasValue()) { return value.Error(); }
            const auto parsed = ParseScenarios(value.Value());
            if (!parsed.HasValue()) { return parsed.Error(); }
            options.scenarios = std::move(parsed.Value());
        } else {
            return Status::InvalidParam("unknown option '{}' (try --help)", arg);
        }
    }
    return options;
}

/** @brief Whether the given scenario runs. */
bool Selected(const Options& options, Scenario scenario)
{
    return std::find(options.scenarios.begin(), options.scenarios.end(), scenario) !=
           options.scenarios.end();
}

/** @brief Address-independent round layout derived from the options. */
struct Layout {
    std::size_t arenaBytes{0};       /* host payload arena, blocks x block size */
    std::size_t roundBytes{0};       /* bytes a dump or load round moves */
    std::size_t dumpGrowthBytes{0};  /* store growth of the whole dump scenario */
    std::size_t freshBytes{0};       /* bytes a roundtrip round moves */
    std::size_t freshGrowthBytes{0}; /* store growth of the whole roundtrip scenario */
    std::size_t jobsPerRound{0};     /* dump/load jobs per round */
    std::size_t hitCount{0};         /* hits of one lookup query */
    std::size_t missCount{0};        /* misses of one lookup query */
};

/**
 * @brief Validates the workload shape the options ask for and derives
 *        the byte counts the reports cite.
 */
Expected<Layout> ComputeLayout(const Options& options)
{
    if (options.blockSize % kDirectAlignment != 0) {
        return Status::InvalidParam(
            "--block-size {} is not a multiple of {}; the reactor keeps the direct path for "
            "aligned payloads alone, and a bench must not measure a fallback it did not ask for",
            options.blockSize, kDirectAlignment);
    }
    const std::size_t sizeMax = std::numeric_limits<std::size_t>::max();
    Layout layout;
    if (options.blocks > sizeMax / options.blockSize) {
        return Status::InvalidParam("{} blocks x {} bytes overflows size_t", options.blocks,
                                    options.blockSize);
    }
    layout.arenaBytes = options.blocks * options.blockSize;
    layout.roundBytes = layout.arenaBytes;
    const std::size_t settleRounds = options.warmup + options.rounds;
    /* dump writes never-seen blocks every round, so its rounds add up
     * on the store; rounds is at least one, so no division by zero */
    if (Selected(options, Scenario::Dump)) {
        if (layout.roundBytes > sizeMax / settleRounds) {
            return Status::InvalidParam("the dump store growth overflows size_t");
        }
        layout.dumpGrowthBytes = layout.roundBytes * settleRounds;
    }
    /* the roundtrip plan alone rides the arena's first fresh-blocks
     * slices, so the collision constraint binds it alone */
    if (Selected(options, Scenario::Roundtrip)) {
        if (options.freshBlocks > options.blocks) {
            return Status::InvalidParam(
                "--fresh-blocks {} exceeds --blocks {}; the roundtrip payloads would collide in "
                "the arena",
                options.freshBlocks, options.blocks);
        }
        if (options.freshBlocks > sizeMax / options.blockSize) {
            return Status::InvalidParam("--fresh-blocks x {} bytes overflows size_t",
                                        options.blockSize);
        }
        layout.freshBytes = options.freshBlocks * options.blockSize;
        if (layout.freshBytes > sizeMax / settleRounds) {
            return Status::InvalidParam("the roundtrip store growth overflows size_t");
        }
        layout.freshGrowthBytes = layout.freshBytes * settleRounds;
    }
    layout.jobsPerRound = (options.blocks + options.batch - 1) / options.batch;
    layout.hitCount = options.blocks * options.hitRatio / 100;
    layout.missCount = options.blocks - layout.hitCount;
    return layout;
}

/** @brief Content-addressed key of a seed: the store's own mixing shape,
 *         distinct seeds yield distinct keys. */
BlockId KeyOf(std::uint64_t seed)
{
    const std::uint64_t low = seed * 0x9e3779b97f4a7c15ULL + 0x123456789abcdefULL;
    const std::uint64_t high = ~low * 0xff51afd7ed558ccdULL;
    BlockId blockId;
    std::memcpy(blockId.bytes.data(), &low, sizeof(low));
    std::memcpy(blockId.bytes.data() + sizeof(low), &high, sizeof(high));
    return blockId;
}

/** @brief Seed of the resident working set's i-th block; the fresh and
 *         miss keys live in disjoint seed ranges. */
constexpr std::uint64_t ResidentSeed(std::size_t index) { return index + 1; }

/** @brief Fills a payload slice with the deterministic content of one
 *         seed; block sizes are multiples of 8, so no tail is left. */
void FillPattern(std::byte* data, std::size_t size, std::uint64_t seed)
{
    std::uint64_t state = seed * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
    for (std::size_t off = 0; off + sizeof(state) <= size; off += sizeof(state)) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        std::memcpy(data + off, &state, sizeof(state));
    }
}

/** @brief Whether the directory takes a 4 KiB O_DIRECT write: the
 *        capability is measured, not assumed -- tmpfs gained O_DIRECT
 *         only in recent kernels, overlayfs depends on its upper layer,
 *         CI containers differ. */
bool DirectCapable(const std::string& directory)
{
    if (directory.empty()) { return false; }
    std::string pattern = directory + "/bench_posix_probe_XXXXXX";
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
 *        direct-IO-capable base, removed recursively at teardown. A
 *        requested base that cannot take direct IO is fatal: a bench
 *        must not measure a root it did not ask for.
 */
class TempRoot {
public:
    TempRoot() = default;
    TempRoot(const TempRoot&) = delete;
    TempRoot& operator=(const TempRoot&) = delete;
    ~TempRoot() { RemoveTree(path_); }

    /**
     * @brief Creates the root directory.
     *
     * @return Ok on success; InvalidParam when a requested root is not
     *         direct-IO capable; OsApiError when no default candidate
     *         qualifies or mkdtemp fails.
     */
    Status Create(const std::string& requested)
    {
        std::string base;
        if (!requested.empty()) {
            if (!DirectCapable(requested)) {
                return Status::InvalidParam(
                    "root '{}' does not take O_DIRECT writes, which the posix backend requires",
                    requested);
            }
            base = requested;
        } else {
            const char* const tmpdir = ::getenv("TMPDIR");
            const std::vector<std::string> candidates{"/var/tmp", tmpdir != nullptr ? tmpdir : "",
                                                      "."};
            for (const std::string& candidate : candidates) {
                if (!candidate.empty() && DirectCapable(candidate)) {
                    base = candidate;
                    break;
                }
            }
            if (base.empty()) {
                return Status::OsApiError(
                    "no O_DIRECT-capable directory among /var/tmp, $TMPDIR and .; pass --root");
            }
        }
        std::string pattern = base + "/bench_posix_store_XXXXXX";
        std::vector<char> buffer(pattern.begin(), pattern.end());
        buffer.push_back('\0');
        char* const created = ::mkdtemp(buffer.data());
        if (created == nullptr) {
            return Status::OsApiError("mkdtemp under {} failed: {}", base, std::strerror(errno));
        }
        path_ = created;
        return Status::Ok();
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
 * @brief The host payload arena: one 512-aligned allocation, fully
 *        touched at allocation so the measured rounds never fault.
 *        Block i of every plan rides its i-th slice.
 */
class Arena {
public:
    Arena() = default;
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    ~Arena() { Release(); }

    Status Allocate(std::size_t bytes)
    {
        Release();
        void* base = nullptr;
        if (::posix_memalign(&base, kDirectAlignment, bytes) != 0) {
            return Status::OutOfMemory("allocating {} aligned bytes failed", bytes);
        }
        std::memset(base, 0, bytes);
        base_ = static_cast<std::byte*>(base);
        return Status::Ok();
    }

    void Release() noexcept
    {
        ::free(base_);
        base_ = nullptr;
    }

    std::byte* Base() const noexcept { return base_; }

private:
    std::byte* base_{nullptr};
};

/** @brief One timed phase of a round: its name, the bytes it moved (zero
 *         for pure interface work), the blocks it covered and the
 *         seconds it spent. */
struct Phase {
    std::string_view name;
    std::size_t bytes{0};
    std::size_t count{0};
    double seconds{0.0};
};

/** @brief One measured round: its phases, in call order, and their sum
 *         as the round's total; all rounds of a scenario share the same
 *         phase layout, so the summary aggregates them by index. */
struct RoundLog {
    std::vector<Phase> phases;
    double total{0.0};
};

/**
 * @brief Accumulates one round's phases: Begin starts a phase's timer,
 *        End closes it, Take hands the finished log over. A failed round
 *         is abandoned mid-phase -- the discarded log needs no closure.
 */
class PhaseClock {
public:
    void Begin(std::string_view name, std::size_t bytes, std::size_t count)
    {
        phases_.push_back(Phase{name, bytes, count, 0.0});
        start_ = std::chrono::steady_clock::now();
    }

    void End()
    {
        phases_.back().seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    }

    RoundLog Take()
    {
        RoundLog log;
        log.phases = std::move(phases_);
        for (const Phase& phase : log.phases) { log.total += phase.seconds; }
        return log;
    }

private:
    std::vector<Phase> phases_;
    std::chrono::steady_clock::time_point start_{};
};

/** @brief us, ms or s, picked by the magnitude -- phases span three
 *         orders of magnitude here. */
std::string FormatSeconds(double seconds)
{
    if (seconds < 1e-4) { return fmt::format("{:.2f} us", seconds * 1e6); }
    if (seconds < 1.0) { return fmt::format("{:.3f} ms", seconds * 1000.0); }
    return fmt::format("{:.3f} s", seconds);
}

/** @brief GB/s -- 10^9 bytes per second. */
std::string FormatByteRate(double bytesPerSecond)
{
    return fmt::format("{:.2f} GB/s", bytesPerSecond / 1e9);
}

/** @brief blocks/s with a magnitude-picked SI prefix. */
std::string FormatBlockRate(double blocksPerSecond)
{
    if (blocksPerSecond >= 1e6) { return fmt::format("{:.2f} M blocks/s", blocksPerSecond / 1e6); }
    if (blocksPerSecond >= 1e3) { return fmt::format("{:.2f} K blocks/s", blocksPerSecond / 1e3); }
    return fmt::format("{:.2f} blocks/s", blocksPerSecond);
}

double BytesToGiB(std::size_t bytes)
{
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

/** @brief The throughput column of a phase: a byte rate for the phases
 *         that moved payload, a block rate for the ones that covered
 *         blocks, a dash for nothing. */
std::string PhaseThroughput(std::size_t bytes, std::size_t count, double seconds)
{
    if (seconds <= 0.0) { return "-"; }
    if (bytes > 0) { return FormatByteRate(static_cast<double>(bytes) / seconds); }
    if (count > 0) { return FormatBlockRate(static_cast<double>(count) / seconds); }
    return "-";
}

/** @brief The one headline figure of a round. */
std::string RoundHeadline(double seconds, std::size_t roundBytes, std::size_t roundBlocks)
{
    if (roundBytes > 0) { return FormatByteRate(static_cast<double>(roundBytes) / seconds); }
    return FormatBlockRate(static_cast<double>(roundBlocks) / seconds);
}

/**
 * @brief The bench itself: the two store instances, the payload arena
 *        and every scenario's round. The store's threading contract is
 *        honoured by shape: data-plane calls run on this thread alone,
 *        metadata-plane calls never overlap one.
 */
class Bench {
public:
    Bench(const Options& options, std::string root, Arena& arena, std::byte* scratch)
        : opt_(options), root_(std::move(root)), arena_(arena), scratch_(scratch)
    {
    }

    /** @brief The configuration the stores actually resolved, their own
     *         defaults included. */
    const PosixConfig& Config() const { return config_; }

    /** @brief Configures both instances and derives the key plans. */
    Status Setup()
    {
        /* Required topology: no config defaults exist for these keys,
         * they define the bench's shape itself. */
        Dict common;
        common.Set("unique_id", "bench-posix-store");
        common.Set("worker_number", std::int64_t{1});
        common.Set("device_id", std::int64_t{0});
        common.Set("worker_index", std::int64_t{0});
        common.Set("block_size", static_cast<std::int64_t>(opt_.blockSize));
        common.Set("storage_backends", std::vector<std::string>{root_});
        /* The tunables ride in only when the command line named them:
         * an absent key leaves the store's own default in charge. */
        if (!opt_.ioEngine.empty()) { common.Set("posix_io_engine", opt_.ioEngine); }
        if (opt_.ioDepth) {
            common.Set("posix_io_depth", static_cast<std::int64_t>(*opt_.ioDepth));
        }
        if (opt_.direct) { common.Set("io_direct", *opt_.direct); }
        if (opt_.chunkMb) {
            common.Set("posix_io_chunk_mb", static_cast<std::int64_t>(*opt_.chunkMb));
        }
        if (opt_.shardBytes) {
            common.Set("data_dir_shard_bytes", static_cast<std::int64_t>(*opt_.shardBytes));
        }
        if (opt_.suffixMode) { common.Set("posix_suffix_mode", *opt_.suffixMode); }
        if (opt_.openThreads) {
            common.Set("posix_open_concurrency", static_cast<std::int64_t>(*opt_.openThreads));
        }
        if (opt_.lookupThreads) {
            common.Set("posix_lookup_concurrency", static_cast<std::int64_t>(*opt_.lookupThreads));
        }
        if (opt_.refreshThreads) {
            common.Set("posix_refresh_concurrency",
                       static_cast<std::int64_t>(*opt_.refreshThreads));
        }
        if (opt_.finalizeThreads) {
            common.Set("posix_commit_concurrency",
                       static_cast<std::int64_t>(*opt_.finalizeThreads));
        }

        Dict workerConfig = common;
        workerConfig.Set("llm_role", "worker");
        Dict schedulerConfig = common;
        schedulerConfig.Set("llm_role", "scheduler");

        /* Resolve the effective configuration through the same public
         * reader the store runs, so the twin and the report echo what
         * the stores actually took. From's fail-fast read round ends
         * with Result() taking any error away, so workerConfig still
         * reaches the store clean. */
        const auto resolved = PosixConfig::From(workerConfig);
        if (!resolved.HasValue()) { return resolved.Error(); }
        config_ = resolved.Value();

        Status st = worker_.Setup(workerConfig);
        if (st.Failure()) { return st; }
        st = scheduler_.Setup(schedulerConfig);
        if (st.Failure()) { return st; }
        /* the bench's own layout twin: the touch scenario needs the
         * stable paths the store never publishes, so it must follow
         * the resolved geometry, option or no option */
        const PosixLayout layout{"posix-bench", {root_}, config_.shardBytes, config_.suffixMode};

        resident_.reserve(opt_.blocks);
        for (std::size_t i = 0; i < opt_.blocks; ++i) {
            resident_.push_back(KeyOf(ResidentSeed(i)));
        }
        hitCount_ = opt_.blocks * opt_.hitRatio / 100;
        query_.reserve(opt_.blocks);
        for (std::size_t i = 0; i < hitCount_; ++i) { query_.push_back(resident_[i]); }
        for (std::size_t i = 0; i < opt_.blocks - hitCount_; ++i) {
            query_.push_back(KeyOf(kMissSeedBase + i));
        }
        roundBytes_ = opt_.blocks * opt_.blockSize;
        nextFreshSeed_ = opt_.blocks + 1;
        jobTemplates_ = MakeJobs(resident_);
        touchPaths_.reserve(opt_.blocks);
        for (const BlockId& key : resident_) {
            touchPaths_.push_back(layout.GetBlockPath(key, false));
        }
        return Status::Ok();
    }

    /**
     * @brief Writes the resident working set through both planes and
     *        waits out its conclusion: the setup the load, lookup,
     *        prefix, reverse and touch scenarios measure against.
     */
    Status Fill()
    {
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < opt_.blocks; ++i) {
            FillPattern(SliceOf(i), opt_.blockSize, ResidentSeed(i));
        }
        arenaDirty_ = false;
        auto mask = scheduler_.PrepareDump(resident_);
        if (!mask) { return mask.Error(); }
        if (mask.Value().size() != resident_.size()) {
            return Status::General("bench: the dump mask does not cover the resident set");
        }
        std::vector<std::size_t> ids;
        Status st = SubmitJobs(true, jobTemplates_, ids);
        if (st.Failure()) { return st; }
        st = CompleteJobs(ids);
        if (st.Failure()) { return st; }
        scheduler_.FinishDump(resident_, true);
        st = DrainLookup(resident_);
        if (st.Failure()) { return st; }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        fmt::println("fill: {} blocks ({} bytes, {:.2f} GiB) written and stable in {}", opt_.blocks,
                     roundBytes_, BytesToGiB(roundBytes_), FormatSeconds(seconds));
        return Status::Ok();
    }

    /** @brief Restores the arena's resident content after a dump or
     *         roundtrip round rode its slices with fresh content;
     *         untimed scaffolding. */
    void RefillArena()
    {
        if (!arenaDirty_) { return; }
        for (std::size_t i = 0; i < opt_.blocks; ++i) {
            FillPattern(SliceOf(i), opt_.blockSize, ResidentSeed(i));
        }
        arenaDirty_ = false;
    }

    /**
     * @brief One dump round over never-seen keys: offloading is one-way
     *         in the store's usage, so every round writes new content,
     *         and the conclude phase waits the fire-and-forget rename
     *         out so one round never rides on another's conclusion.
     */
    Expected<RoundLog> DumpRound()
    {
        /* Untimed scaffolding: this round's keys and the arena slices
         * carrying their content. */
        std::vector<BlockId> keys;
        keys.reserve(opt_.blocks);
        for (std::size_t i = 0; i < opt_.blocks; ++i) {
            const std::uint64_t seed = nextFreshSeed_++;
            keys.push_back(KeyOf(seed));
            FillPattern(SliceOf(i), opt_.blockSize, seed);
        }
        arenaDirty_ = true;
        const std::vector<JobDescriptor> jobs = MakeJobs(keys);

        PhaseClock clock;
        clock.Begin("prepare", 0, opt_.blocks);
        auto mask = scheduler_.PrepareDump(keys);
        clock.End();
        if (!mask) { return mask.Error(); }

        clock.Begin("submit", 0, opt_.blocks);
        std::vector<std::size_t> ids;
        Status st = SubmitJobs(true, jobs, ids);
        clock.End();
        if (st.Failure()) { return st; }

        clock.Begin("complete", roundBytes_, opt_.blocks);
        st = CompleteJobs(ids);
        clock.End();
        if (st.Failure()) { return st; }

        clock.Begin("finish", 0, opt_.blocks);
        scheduler_.FinishDump(keys, true);
        clock.End();

        clock.Begin("conclude", roundBytes_, opt_.blocks);
        st = DrainLookup(keys);
        clock.End();
        if (st.Failure()) { return st; }

        return clock.Take();
    }

    /**
     * @brief One load round: the worker reads the resident set back and
     *         a sample of the slices is verified against their content.
     */
    Expected<RoundLog> LoadRound()
    {
        PhaseClock clock;
        clock.Begin("prepare", 0, opt_.blocks);
        Status st = worker_.PrepareLoad(resident_);
        clock.End();
        if (st.Failure()) { return st; }

        clock.Begin("submit", 0, opt_.blocks);
        std::vector<std::size_t> ids;
        st = SubmitJobs(false, jobTemplates_, ids);
        clock.End();
        if (st.Failure()) { return st; }

        clock.Begin("complete", roundBytes_, opt_.blocks);
        st = CompleteJobs(ids);
        clock.End();
        if (st.Failure()) { return st; }

        clock.Begin("finish", 0, opt_.blocks);
        worker_.FinishLoad(resident_, true);
        clock.End();

        const std::size_t samples = std::min(opt_.blocks, kVerifySamples);
        clock.Begin("verify", samples * opt_.blockSize, samples);
        st = VerifySamples();
        clock.End();
        if (st.Failure()) { return st; }

        return clock.Take();
    }

    /**
     * @brief One metadata-plane query round: Lookup, LookupOnPrefix or
     *         LookupOnReverse over the hit-ratio mix, verdicts checked
     *         outside the timer.
     */
    Expected<RoundLog> LookupRound(Scenario kind)
    {
        PhaseClock clock;
        if (kind == Scenario::Lookup) {
            clock.Begin("lookup", 0, query_.size());
            auto hits = scheduler_.Lookup(query_);
            clock.End();
            const Status st = CheckVerdicts(hits.first);
            if (st.Failure()) { return st; }
        } else if (kind == Scenario::Prefix) {
            clock.Begin("prefix", 0, query_.size());
            auto run = scheduler_.LookupOnPrefix(query_);
            clock.End();
            const Status st = CheckDeepest(run.first, "prefix");
            if (st.Failure()) { return st; }
        } else {
            clock.Begin("reverse", 0, query_.size());
            auto deepest = scheduler_.LookupOnReverse(query_);
            clock.End();
            const Status st = CheckDeepest(deepest.first, "reverse");
            if (st.Failure()) { return st; }
        }
        return clock.Take();
    }

    /**
     * @brief One touch round: the resident set's mtimes are pinned to
     *         the epoch outside the timer, then the enqueue phase
     *         issues Touch and the drain phase waits the refresh out.
     */
    Expected<RoundLog> TouchRound()
    {
        Status st = PinMtimes();
        if (st.Failure()) { return st; }

        PhaseClock clock;
        clock.Begin("enqueue", 0, opt_.blocks);
        scheduler_.Touch(resident_);
        clock.End();

        clock.Begin("drain", 0, opt_.blocks);
        st = AwaitMtimeRefresh();
        clock.End();
        if (st.Failure()) { return st; }

        return clock.Take();
    }

    /**
     * @brief One roundtrip round over never-seen keys: the full
     *         offload-then-reload arc -- miss, dump, conclusion,
     *         reload, verify.
     */
    Expected<RoundLog> RoundTripRound()
    {
        /* Untimed scaffolding: this round's keys and the arena slices
         * carrying their content. */
        std::vector<BlockId> keys;
        std::vector<std::uint64_t> seeds;
        keys.reserve(opt_.freshBlocks);
        seeds.reserve(opt_.freshBlocks);
        for (std::size_t k = 0; k < opt_.freshBlocks; ++k) {
            const std::uint64_t seed = nextFreshSeed_++;
            seeds.push_back(seed);
            keys.push_back(KeyOf(seed));
            FillPattern(SliceOf(k), opt_.blockSize, seed);
        }
        arenaDirty_ = true;
        const std::size_t freshBytes = opt_.freshBlocks * opt_.blockSize;
        const std::vector<JobDescriptor> jobs = MakeJobs(keys);

        PhaseClock clock;
        clock.Begin("lookup-miss", 0, keys.size());
        auto misses = scheduler_.Lookup(keys);
        clock.End();
        if (!AllVerdictsMiss(misses.first)) {
            return Status::General("a fresh roundtrip key hits before its dump");
        }

        clock.Begin("prepare-dump", 0, keys.size());
        auto mask = scheduler_.PrepareDump(keys);
        clock.End();
        if (!mask) { return mask.Error(); }

        clock.Begin("submit-dump", 0, keys.size());
        std::vector<std::size_t> dumpIds;
        Status st = SubmitJobs(true, jobs, dumpIds);
        clock.End();
        if (st.Failure()) { return st; }

        clock.Begin("complete-dump", freshBytes, keys.size());
        st = CompleteJobs(dumpIds);
        clock.End();
        if (st.Failure()) { return st; }

        /* the fire-and-forget conclusion, timed to its landing */
        clock.Begin("conclude", freshBytes, keys.size());
        scheduler_.FinishDump(keys, true);
        st = DrainLookup(keys);
        clock.End();
        if (st.Failure()) { return st; }

        clock.Begin("prepare-load", 0, keys.size());
        st = worker_.PrepareLoad(keys);
        clock.End();
        if (st.Failure()) { return st; }

        clock.Begin("submit-load", 0, keys.size());
        std::vector<std::size_t> loadIds;
        st = SubmitJobs(false, jobs, loadIds);
        clock.End();
        if (st.Failure()) { return st; }

        clock.Begin("complete-load", freshBytes, keys.size());
        st = CompleteJobs(loadIds);
        clock.End();
        if (st.Failure()) { return st; }

        clock.Begin("finish-load", 0, keys.size());
        worker_.FinishLoad(keys, true);
        clock.End();

        clock.Begin("verify", freshBytes, keys.size());
        st = VerifySlices(seeds);
        clock.End();
        if (st.Failure()) { return st; }

        return clock.Take();
    }

private:
    std::byte* SliceOf(std::size_t index) const { return arena_.Base() + index * opt_.blockSize; }

    /** @brief Chunks the keys into jobs of --batch blocks; payload i
     *         rides the arena slice of its index. */
    std::vector<JobDescriptor> MakeJobs(const std::vector<BlockId>& keys) const
    {
        std::vector<JobDescriptor> jobs;
        for (std::size_t start = 0; start < keys.size(); start += opt_.batch) {
            const std::size_t count = std::min(opt_.batch, keys.size() - start);
            JobDescriptor job;
            job.blockIds.reserve(count);
            job.payloads.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                job.blockIds.push_back(keys[start + i]);
                job.payloads.push_back(BlockPayload{{SliceOf(start + i)}, {opt_.blockSize}, {0}});
            }
            jobs.push_back(std::move(job));
        }
        return jobs;
    }

    /** @brief Submits one plan under fresh job ids; a refused job stops
     *         the submission and fails the round. */
    Status SubmitJobs(bool write, const std::vector<JobDescriptor>& plan,
                      std::vector<std::size_t>& ids)
    {
        ids.clear();
        ids.reserve(plan.size());
        for (const JobDescriptor& entry : plan) {
            const std::size_t id = nextJobId_++;
            JobDescriptor job = entry;  // the payload pointers stay valid in the arena
            const Status st =
                write ? worker_.Dump(id, std::move(job)) : worker_.Load(id, std::move(job));
            if (st.Failure()) { return st; }
            ids.push_back(id);
        }
        return Status::Ok();
    }

    /**
     * @brief Consumes the completions of one submission: Wait on every
     *        id, or --completion poll through GetFinished.
     */
    Status CompleteJobs(const std::vector<std::size_t>& ids)
    {
        if (opt_.pollCompletion) {
            std::vector<bool> seen(ids.size(), false);
            std::size_t settled = 0;
            while (settled < ids.size()) {
                const auto finished = worker_.GetFinished();
                for (const auto& [id, ok] : finished) {
                    for (std::size_t i = 0; i < ids.size(); ++i) {
                        if (ids[i] != id || seen[i]) { continue; }
                        seen[i] = true;
                        ++settled;
                        if (!ok) {
                            return Status::General(
                                "job {} failed (GetFinished carries no failure detail)", id);
                        }
                    }
                }
                if (settled < ids.size()) { std::this_thread::sleep_for(kCompletionPollSleep); }
            }
            return Status::Ok();
        }
        for (const std::size_t id : ids) {
            const Status settled = worker_.Wait(id);
            if (settled.Failure()) { return settled; }
        }
        return Status::Ok();
    }

    /** @brief Polls until the conclusion of a dump lands: every key
     *         hits. Fresh keys make the flip exact. */
    Status DrainLookup(const std::vector<BlockId>& keys)
    {
        const auto deadline = std::chrono::steady_clock::now() + kDrainTimeout;
        for (;;) {
            auto hits = scheduler_.Lookup(keys);
            if (AllVerdictsHit(hits.first)) { return Status::Ok(); }
            if (std::chrono::steady_clock::now() > deadline) {
                return Status::Timeout("the dump conclusion of {} blocks never drained within {} s",
                                       keys.size(), kDrainTimeout.count());
            }
            std::this_thread::sleep_for(kDrainPollSleep);
        }
    }

    static bool AllVerdictsHit(const std::vector<std::uint8_t>& verdicts)
    {
        for (std::uint8_t verdict : verdicts) {
            if (verdict != 1) { return false; }
        }
        return true;
    }

    static bool AllVerdictsMiss(const std::vector<std::uint8_t>& verdicts)
    {
        for (std::uint8_t verdict : verdicts) {
            if (verdict != 0) { return false; }
        }
        return true;
    }

    /** @brief The lookup verdicts against the query's expected mix. */
    Status CheckVerdicts(const std::vector<std::uint8_t>& verdicts) const
    {
        if (verdicts.size() != query_.size()) {
            return Status::General("lookup answered {} verdicts for a {}-block query",
                                   verdicts.size(), query_.size());
        }
        for (std::size_t i = 0; i < verdicts.size(); ++i) {
            const std::uint8_t want = i < hitCount_ ? std::uint8_t{1} : std::uint8_t{0};
            if (verdicts[i] != want) {
                return Status::General("lookup verdict at index {} is {}, expected {}", i,
                                       verdicts[i], want);
            }
        }
        return Status::Ok();
    }

    /** @brief A prefix or reverse walk's deepest hit against the query's
     *         leading run of hits. */
    Status CheckDeepest(std::int64_t reported, std::string_view walk) const
    {
        const std::int64_t want = static_cast<std::int64_t>(hitCount_) - 1;
        if (reported != want) {
            return Status::General("{} walk reported a deepest hit of {}, expected {}", walk,
                                   reported, want);
        }
        return Status::Ok();
    }

    /** @brief Pins every stable file's mtime to the epoch so the refresh
     *         that follows is observable without sleeping out a clock
     *         tick. */
    Status PinMtimes()
    {
        const struct ::timespec past[2]{
            {1, 0},
            {1, 0}
        };
        for (const std::string& path : touchPaths_) {
            if (::utimensat(AT_FDCWD, path.c_str(), past, 0) != 0) {
                return Status::OsApiError("pinning the mtime of {} to the epoch failed: {}", path,
                                          std::strerror(errno));
            }
        }
        return Status::Ok();
    }

    /** @brief Polls until every pinned mtime has left the epoch. */
    Status AwaitMtimeRefresh()
    {
        const auto deadline = std::chrono::steady_clock::now() + kDrainTimeout;
        for (;;) {
            bool refreshed = true;
            for (const std::string& path : touchPaths_) {
                struct ::stat info{};
                if (::stat(path.c_str(), &info) != 0 || info.st_mtim.tv_sec <= 1) {
                    refreshed = false;
                    break;
                }
            }
            if (refreshed) { return Status::Ok(); }
            if (std::chrono::steady_clock::now() > deadline) {
                return Status::Timeout("the hotness refresh of {} blocks never landed within {} s",
                                       touchPaths_.size(), kDrainTimeout.count());
            }
            std::this_thread::sleep_for(kDrainPollSleep);
        }
    }

    /** @brief Verifies a sample of the resident slices against their
     *         content, spread over the working set. */
    Status VerifySamples()
    {
        const std::size_t samples = std::min(opt_.blocks, kVerifySamples);
        for (std::size_t s = 0; s < samples; ++s) {
            const std::size_t index = s * opt_.blocks / samples;
            FillPattern(scratch_, opt_.blockSize, ResidentSeed(index));
            if (std::memcmp(SliceOf(index), scratch_, opt_.blockSize) != 0) {
                return Status::General("resident block {} read back corrupt", index);
            }
        }
        return Status::Ok();
    }

    /** @brief Verifies every slice of a roundtrip round, in order. */
    Status VerifySlices(const std::vector<std::uint64_t>& seeds)
    {
        for (std::size_t slice = 0; slice < seeds.size(); ++slice) {
            FillPattern(scratch_, opt_.blockSize, seeds[slice]);
            if (std::memcmp(SliceOf(slice), scratch_, opt_.blockSize) != 0) {
                return Status::General("roundtrip block {} (seed {}) read back corrupt", slice,
                                       seeds[slice]);
            }
        }
        return Status::Ok();
    }

    const Options& opt_;
    std::string root_;
    Arena& arena_;
    std::byte* scratch_;
    PosixStore worker_;
    PosixStore scheduler_;
    PosixConfig config_;            /* what the stores resolved, defaults included */
    std::vector<BlockId> resident_; /* the resident working set, seed i+1 */
    std::vector<BlockId> query_;    /* hitCount_ hits then the misses */
    std::size_t hitCount_{0};
    std::size_t roundBytes_{0};
    std::vector<JobDescriptor> jobTemplates_; /* the resident round plan */
    std::vector<std::string> touchPaths_;     /* stable paths of the resident set */
    std::size_t nextJobId_{1};
    std::uint64_t nextFreshSeed_{0};
    bool arenaDirty_{false};
};

/** @brief Provenance suffix of one echoed config value: the option
 *         that set it, or the store default that filled it in. */
std::string Origin(bool passed, std::string_view option)
{
    return passed ? fmt::format(" ({})", option) : std::string{" (config default)"};
}

/** @brief Echoes the effective configuration, each value with its
 *         provenance, before the first round runs. */
void PrintConfig(const Options& options, const Layout& layout, const PosixConfig& config,
                 const std::string& root)
{
    std::string scenarios;
    for (std::size_t i = 0; i < kScenarioCount; ++i) {
        if (!Selected(options, static_cast<Scenario>(i))) { continue; }
        if (!scenarios.empty()) { scenarios += ", "; }
        scenarios += kScenarioNames[i];
    }
    fmt::println("engine           : {}", options.ioEngine.empty()
                                              ? "(build default)"
                                              : fmt::format("{} (--io-engine)", config.ioEngine));
    fmt::println("io depth         : {}{}", config.ioDepth,
                 Origin(options.ioDepth.has_value(), "--io-depth"));
    fmt::println("direct           : {}{}", config.ioDirect ? "on" : "off",
                 Origin(options.direct.has_value(), "--direct"));
    fmt::println("chunk            : {}{}",
                 config.ioChunkBytes == 0
                     ? std::string{"whole payloads"}
                     : fmt::format("{} MiB", config.ioChunkBytes / (1024 * 1024)),
                 Origin(options.chunkMb.has_value(), "--chunk-mb"));
    fmt::println("shard bytes      : {}{}", config.shardBytes,
                 Origin(options.shardBytes.has_value(), "--shard-bytes"));
    fmt::println("suffix mode      : {}{}", config.suffixMode ? "on" : "off",
                 Origin(options.suffixMode.has_value(), "--suffix-mode"));
    fmt::println("root             : {}", root);
    fmt::println("block size       : {} bytes", options.blockSize);
    fmt::println("blocks           : {} (every dump round; resident set for the rest)",
                 options.blocks);
    fmt::println("arena            : {} bytes ({:.2f} GiB)", layout.arenaBytes,
                 BytesToGiB(layout.arenaBytes));
    fmt::println("jobs per round   : {} ({} blocks each)", layout.jobsPerRound, options.batch);
    if (Selected(options, Scenario::Dump)) {
        fmt::println("dump growth      : {} bytes ({:.2f} GiB) over the dump rounds",
                     layout.dumpGrowthBytes, BytesToGiB(layout.dumpGrowthBytes));
    }
    if (Selected(options, Scenario::Roundtrip)) {
        fmt::println("fresh blocks     : {} per roundtrip round", options.freshBlocks);
        fmt::println("roundtrip growth : {} bytes ({:.2f} GiB) over the roundtrip rounds",
                     layout.freshGrowthBytes, BytesToGiB(layout.freshGrowthBytes));
    }
    fmt::println("query mix        : {} hits + {} misses per lookup round (hit ratio {}%)",
                 layout.hitCount, layout.missCount, options.hitRatio);
    fmt::println("open threads     : {}{}", config.openThreads,
                 Origin(options.openThreads.has_value(), "--open-threads"));
    fmt::println("lookup threads   : {}{}", config.lookupThreads,
                 Origin(options.lookupThreads.has_value(), "--lookup-threads"));
    fmt::println("refresh threads  : {}{}", config.refreshThreads,
                 Origin(options.refreshThreads.has_value(), "--refresh-threads"));
    fmt::println("finalize threads : {}{}", config.finalizeThreads,
                 Origin(options.finalizeThreads.has_value(), "--finalize-threads"));
    fmt::println("completion       : {}",
                 options.pollCompletion ? "poll (GetFinished)" : "wait (Wait)");
    fmt::println("scenarios        : {}", scenarios);
    fmt::println("warmup rounds    : {}", options.warmup);
    fmt::println("test rounds      : {}", options.rounds);
    fmt::println("");
}

/** @brief One round line: the total, the phases inline, the headline. */
void PrintRoundLine(std::string_view tag, std::size_t index, std::size_t total, const RoundLog& log,
                    std::size_t roundBytes, std::size_t roundBlocks)
{
    std::vector<std::string> parts;
    parts.reserve(log.phases.size());
    for (const Phase& phase : log.phases) {
        parts.push_back(fmt::format("{} {}", phase.name, FormatSeconds(phase.seconds)));
    }
    fmt::println("{} {}/{}: {} [{}], {}", tag, index, total, FormatSeconds(log.total),
                 fmt::join(parts, " | "), RoundHeadline(log.total, roundBytes, roundBlocks));
}

/**
 * @brief Aggregates the measured rounds into the per-phase table: avg,
 *         min and max per phase plus its throughput, the round total
 *         underneath. withShares adds each phase's share of the round
 *         total -- the bottleneck at a glance.
 */
void Summarize(std::string_view name, const std::vector<RoundLog>& logs, std::size_t roundBytes,
               std::size_t roundBlocks, bool withShares)
{
    const std::size_t rounds = logs.size();
    const std::size_t phaseCount = logs.front().phases.size();
    std::vector<double> phaseAvg(phaseCount, 0.0);
    fmt::println("");
    if (roundBytes > 0) {
        fmt::println("-- {} summary: {} rounds, {} bytes ({:.2f} GiB) per round --", name, rounds,
                     roundBytes, BytesToGiB(roundBytes));
    } else {
        fmt::println("-- {} summary: {} rounds, {} blocks per round --", name, rounds, roundBlocks);
    }
    fmt::println("{:<16} {:>12} {:>12} {:>12}   {}", "phase", "avg", "min", "max", "throughput");
    for (std::size_t p = 0; p < phaseCount; ++p) {
        double seconds = 0.0;
        double best = std::numeric_limits<double>::max();
        double worst = 0.0;
        std::size_t bytes = 0;
        std::size_t count = 0;
        for (const RoundLog& log : logs) {
            const Phase& phase = log.phases[p];
            seconds += phase.seconds;
            best = std::min(best, phase.seconds);
            worst = std::max(worst, phase.seconds);
            bytes += phase.bytes;
            count += phase.count;
        }
        phaseAvg[p] = seconds / static_cast<double>(rounds);
        fmt::println("{:<16} {:>12} {:>12} {:>12}   {}", logs.front().phases[p].name,
                     FormatSeconds(phaseAvg[p]), FormatSeconds(best), FormatSeconds(worst),
                     PhaseThroughput(bytes, count, seconds));
    }
    double totalSeconds = 0.0;
    double totalBest = std::numeric_limits<double>::max();
    double totalWorst = 0.0;
    for (const RoundLog& log : logs) {
        totalSeconds += log.total;
        totalBest = std::min(totalBest, log.total);
        totalWorst = std::max(totalWorst, log.total);
    }
    const double totalAvg = totalSeconds / static_cast<double>(rounds);
    fmt::println("{:<16} {:>12} {:>12} {:>12}   {}", "total", FormatSeconds(totalAvg),
                 FormatSeconds(totalBest), FormatSeconds(totalWorst),
                 PhaseThroughput(roundBytes * rounds, roundBlocks * rounds, totalSeconds));
    if (withShares) {
        std::vector<std::string> shares;
        shares.reserve(phaseCount);
        for (std::size_t p = 0; p < phaseCount; ++p) {
            shares.push_back(fmt::format("{} {:.1f}%", logs.front().phases[p].name,
                                         100.0 * phaseAvg[p] / totalAvg));
        }
        fmt::println("{} phase shares: {}", name, fmt::join(shares, ", "));
    }
    fmt::println("");
}

/**
 * @brief Runs one scenario: the warmup rounds, the measured rounds with
 *         their per-round lines, then the summary.
 */
template <typename RoundFn>
Status RunScenario(std::string_view name, const Options& options, std::size_t roundBytes,
                   std::size_t roundBlocks, bool withShares, RoundFn round)
{
    std::vector<RoundLog> logs;
    logs.reserve(options.rounds);
    for (std::size_t w = 1; w <= options.warmup; ++w) {
        auto roundLog = round();
        if (!roundLog.HasValue()) { return roundLog.Error(); }
        fmt::println("warmup {}/{}: {}", w, options.warmup, FormatSeconds(roundLog.Value().total));
    }
    for (std::size_t r = 1; r <= options.rounds; ++r) {
        auto roundLog = round();
        if (!roundLog.HasValue()) { return roundLog.Error(); }
        logs.push_back(std::move(roundLog.Value()));
        PrintRoundLine("round", r, options.rounds, logs.back(), roundBytes, roundBlocks);
    }
    Summarize(name, logs, roundBytes, roundBlocks, withShares);
    return Status::Ok();
}

/** @brief Reports a fatal status on stderr; the bench has no recovery path. */
int Fail(const Status& status)
{
    fmt::println(stderr, "bench_posix_store: {}", status.ToString());
    return EXIT_FAILURE;
}

/** @brief Benchmark body: parse, prepare, fill, run the selected scenarios. */
int Run(int argc, char const* const argv[])
{
    const auto parsed = ParseOptions(argc, argv);
    if (!parsed.HasValue()) {
        fmt::println(stderr, "bench_posix_store: {}", parsed.Error().ToString());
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
    if (!options.ioEngine.empty()) {
        const auto kind = UC::Transfer::IoEngineKindFromName(options.ioEngine);
        if (!kind.HasValue()) { return Fail(kind.Error()); }
    }

    TempRoot root;
    if (const Status st = root.Create(options.root); st.Failure()) { return Fail(st); }

    Arena arena;
    if (const Status st = arena.Allocate(layout.arenaBytes); st.Failure()) { return Fail(st); }
    Arena scratch;
    if (const Status st = scratch.Allocate(options.blockSize); st.Failure()) { return Fail(st); }

    Bench bench{options, root.Path(), arena, scratch.Base()};
    if (const Status st = bench.Setup(); st.Failure()) { return Fail(st); }

    PrintConfig(options, layout, bench.Config(), root.Path());

    const bool needsFill =
        Selected(options, Scenario::Load) || Selected(options, Scenario::Lookup) ||
        Selected(options, Scenario::Prefix) || Selected(options, Scenario::Reverse) ||
        Selected(options, Scenario::Touch);
    if (needsFill) {
        if (const Status st = bench.Fill(); st.Failure()) { return Fail(st); }
    } else {
        fmt::println("fill: skipped (no selected scenario needs the resident working set)");
    }

    if (Selected(options, Scenario::Dump)) {
        fmt::println(
            "-- dump: the worker writes {} new blocks every round, the scheduler concludes --",
            options.blocks);
        if (const Status st = RunScenario("dump", options, layout.roundBytes, options.blocks, false,
                                          [&bench] { return bench.DumpRound(); });
            st.Failure()) {
            return Fail(st);
        }
    }
    if (Selected(options, Scenario::Load)) {
        fmt::println("-- load: the worker reads the resident set back --");
        bench.RefillArena();
        if (const Status st = RunScenario("load", options, layout.roundBytes, options.blocks, false,
                                          [&bench] { return bench.LoadRound(); });
            st.Failure()) {
            return Fail(st);
        }
    }
    if (Selected(options, Scenario::Lookup)) {
        fmt::println("-- lookup: hit ratio {}% --", options.hitRatio);
        if (const Status st = RunScenario("lookup", options, 0, options.blocks, false,
                                          [&bench] { return bench.LookupRound(Scenario::Lookup); });
            st.Failure()) {
            return Fail(st);
        }
    }
    if (Selected(options, Scenario::Prefix)) {
        fmt::println("-- prefix: the leading run of hits, hit ratio {}% --", options.hitRatio);
        if (const Status st = RunScenario("prefix", options, 0, options.blocks, false,
                                          [&bench] { return bench.LookupRound(Scenario::Prefix); });
            st.Failure()) {
            return Fail(st);
        }
    }
    if (Selected(options, Scenario::Reverse)) {
        fmt::println("-- reverse: the deepest hit, hit ratio {}% --", options.hitRatio);
        if (const Status st =
                RunScenario("reverse", options, 0, options.blocks, false,
                            [&bench] { return bench.LookupRound(Scenario::Reverse); });
            st.Failure()) {
            return Fail(st);
        }
    }
    if (Selected(options, Scenario::Touch)) {
        fmt::println("-- touch: the hotness refresh of the resident set --");
        if (const Status st = RunScenario("touch", options, 0, options.blocks, false,
                                          [&bench] { return bench.TouchRound(); });
            st.Failure()) {
            return Fail(st);
        }
    }
    if (Selected(options, Scenario::Roundtrip)) {
        fmt::println("-- roundtrip: offload then reload, {} fresh blocks per round --",
                     options.freshBlocks);
        if (const Status st =
                RunScenario("roundtrip", options, layout.freshBytes, options.freshBlocks, true,
                            [&bench] { return bench.RoundTripRound(); });
            st.Failure()) {
            return Fail(st);
        }
    }
    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char const* argv[])
{
    try {
        return Run(argc, argv);
    } catch (const std::bad_alloc&) {
        fmt::println(stderr, "bench_posix_store: out of memory");
        return EXIT_FAILURE;
    } catch (const std::exception& error) {
        fmt::println(stderr, "bench_posix_store: {}", error.what());
        return EXIT_FAILURE;
    }
}
