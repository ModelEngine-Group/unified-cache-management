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
 * SOFTWARE. */

#include "metrics/metrics_exporter.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#if !defined(_WIN32)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <fmt/format.h>
#include <string_view>

namespace {

std::string BuildHttpResponse(const std::string &status, const std::string &contentType,
                              const std::string &body)
{
    return fmt::format(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n"
        "Connection: close\r\n\r\n{}",
        status, contentType, body.size(), body);
}

#if !defined(_WIN32)
// 循环发送直到完成或失败（处理 partial send）
bool SendAll(int fd, const char *data, std::size_t size)
{
    std::size_t sent = 0;
    while (sent < size) {
        const ssize_t n = ::send(fd, data + sent, size - sent, MSG_NOSIGNAL);
        if (n < 0) { return false; }
        sent += static_cast<std::size_t>(n);
    }
    return true;
}
#endif

// 为全部指标行统一追加 client_id 标签（空值不改动，保持无 conf 场景输出不变）：
// 有标签行插在 '{' 后作首标签，无标签行在指标名后补 '{client_id="..."}'
void AppendClientIdLabel(std::string &text, const std::string &clientId)
{
    if (clientId.empty()) { return; }
    std::string escaped;
    for (char c : clientId) {
        if (c == '\\' || c == '"') { escaped += '\\'; }
        escaped += c;
    }
    std::string out;
    out.reserve(text.size() + (escaped.size() + 16) * 32);
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t eol = text.find('\n', pos);
        const std::size_t end = (eol == std::string::npos) ? text.size() : eol;
        const std::string line = text.substr(pos, end - pos);
        if (!line.empty() && line[0] != '#') {
            const std::size_t brace = line.find('{');
            const std::size_t space = line.find(' ');
            if (brace != std::string::npos && (space == std::string::npos || brace < space)) {
                out.append(line.substr(0, brace + 1));
                out.append("client_id=\"");
                out.append(escaped);
                out.append("\",");
                out.append(line.substr(brace + 1));
            } else if (space != std::string::npos) {
                out.append(line.substr(0, space));
                out.append("{client_id=\"");
                out.append(escaped);
                out.append("\"}");
                out.append(line.substr(space));
            } else {
                out.append(line);  // 无值行（防御，正常渲染不产生）
            }
        } else {
            out.append(line);
        }
        out += '\n';
        pos = (eol == std::string::npos) ? text.size() : eol + 1;
    }
    text = std::move(out);
}

}  // namespace

bool ComputeRollingLatencyStats(std::vector<LatencySample> &samples, RollingLatencyPair &stats)
{
    std::uint64_t ioCount = 0;
    double weightedSumNs = 0.0;
    double batchSumNs = 0.0;
    for (const auto &sample : samples) {
        ioCount += sample.ioCount;
        weightedSumNs += static_cast<double>(sample.ns) * static_cast<double>(sample.ioCount);
        batchSumNs += static_cast<double>(sample.ns);
    }
    if (ioCount == 0) { return false; }
    stats.io.avgNs = weightedSumNs / static_cast<double>(ioCount);
    stats.batch.avgNs = batchSumNs / static_cast<double>(samples.size());
    std::sort(samples.begin(), samples.end(),
              [](const LatencySample &a, const LatencySample &b) { return a.ns < b.ns; });
    std::uint64_t ranks[kLatencyQuantileCount];
    for (std::size_t i = 0; i < kLatencyQuantileCount; ++i) {
        ranks[i] = LatencyQuantileRank(ioCount, kLatencyQuantiles[i]);
        const auto rank = LatencyQuantileRank(samples.size(), kLatencyQuantiles[i]);
        stats.batch.quantilesNs[i] = samples[rank - 1].ns;
    }
    std::uint64_t seen = 0;
    std::size_t q = 0;
    for (const auto &sample : samples) {
        seen += sample.ioCount;
        while (q < kLatencyQuantileCount && seen >= ranks[q]) {
            stats.io.quantilesNs[q++] = sample.ns;
        }
    }
    return true;
}

namespace {

std::string LatencyLabels(std::size_t op, const char *stage)
{
    std::string labels = fmt::format("op=\"{}\"", kOpNames[op]);
    if (stage != nullptr) { labels += fmt::format(",stage=\"{}\"", stage); }
    return labels;
}

void RenderSummarySeries(std::string &text, const char *metric, const std::string &labels,
                         const RollingLatencyStats &stats, bool hasSamples, double sumNs,
                         std::uint64_t count)
{
    if (hasSamples) {
        for (std::size_t i = 0; i < kLatencyQuantileCount; ++i) {
            text +=
                fmt::format("{}{{{},quantile=\"{}\"}} {:.12g}\n", metric, labels,
                            kLatencyQuantiles[i], static_cast<double>(stats.quantilesNs[i]) / 1e9);
        }
    }
    text += fmt::format("{}_sum{{{}}} {:.17g}\n", metric, labels, sumNs / 1e9);
    text += fmt::format("{}_count{{{}}} {}\n", metric, labels, count);
}

void RenderLatencySummaries(std::string &text, std::string &batchText, LatencySnapshot &latency,
                            const char *metric, const char *batchMetric, const char *stage)
{
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        const auto labels = LatencyLabels(op, stage);
        RollingLatencyPair stats;
        const bool hasSamples = ComputeRollingLatencyStats(latency.samples[op], stats);
        RenderSummarySeries(text, metric, labels, stats.io, hasSamples,
                            latency.weightedSumNsByOp[op], latency.ioCountByOp[op]);
        RenderSummarySeries(batchText, batchMetric, labels, stats.batch, hasSamples,
                            latency.batchSumNsByOp[op], latency.batchCountByOp[op]);
    }
}

void RenderLatencyHistogram(std::string &text, const LatencyHistogram &histogram,
                            const double (&sums)[kOpTypeCount], const char *metric,
                            const char *stage)
{
    const auto &bounds = LatencyBucketBoundsNs();
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        const auto labels = LatencyLabels(op, stage);
        std::uint64_t cumulative = 0;
        for (std::size_t b = 0; b < bounds.size(); ++b) {
            cumulative += histogram.byOp[op][b];
            text += fmt::format("{}_bucket{{{},le=\"{:g}\"}} {}\n", metric, labels, bounds[b] / 1e9,
                                cumulative);
        }
        const auto count = cumulative + histogram.byOp[op][kLatencyFiniteBucketCount];
        text += fmt::format("{}_bucket{{{},le=\"+Inf\"}} {}\n", metric, labels, count);
        text += fmt::format("{}_sum{{{}}} {:.17g}\n", metric, labels, sums[op] / 1e9);
        text += fmt::format("{}_count{{{}}} {}\n", metric, labels, count);
    }
}

void RenderLatencyMaximum(std::string &text, const LatencySnapshot &latency, const char *metric,
                          const char *stage)
{
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        if (latency.ioCountByOp[op] == 0) { continue; }
        text += fmt::format("{}{{{}}} {:.17g}\n", metric, LatencyLabels(op, stage),
                            static_cast<double>(latency.maxNsByOp[op]) / 1e9);
    }
}

void RenderBatchCount(std::string &text, const LatencySnapshot &latency, const char *metric,
                      const char *stage)
{
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        text += fmt::format("{}{{{}}} {}\n", metric, LatencyLabels(op, stage),
                            latency.batchCountByOp[op]);
    }
}

}  // namespace

std::string RenderPrometheusText(MetricsSnapshot snapshot)
{
    std::string text;
    text.reserve(32768);
    auto &e2e = snapshot.latencies[static_cast<std::size_t>(LatencyStage::E2E)];
    text +=
        "# HELP kvc_tt_io_duration_seconds Key-weighted E2E batch latency (API submit entry to "
        "Wait return)"
        " by operation, rolling quantiles.\n";
    text += "# TYPE kvc_tt_io_duration_seconds summary\n";
    std::string batchText;
    RenderLatencySummaries(text, batchText, e2e, "kvc_tt_io_duration_seconds",
                           "kvc_tt_batch_duration_seconds", nullptr);
    text += "# HELP kvc_tt_batch_duration_seconds E2E batch latency, rolling quantiles.\n";
    text += "# TYPE kvc_tt_batch_duration_seconds summary\n";
    text += batchText;
    text +=
        "# HELP kvc_tt_io_duration_full_seconds Full-run key-weighted E2E batch latency "
        "histogram.\n";
    text += "# TYPE kvc_tt_io_duration_full_seconds histogram\n";
    RenderLatencyHistogram(text, e2e.histogram, e2e.weightedSumNsByOp,
                           "kvc_tt_io_duration_full_seconds", nullptr);
    text += "# HELP kvc_tt_batch_duration_full_seconds Full-run E2E batch latency histogram.\n";
    text += "# TYPE kvc_tt_batch_duration_full_seconds histogram\n";
    RenderLatencyHistogram(text, e2e.batchHistogram, e2e.batchSumNsByOp,
                           "kvc_tt_batch_duration_full_seconds", nullptr);
    text += "# HELP kvc_tt_io_duration_max_seconds Maximum E2E task latency since start.\n";
    text += "# TYPE kvc_tt_io_duration_max_seconds gauge\n";
    RenderLatencyMaximum(text, e2e, "kvc_tt_io_duration_max_seconds", nullptr);
    text += "# HELP kvc_tt_batches_total Batches with a returned task result.\n";
    text += "# TYPE kvc_tt_batches_total counter\n";
    RenderBatchCount(text, e2e, "kvc_tt_batches_total", nullptr);

    text +=
        "# HELP kvc_tt_api_duration_seconds Key-weighted Submit and Wait batch API round-trip "
        "latency by operation and stage, rolling quantiles.\n";
    text += "# TYPE kvc_tt_api_duration_seconds summary\n";
    batchText.clear();
    for (std::size_t stage = 1; stage < kLatencyStageCount; ++stage) {
        RenderLatencySummaries(text, batchText, snapshot.latencies[stage],
                               "kvc_tt_api_duration_seconds", "kvc_tt_api_batch_duration_seconds",
                               kLatencyStageNames[stage]);
    }
    text +=
        "# HELP kvc_tt_api_batch_duration_seconds Submit and Wait batch API round-trip "
        "latency, rolling quantiles.\n";
    text += "# TYPE kvc_tt_api_batch_duration_seconds summary\n";
    text += batchText;
    text +=
        "# HELP kvc_tt_api_duration_full_seconds Full-run key-weighted API round-trip latency "
        "histogram.\n";
    text += "# TYPE kvc_tt_api_duration_full_seconds histogram\n";
    for (std::size_t stage = 1; stage < kLatencyStageCount; ++stage) {
        const auto &latency = snapshot.latencies[stage];
        RenderLatencyHistogram(text, latency.histogram, latency.weightedSumNsByOp,
                               "kvc_tt_api_duration_full_seconds", kLatencyStageNames[stage]);
    }
    text +=
        "# HELP kvc_tt_api_batch_duration_full_seconds Full-run batch API round-trip "
        "latency histogram.\n";
    text += "# TYPE kvc_tt_api_batch_duration_full_seconds histogram\n";
    for (std::size_t stage = 1; stage < kLatencyStageCount; ++stage) {
        const auto &latency = snapshot.latencies[stage];
        RenderLatencyHistogram(text, latency.batchHistogram, latency.batchSumNsByOp,
                               "kvc_tt_api_batch_duration_full_seconds", kLatencyStageNames[stage]);
    }
    text += "# HELP kvc_tt_api_duration_max_seconds Maximum API round-trip latency since start.\n";
    text += "# TYPE kvc_tt_api_duration_max_seconds gauge\n";
    for (std::size_t stage = 1; stage < kLatencyStageCount; ++stage) {
        RenderLatencyMaximum(text, snapshot.latencies[stage], "kvc_tt_api_duration_max_seconds",
                             kLatencyStageNames[stage]);
    }
    text += "# HELP kvc_tt_api_calls_total Returned Submit and Wait API calls by operation.\n";
    text += "# TYPE kvc_tt_api_calls_total counter\n";
    for (std::size_t stage = 1; stage < kLatencyStageCount; ++stage) {
        RenderBatchCount(text, snapshot.latencies[stage], "kvc_tt_api_calls_total",
                         kLatencyStageNames[stage]);
    }
    // ---- counter 族：分接口操作数与流量 ----
    text +=
        "# HELP kvc_tt_ops_total Key-level operations by operation type (including "
        "not-found entries).\n";
    text += "# TYPE kvc_tt_ops_total counter\n";
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        text += fmt::format("kvc_tt_ops_total{{op=\"{}\"}} {}\n", kOpNames[op],
                            snapshot.totals.opsByOp[op]);
    }
    text +=
        "# HELP kvc_tt_io_bytes_total Value payload bytes by operation type (successful "
        "entries).\n";
    text += "# TYPE kvc_tt_io_bytes_total counter\n";
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        text += fmt::format("kvc_tt_io_bytes_total{{op=\"{}\"}} {}\n", kOpNames[op],
                            snapshot.totals.bytesByOp[op]);
    }
    // ---- counter / gauge：全局观察计数与运行时长 ----
    text +=
        "# HELP kvc_tt_errors_total Failed operations (submit/wait failures and entry "
        "errors, not-found observations excluded).\n";
    text += "# TYPE kvc_tt_errors_total counter\n";
    text += fmt::format("kvc_tt_errors_total {}\n", snapshot.totals.errors);
    text +=
        "# HELP kvc_tt_notfound_total NOT_FOUND observations (get/delete on absent "
        "keys).\n";
    text += "# TYPE kvc_tt_notfound_total counter\n";
    text += fmt::format("kvc_tt_notfound_total {}\n", snapshot.totals.notFound);
    text += "# HELP kvc_tt_uptime_seconds Seconds since the scheduler run started.\n";
    text += "# TYPE kvc_tt_uptime_seconds gauge\n";
    text += fmt::format("kvc_tt_uptime_seconds {:.3}\n", snapshot.uptimeSecs);
    AppendClientIdLabel(text, snapshot.clientId);
    return text;
}

std::string RenderWindowPrometheusText(const WindowMetrics &window, std::int64_t endMs,
                                       const std::string &clientId)
{
    std::string text;
    text.reserve(16384);
    text += "# TYPE kvc_tt_snapshot_end_seconds gauge\n";
    text += fmt::format("kvc_tt_snapshot_end_seconds {:.3f} {}\n", endMs / 1000.0, endMs);
    text += "# TYPE kvc_tt_snapshot_iops gauge\n";
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        text += fmt::format("kvc_tt_snapshot_iops{{op=\"{}\"}} {} {}\n", kOpNames[op],
                            window.totals.opsByOp[op], endMs);
    }
    text += "# TYPE kvc_tt_snapshot_bytes_per_second gauge\n";
    for (std::size_t op = 0; op < kOpTypeCount; ++op) {
        text += fmt::format("kvc_tt_snapshot_bytes_per_second{{op=\"{}\"}} {} {}\n", kOpNames[op],
                            window.totals.bytesByOp[op], endMs);
    }
    text += "# TYPE kvc_tt_snapshot_errors_per_second gauge\n";
    text += fmt::format("kvc_tt_snapshot_errors_per_second {} {}\n", window.totals.errors, endMs);
    text += "# TYPE kvc_tt_snapshot_notfound_per_second gauge\n";
    text +=
        fmt::format("kvc_tt_snapshot_notfound_per_second {} {}\n", window.totals.notFound, endMs);
    std::string stats = "# TYPE kvc_tt_snapshot_latency_seconds gauge\n";
    text += "# TYPE kvc_tt_snapshot_latency_samples gauge\n";
    for (std::size_t stage = 0; stage < kLatencyStageCount; ++stage) {
        const auto &latency = window.latencies[stage];
        for (bool batch : {false, true}) {
            const auto &hist = batch ? latency.batchHistogram : latency.histogram;
            const auto &counts = batch ? latency.batchCountByOp : latency.ioCountByOp;
            const auto &sums = batch ? latency.batchSumNsByOp : latency.weightedSumNsByOp;
            const auto emit = [&](const char *op, const LatencyHistogram &distribution,
                                  std::size_t index, std::uint64_t count, double sum,
                                  std::uint64_t maxNs) {
                const auto labels = fmt::format("op=\"{}\",stage=\"{}\",basis=\"{}\"", op,
                                                kLatencyStageNames[stage], batch ? "batch" : "io");
                text += fmt::format("kvc_tt_snapshot_latency_samples{{{}}} {} {}\n", labels, count,
                                    endMs);
                if (count == 0) { return; }
                stats +=
                    fmt::format("kvc_tt_snapshot_latency_seconds{{{},stat=\"avg\"}} {:.12g} {}\n",
                                labels, sum / count / 1e9, endMs);
                for (const double quantile : kLatencyQuantiles) {
                    const double ns = quantile == 1.0
                                          ? static_cast<double>(maxNs)
                                          : std::min(static_cast<double>(maxNs),
                                                     distribution.QuantileNs(index, quantile));
                    stats += fmt::format(
                        "kvc_tt_snapshot_latency_seconds{{{},stat=\"{}\"}} {:.12g} {}\n", labels,
                        quantile, ns / 1e9, endMs);
                }
            };
            LatencyHistogram total;
            std::uint64_t count = 0;
            std::uint64_t maxNs = 0;
            double sum = 0;
            for (std::size_t op = 0; op < kOpTypeCount; ++op) {
                emit(kOpNames[op], hist, op, counts[op], sums[op], latency.maxNsByOp[op]);
                count += counts[op];
                sum += sums[op];
                maxNs = std::max(maxNs, latency.maxNsByOp[op]);
                for (std::size_t b = 0; b < kLatencyBucketCount; ++b) {
                    total.byOp[0][b] += hist.byOp[op][b];
                }
            }
            emit("all", total, 0, count, sum, maxNs);
        }
    }
    text += stats;
    AppendClientIdLabel(text, clientId);
    return text;
}

MetricsExporter::~MetricsExporter() { Stop(); }

bool MetricsExporter::Start(std::function<std::string(bool)> render, int port, std::string &err)
{
#if defined(_WIN32)
    (void)render;
    (void)port;
    err = "metrics exporter unsupported on non-POSIX platform";
    return false;
#else
    if (running_.load(std::memory_order_relaxed)) {
        err = "metrics exporter already running";
        return false;
    }
    render_ = std::move(render);
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        err = std::string("metrics exporter socket failed: ") + std::strerror(errno);
        return false;
    }
    int reuse = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    if (::bind(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd, 8) != 0) {
        err = fmt::format("metrics exporter listen on port {} failed: {}", port,
                          std::strerror(errno));
        ::close(fd);
        return false;
    }
    listenFd_ = fd;
    running_.store(true, std::memory_order_relaxed);
    acceptThread_ = std::thread(&MetricsExporter::AcceptLoop, this);
    return true;
#endif
}

void MetricsExporter::Stop()
{
    if (!running_.exchange(false, std::memory_order_relaxed)) { return; }
#if !defined(_WIN32)
    // shutdown 触发阻塞中的 accept 返回，循环见退出标志结束
    if (listenFd_ >= 0) {
        ::shutdown(listenFd_, 2 /* SHUT_RDWR */);
        ::close(listenFd_);
        listenFd_ = -1;
    }
#endif
    if (acceptThread_.joinable()) { acceptThread_.join(); }
}

#if !defined(_WIN32)
void MetricsExporter::AcceptLoop()
{
    while (running_.load(std::memory_order_relaxed)) {
        sockaddr_in peer{};
        socklen_t peerLen = sizeof(peer);
        const int conn = ::accept(listenFd_, reinterpret_cast<sockaddr *>(&peer), &peerLen);
        if (conn < 0) {
            if (!running_.load(std::memory_order_relaxed)) { return; }  // Stop 触发的返回
            continue;                                                   // 瞬时错误重试
        }
        char request[2048];
        std::size_t size = 0;
        while (size < sizeof(request)) {
            const auto received = ::recv(conn, request + size, sizeof(request) - size, 0);
            if (received <= 0) { break; }
            size += static_cast<std::size_t>(received);
            if (std::string_view(request, size).find('\n') != std::string_view::npos) { break; }
        }
        if (size == 0) {
            ::close(conn);
            continue;
        }
        const bool snapshotOnly =
            std::string_view(request, size).rfind("GET /metrics/snapshot ", 0) == 0;
        std::string body;
        std::string status = "200 OK";
        try {
            body = render_ ? render_(snapshotOnly) : std::string();
        } catch (const std::exception &e) {
            body = std::string("# render failed: ") + e.what();
            status = "500 Internal Server Error";
        }
        const std::string response =
            BuildHttpResponse(status, "text/plain; version=0.0.4; charset=utf-8", body);
        SendAll(conn, response.data(), response.size());
        ::close(conn);
    }
}
#endif
