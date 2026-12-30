// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cerrno>
#include <charconv>
#include <fcntl.h>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include "key_resolver.h"
#include "view_manager_impl.h"

namespace kvclient {
namespace {
constexpr std::size_t kMaxViewBytes = 64 * 1024 * 1024;

Status Invalid() { return Status::Error(StatusCode::INVALID_ARGUMENT, "invalid view data"); }

// Only read regular files. An update via rename gives every reader one complete generation.
Status ReadFile(const std::string& path, std::string& data,
                std::optional<GlobalEpoch> knownEpoch = std::nullopt)
{
    if (path.empty() || path.find('\0') != std::string::npos) { return Invalid(); }
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        return Status::Error(errno == ENOENT ? StatusCode::NOT_FOUND : StatusCode::IO_ERROR,
                             "cannot open view");
    }
    struct File {
        int fd;
        ~File() { close(fd); }
    } file{fd};
    struct stat metadata{};
    if (fstat(fd, &metadata) || !S_ISREG(metadata.st_mode) || metadata.st_size <= 0 ||
        static_cast<std::uint64_t>(metadata.st_size) > kMaxViewBytes ||
        (path.compare(0, 9, "/dev/shm/") == 0 && metadata.st_uid != geteuid())) {
        return Invalid();
    }
    if (knownEpoch) {
        // Keep this fd for the body as well. An atomic rename during refresh
        // cannot mix the version of one publication with another's membership.
        const auto prefix = "KVC1 " + std::to_string(*knownEpoch) + " ";
        char header[32];  // Magic, decimal uint64 epoch and two spaces.
        if (prefix.size() > sizeof(header)) { return Invalid(); }
        ssize_t count;
        do {
            count = pread(fd, header, prefix.size(), 0);
        } while (count < 0 && errno == EINTR);
        if (count < 0) { return Status::Error(StatusCode::IO_ERROR, "cannot read view epoch"); }
        if (std::string_view(header, static_cast<std::size_t>(count)) == prefix) {
            data.clear();  // Empty files are rejected above. Empty here means unchanged.
            return Status::OK();
        }
    }
    data.resize(static_cast<std::size_t>(metadata.st_size));
    std::size_t done = 0;
    while (done < data.size()) {
        auto count = read(fd, data.data() + done, data.size() - done);
        if (count < 0 && errno == EINTR) { continue; }
        if (count <= 0) { return Status::Error(StatusCode::IO_ERROR, "short view read"); }
        done += static_cast<std::size_t>(count);
    }
    return Status::OK();
}

Status ReplaceFile(const std::string& path, const std::string& data)
{
    if (path.empty() || path.find('\0') != std::string::npos || data.size() > kMaxViewBytes) {
        return Invalid();
    }
    std::string next = path + ".XXXXXX";
    const int fd = mkostemp(next.data(), O_CLOEXEC);
    if (fd < 0) { return Status::Error(StatusCode::IO_ERROR, "cannot create view"); }
    std::size_t done = 0;
    while (done < data.size()) {
        auto n = write(fd, data.data() + done, data.size() - done);
        if (n < 0 && errno == EINTR) { continue; }
        if (n <= 0) { break; }
        done += static_cast<std::size_t>(n);
    }
    if (close(fd) || done != data.size() || rename(next.c_str(), path.c_str())) {
        unlink(next.c_str());
        return Status::Error(StatusCode::IO_ERROR, "cannot publish view");
    }
    return Status::OK();
}

template <typename T>
bool ReadNumber(std::istream& input, T& out)
{
    std::string word;
    if (!(input >> word)) { return false; }
    auto last = word.data() + word.size();
    auto result = std::from_chars(word.data(), last, out);
    return result.ec == std::errc{} && result.ptr == last;
}

Status ReadSource(const NodeEndpoint& endpoint, Target target, SourceView& out)
{
    auto file = endpoint.attrs.find("view.file");
    if (file == endpoint.attrs.end()) {
        return Status::Error(StatusCode::UNSUPPORTED,
                             "view source requires a native client or view.file");
    }
    std::string bytes;
    auto status = ReadFile(file->second, bytes);
    if (!status.ok()) { return status; }
    std::istringstream source(bytes);
    bool haveEpoch = false;
    SourceView result{};
    for (std::string line; std::getline(source, line);) {
        std::istringstream row(line.substr(0, line.find('#')));
        std::string tag;
        if (!(row >> tag)) { continue; }
        if (tag == "epoch") {
            if (haveEpoch || !ReadNumber(row, result.epoch)) { return Invalid(); }
            haveEpoch = true;
        } else if (tag == "node") {
            NodeId id{};
            NodeEndpoint ep;
            if (!ReadNumber(row, id) || !(row >> ep.ip) || !ReadNumber(row, ep.port)) {
                return Invalid();
            }
            auto& node = result.view.nodeViews[id];
            node.nodeId = id;
            node.nodeType = target;
            node.state = NodeState::Up;
            node.endpoints.push_back(std::move(ep));
        } else if (tag == "kvns") {
            std::string name;
            if (!(row >> name)) { return Invalid(); }
            auto& members = result.view.kvnsViews[kv::HashNamespace(name)];
            while (!(row >> std::ws).eof()) {
                NodeId id{};
                if (!ReadNumber(row, id)) { return Invalid(); }
                members.push_back(id);
            }
            if (members.empty()) { return Invalid(); }
        } else {
            return Invalid();
        }
        if (row >> tag) { return Invalid(); }
    }
    if (!haveEpoch || result.view.kvnsViews.empty()) { return Invalid(); }
    out = std::move(result);
    return Status::OK();
}

}  // namespace

Status DPUViewAdaptor::GetAllView(const NodeEndpoint& endpoint, std::optional<std::uint64_t>,
                                  SourceView& out)
{
    return ReadSource(endpoint, Target::M800, out);
}

Status ASUViewAdaptor::GetAllView(const NodeEndpoint& endpoint, std::optional<std::uint64_t>,
                                  SourceView& out)
{
    return ReadSource(endpoint, Target::M900, out);
}

// Use one data-only representation for local shared memory and mounted Master snapshots.
// Do not serialize STL objects, callback pointers or per-process routing tables.
Status ExportView(const std::string& path, const SharedView& shared)
{
    std::ostringstream data;
    data << "KVC1 " << shared.globalEpoch << ' ' << shared.view.nodeViews.size() << ' '
         << shared.view.kvnsViews.size() << '\n';
    for (const auto& [id, node] : shared.view.nodeViews) {
        data << id << ' ' << static_cast<unsigned>(node.nodeType) << ' ' << node.nodeVersion << ' '
             << static_cast<unsigned>(node.state) << ' ' << std::quoted(node.viewServer) << ' '
             << node.endpoints.size() << '\n';
        for (const auto& ep : node.endpoints) {
            data << std::quoted(ep.ip) << ' ' << ep.port << ' '
                 << static_cast<unsigned>(ep.protocol) << ' ' << ep.numaNode << ' '
                 << std::quoted(ep.hcaName) << ' ' << static_cast<unsigned>(ep.hcaPort) << ' '
                 << ep.attrs.size() << '\n';
            for (const auto& [key, value] : ep.attrs) {
                data << std::quoted(key) << ' ' << std::quoted(value) << '\n';
            }
        }
    }
    for (const auto& [id, members] : shared.view.kvnsViews) {
        data << id << ' ' << members.size();
        for (auto node : members) { data << ' ' << node; }
        data << '\n';
    }
    if (!data) { return Status::Error(StatusCode::IO_ERROR, "cannot encode view"); }
    return ReplaceFile(path, data.str());
}

Status ImportView(const std::string& path, SharedView& out, std::optional<GlobalEpoch> knownEpoch)
{
    std::string bytes;
    auto status = ReadFile(path, bytes, knownEpoch);
    if (!status.ok()) { return status; }
    if (knownEpoch && bytes.empty()) {
        out = {*knownEpoch, {}};
        return Status::OK();
    }
    std::istringstream data(bytes);
    SharedView next{};
    std::string header;
    std::size_t nodes{}, namespaces{};
    if (!(data >> header) || header != "KVC1" || !ReadNumber(data, next.globalEpoch) ||
        !ReadNumber(data, nodes) || !ReadNumber(data, namespaces) || !nodes ||
        nodes > bytes.size() || namespaces > bytes.size()) {
        return Invalid();
    }
    for (std::size_t i = 0; i < nodes; ++i) {
        NodeView node{};
        unsigned type{}, state{};
        std::size_t endpoints{};
        if (!ReadNumber(data, node.nodeId) || !ReadNumber(data, type) || type > 1 ||
            !ReadNumber(data, node.nodeVersion) || !ReadNumber(data, state) || state > 1 ||
            !(data >> std::quoted(node.viewServer)) || !ReadNumber(data, endpoints) || !endpoints) {
            return Invalid();
        }
        node.nodeType = static_cast<Target>(type);
        node.state = static_cast<NodeState>(state);
        for (std::size_t j = 0; j < endpoints; ++j) {
            NodeEndpoint ep;
            unsigned protocol{};
            std::size_t attrs{};
            if (!(data >> std::quoted(ep.ip)) || !ReadNumber(data, ep.port) ||
                !ReadNumber(data, protocol) || protocol > 2 || !ReadNumber(data, ep.numaNode) ||
                !(data >> std::quoted(ep.hcaName)) || !ReadNumber(data, ep.hcaPort) ||
                !ReadNumber(data, attrs)) {
                return Invalid();
            }
            ep.protocol = static_cast<kv::Protocol>(protocol);
            for (std::size_t k = 0; k < attrs; ++k) {
                std::string key, value;
                if (!(data >> std::quoted(key) >> std::quoted(value)) ||
                    !ep.attrs.emplace(std::move(key), std::move(value)).second) {
                    return Invalid();
                }
            }
            node.endpoints.push_back(std::move(ep));
        }
        if (!next.view.nodeViews.emplace(node.nodeId, std::move(node)).second) { return Invalid(); }
    }
    for (std::size_t i = 0; i < namespaces; ++i) {
        KvnsId id{};
        std::size_t size{};
        if (!ReadNumber(data, id) || !ReadNumber(data, size) || !size ||
            next.view.kvnsViews.count(id)) {
            return Invalid();
        }
        auto& members = next.view.kvnsViews[id];
        for (std::size_t j = 0; j < size; ++j) {
            NodeId node{};
            if (!ReadNumber(data, node) || !next.view.nodeViews.count(node)) { return Invalid(); }
            members.push_back(node);
        }
    }
    if (data >> header) { return Invalid(); }
    out = std::move(next);
    return Status::OK();
}

struct LocalViewExchangeImpl {
    std::mutex lock;
    std::optional<SharedView> published;
    std::string path;
    bool valid{true};
};

LocalViewExchange::LocalViewExchange() : LocalViewExchange(std::string{}) {}

LocalViewExchange::LocalViewExchange(std::string name)
    : impl_(std::make_unique<LocalViewExchangeImpl>())
{
    if (name.empty()) { return; }
    if (name.size() > 128 ||
        name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                               "0123456789._-") != std::string::npos) {
        impl_->valid = false;
        return;
    }
    impl_->path = "/dev/shm/kvclient-" + std::to_string(geteuid()) + "-" + name;
}

LocalViewExchange::~LocalViewExchange() = default;

Status LocalViewExchange::Publish(const SharedView& shared)
{
    if (!impl_ || !impl_->valid) { return Invalid(); }
    if (!impl_->path.empty()) { return ExportView(impl_->path, shared); }
    std::lock_guard<std::mutex> guard(impl_->lock);
    impl_->published = shared;
    return Status::OK();
}

Status LocalViewExchange::Read(SharedView& out, std::optional<GlobalEpoch> knownEpoch)
{
    if (!impl_ || !impl_->valid) { return Invalid(); }
    if (!impl_->path.empty()) { return ImportView(impl_->path, out, knownEpoch); }
    std::lock_guard<std::mutex> guard(impl_->lock);
    if (!impl_->published) { return Status::Error(StatusCode::NOT_FOUND, "no local view yet"); }
    if (knownEpoch == impl_->published->globalEpoch) {
        out = {*knownEpoch, {}};
    } else {
        out = *impl_->published;
    }
    return Status::OK();
}

}  // namespace kvclient
