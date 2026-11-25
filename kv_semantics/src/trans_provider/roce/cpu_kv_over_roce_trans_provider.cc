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
#include "cpu_kv_over_roce_trans_provider.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>
#include "logger.h"
#include "roce_io_wire.h"
#include "roce_route.h"

namespace kv {
namespace roce {
namespace {

constexpr const char* kProviderName = "CpuKvOverRoceTransProvider";

// The low bits of a handle carry the queue pair index so that one link can hand
// out several handles while still being a single out-of-band exchange.
constexpr std::uint32_t kHandleIndexBits = 8;
constexpr std::uint32_t kHandleIndexMask = (1U << kHandleIndexBits) - 1U;

constexpr std::uint32_t kDefaultOutOfBandTimeoutMs = 3000;
constexpr std::uint32_t kDefaultHandshakeTimeoutMs = 5000;
// Announcing a teardown is best effort: the peer notices the closed socket
// anyway, so this must not block the caller (or process exit) for as long as
// a handshake would.
constexpr std::uint32_t kDisconnectTimeoutMs = 200;

// The key this provider speaks on the wire is the eight byte block hash; the
// eighty bit keys of the NDS path belong to a different provider layer.
constexpr std::uint8_t kKeyLengthBytes = 8;

constexpr const char* kAttrRole = "roce_oob_role";
constexpr const char* kAttrBindIp = "roce_oob_bind_ip";
constexpr const char* kAttrConnectTimeout = "roce_oob_connect_timeout_ms";
constexpr const char* kAttrHandshakeTimeout = "roce_handshake_timeout_ms";
constexpr const char* kAttrQpBackend = "roce_qp_backend";

constexpr const char* kBackendVerbs = "verbs";
constexpr const char* kBackendSimulated = "simulated";

// Receive slots per queue pair: the depth of the receive ring, which is also the
// number of requests that queue pair can keep in flight.
constexpr std::uint32_t kDefaultReceiveDepth = 64;
constexpr std::uint32_t kMaxReceiveDepth = 1024;

// Every region is reachable from the peer, so local and remote writes are both
// allowed on it.
constexpr int kRegistrationAccess =
    kMemoryAccessLocalWrite | kMemoryAccessRemoteWrite | kMemoryAccessRemoteRead;
constexpr std::uint32_t kSimulatedRkeyBase = 0x1000;

Status InvalidArgument(const std::string& message)
{
    return Status::Error(StatusCode::INVALID_ARGUMENT, std::string(kProviderName) + ": " + message);
}

Status Failure(StatusCode code, const std::string& message)
{
    return Status::Error(code, std::string(kProviderName) + ": " + message);
}

// Parses a decimal unsigned number at full width, so the caller can compare it
// against the maximum of its field *before* narrowing it: casting first would
// let 4294967296 wrap to zero and pass as a perfectly good setting.  Zero is a
// value of its own here - a traffic class, an inline threshold, a GID index and
// a retransmission timeout may all legitimately be zero - so only an empty or
// malformed text fails.
bool ParseUnsigned(const std::string& text, std::uint64_t& value)
{
    if (text.empty() || text[0] < '0' || text[0] > '9') { return false; }
    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(text.c_str(), &end, 10);
    if (end == nullptr || *end != '\0' || errno == ERANGE) { return false; }
    value = static_cast<std::uint64_t>(parsed);
    return true;
}

// A timeout is carried as milliseconds in a 32 bit field, so anything above
// that is pinned to the largest representable value instead of wrapping.
std::uint32_t NarrowTimeout(std::uint64_t value)
{
    constexpr std::uint64_t kMaxTimeoutMs = 0xFFFFFFFFULL;
    return static_cast<std::uint32_t>(value > kMaxTimeoutMs ? kMaxTimeoutMs : value);
}

std::uint32_t AtLeastOne(std::uint32_t value) { return value == 0U ? 1U : value; }

// A zero from the store side means "not advertised", so the local wish survives.
template <typename T>
void PreferAdvertised(T& adopted, T local)
{
    if (adopted == 0) { adopted = local; }
}

// Reads an unsigned knob from the transport attributes and leaves the field
// untouched when the key is absent.  A value that is not a number or that does
// not fit the field is reported instead of being cast into something else: the
// verbs fields are narrow (timeout and retry counts are three to five bits) and
// a silent truncation would configure a link nobody can debug.
template <typename T>
bool ApplyUnsigned(const std::unordered_map<std::string, std::string>& attrs, const char* key,
                   T& field, std::uint32_t maxValue, std::string& error)
{
    const auto found = attrs.find(key);
    if (found == attrs.end()) { return true; }
    std::uint64_t value = 0;
    if (!ParseUnsigned(found->second, value)) {
        error = std::string(key) + " must be an unsigned number, got '" + found->second + "'";
        return false;
    }
    if (value > maxValue) {
        error = std::string(key) + " is " + std::to_string(value) +
                ", which is above the maximum of " + std::to_string(maxValue);
        return false;
    }
    field = static_cast<T>(value);
    return true;
}

}  // namespace

CpuKvOverRoceTransProvider::CpuKvOverRoceTransProvider(const TransportConfig& config)
    : config_(config)
{
}

CpuKvOverRoceTransProvider::~CpuKvOverRoceTransProvider()
{
    std::unique_lock<std::shared_mutex> guard(mutex_);
    for (const auto& link : links_) {
        if (link == nullptr) { continue; }
        // Announce the teardown exactly like DeleteConnections does, but ignore a
        // failure: a destructor cannot report one, and the peer still notices the
        // closed socket.
        std::vector<std::uint8_t> frame;
        std::string ignored;
        if (EncodeDisconnect(frame).ok()) {
            static_cast<void>(SendFrame(*link, frame, ignored, kDisconnectTimeoutMs));
        }
        TeardownLink(*link);
    }
    links_.clear();
    handleToLink_.clear();
    // The device and the registration table belong to the process: only the
    // entries this provider created are released here, so what another provider
    // registered stays usable for it.
    ProcessState& state = ProcessState::Instance();
    std::vector<Registration> owned;
    {
        std::lock_guard<std::mutex> memoryGuard(state.memoryMutex);
        std::vector<MRHandle> released;
        for (auto entry = state.registrations.begin(); entry != state.registrations.end();) {
            if (entry->second.owner != this) {
                ++entry;
                continue;
            }
            released.push_back(entry->first);
            owned.push_back(entry->second);
            entry = state.registrations.erase(entry);
        }
        // A binding another provider made describes one of these regions, so it
        // cannot stay resolvable once the region is gone.
        for (auto binding = state.registrations.begin(); binding != state.registrations.end();) {
            const auto source = std::find(released.begin(), released.end(), binding->second.source);
            if (source != released.end()) {
                binding = state.registrations.erase(binding);
            } else {
                ++binding;
            }
        }
    }
    // Regions the client never unregistered still have to be released, but the
    // protection domain itself now outlives this provider.
    for (Registration& registration : owned) {
        if (registration.mr != nullptr && registration.device != nullptr) {
            std::string ignored;
            static_cast<void>(registration.device->UnregisterMemory(registration.mr, ignored));
        }
    }
}

VerbDevice& CpuKvOverRoceTransProvider::Device()
{
    // Only the verbs path reaches the device, and every such path opens it
    // first.  The static fallback keeps a misuse from becoming a null
    // dereference instead of a visible "no device" error.
    static VerbDevice unused;
    VerbDevice* device = device_.load(std::memory_order_acquire);
    return device != nullptr ? *device : unused;
}

std::string CpuKvOverRoceTransProvider::Attr(const std::string& key) const
{
    const auto found = config_.attrs.find(key);
    return found == config_.attrs.end() ? std::string() : found->second;
}

bool CpuKvOverRoceTransProvider::HasAttr(const char* key) const
{
    return config_.attrs.find(key) != config_.attrs.end();
}

std::uint32_t CpuKvOverRoceTransProvider::ResolveTimeout(std::uint32_t timeout) const
{
    if (timeout != 0) { return timeout; }
    std::uint64_t configured = 0;
    // Zero keeps meaning "not configured" for a timeout: it would make the very
    // first poll return instead of waiting for the peer.
    if (ParseUnsigned(Attr(kAttrConnectTimeout), configured) && configured != 0) {
        return NarrowTimeout(configured);
    }
    return kDefaultOutOfBandTimeoutMs;
}

std::uint32_t CpuKvOverRoceTransProvider::HandshakeTimeout() const
{
    std::uint64_t configured = 0;
    if (ParseUnsigned(Attr(kAttrHandshakeTimeout), configured) && configured != 0) {
        return NarrowTimeout(configured);
    }
    return kDefaultHandshakeTimeoutMs;
}

bool CpuKvOverRoceTransProvider::UseVerbsBackend() const
{
    const std::string backend = Attr(kAttrQpBackend);
    return backend.empty() || backend == kBackendVerbs;
}

bool CpuKvOverRoceTransProvider::IsInitiator() const
{
    const std::string role = Attr(kAttrRole);
    return role.empty() || role == "client";
}

CpuKvOverRoceTransProvider::ConnectionHandle CpuKvOverRoceTransProvider::MakeHandle(
    std::uint64_t linkId, std::uint32_t qpIndex)
{
    const std::uint64_t value = (linkId << kHandleIndexBits) | (qpIndex + 1U);
    return reinterpret_cast<ConnectionHandle>(static_cast<std::uintptr_t>(value));
}

Status CpuKvOverRoceTransProvider::OpenLink(const std::string& localIp, const std::string& remoteIp,
                                            std::uint32_t port, std::uint32_t timeout,
                                            TcpChannel& channel) const
{
    const std::string role = Attr(kAttrRole);
    const std::uint32_t effectiveTimeout = ResolveTimeout(timeout);
    std::string error;

    if (role.empty() || role == "client") {
        Status status =
            TcpChannel::Connect(localIp, remoteIp, port, effectiveTimeout, channel, error);
        if (!status.ok()) {
            return Failure(status.code, "out-of-band TCP connect to " + remoteIp + ":" +
                                            std::to_string(port) + " failed: " + error);
        }
        return Status::OK();
    }

    if (role != "server") {
        return InvalidArgument("unsupported " + std::string(kAttrRole) + " '" + role +
                               "', expected 'client' or 'server'");
    }

    std::string bindIp = Attr(kAttrBindIp);
    if (bindIp.empty()) { bindIp = localIp; }
    TcpChannel listener;
    bool addressInUse = false;
    Status listened = TcpChannel::Listen(bindIp, static_cast<std::uint16_t>(port), 1, listener,
                                         error, &addressInUse);
    if (!listened.ok()) {
        // A listening socket cannot be shared, so a second provider on the same
        // address fails here; say so instead of leaving a bare bind error.
        const std::string hint = addressInUse ? std::string(
                                                    " (another provider is already listening on"
                                                    " that address; the server side of a link"
                                                    " cannot share the port)")
                                              : std::string();
        return Failure(listened.code, "out-of-band TCP listen on " +
                                          (bindIp.empty() ? std::string("*") : bindIp) + ":" +
                                          std::to_string(port) + " failed: " + error + hint);
    }
    Status accepted = TcpChannel::Accept(listener, effectiveTimeout, channel, error);
    if (!accepted.ok()) {
        return Failure(accepted.code, "out-of-band TCP accept on port " + std::to_string(port) +
                                          " failed: " + error);
    }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::BuildVerbConfig(const std::string& localIp, VerbQpConfig& config,
                                                   std::string& error) const
{
    error.clear();
    config.localIp = localIp;
    config.hcaName = Attr("roce_hca_name");

    // The configuration the CPU IO documentation describes uses the short names
    // gid_index / roce_port / ioq_depth; the asu_roce_* family is the canonical
    // one.  Both reach the same fields.
    std::unordered_map<std::string, std::string> attrs = config_.attrs;
    const auto adoptAlias = [&attrs](const char* canonical, const char* alias) {
        if (attrs.find(canonical) != attrs.end()) { return; }
        const auto found = attrs.find(alias);
        if (found != attrs.end()) { attrs.emplace(canonical, found->second); }
    };
    adoptAlias("roce_gid_index", "gid_index");
    adoptAlias("roce_hca_port", "roce_port");
    adoptAlias("roce_rq_depth", "ioq_depth");

    // The port number has to stay inside the byte the verbs layer takes. A value
    // that does not parse is an error like every other knob, keeping the default
    // instead would hide a typo.
    if (const auto port = attrs.find("roce_hca_port");
        port != attrs.end() && !port->second.empty()) {
        const std::string& value = port->second;
        std::uint64_t hcaPort = 0;
        if (!ParseUnsigned(value, hcaPort)) {
            error = "roce_hca_port '" + value + "' is not a number";
            return Failure(StatusCode::INVALID_ARGUMENT, error);
        }
        if (hcaPort == 0U || hcaPort > 0xFFU) {
            error = "roce_hca_port is " + std::to_string(hcaPort) + ", which is not a port number";
            return Failure(StatusCode::INVALID_ARGUMENT, error);
        }
        config.port = static_cast<std::uint8_t>(hcaPort);
    }

    // The limits are the widths the verbs attributes and the protocol table give
    // these fields: 8 bits for sl/traffic class, 5 for the timeout and the RNR
    // timer, 3 for the retry counters, 8 for the queue pair atomicity.
    //
    // The GID index is optional: without it the adapter and the GID are picked
    // from the route to the store (see ResolvePeerDevice), and with it the
    // deployment stays pinned exactly as configured.
    if (attrs.find("roce_gid_index") != attrs.end() &&
        !ApplyUnsigned(attrs, "roce_gid_index", config.gidIndex, 0xFFU, error)) {
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }
    if (!ApplyUnsigned(attrs, "roce_sq_depth", config.sendDepth, 0x7FFFU, error) ||
        !ApplyUnsigned(attrs, "roce_rq_depth", config.recvDepth, 0x7FFFU, error) ||
        !ApplyUnsigned(attrs, "roce_cq_depth", config.cqDepth, 0xFFFFU, error) ||
        !ApplyUnsigned(attrs, "roce_inline_threshold", config.inlineThreshold, 0x1000U,
                       error) ||
        !ApplyUnsigned(attrs, "roce_sl", config.sl, 0xFFU, error) ||
        !ApplyUnsigned(attrs, "roce_traffic_class", config.trafficClass, 0xFFU, error) ||
        !ApplyUnsigned(attrs, "roce_qp_timeout", config.timeout, 31U, error) ||
        !ApplyUnsigned(attrs, "roce_retry_cnt", config.retryCnt, 7U, error) ||
        !ApplyUnsigned(attrs, "roce_rnr_retry", config.rnrRetryCnt, 7U, error) ||
        !ApplyUnsigned(attrs, "roce_min_rnr_timer", config.rnrTimer, 31U, error) ||
        !ApplyUnsigned(attrs, "roce_qp_rd_atom", config.qpRdAtom, 0xFFU, error)) {
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::OpenDevice(std::string& error)
{
    if (device_.load(std::memory_order_acquire) != nullptr) {
        // The device was fixed by the first thing that needed it: this provider's
        // own configuration, a registration it bound, or the route to the store.
        return Status::OK();
    }

    // Memory has to be registered on the protection domain the queue pairs use.
    // A provider that only registers memory has no link to learn the store from,
    // but its configuration still carries the store address the client was built
    // with, which is enough for the same route-and-GID choice a link makes.
    Status ensured = EnsureIdentity(std::string(), std::string(), 0, error);
    if (!ensured.ok()) { return ensured; }
    if (device_.load(std::memory_order_acquire) != nullptr) { return Status::OK(); }

    VerbQpConfig verbConfig;
    Status built = EffectiveConfig(std::string(), verbConfig, error);
    if (!built.ok()) { return built; }
    if (verbConfig.gidIndex < 0) {
        error =
            "no RDMA device has been resolved yet and no other provider in this process "
            "opened one";
        return Failure(StatusCode::NOT_INITIALIZED, error);
    }
    return OpenDeviceWith(verbConfig, error);
}

Status CpuKvOverRoceTransProvider::OpenDeviceWith(const VerbQpConfig& config, std::string& error)
{
    // Deciding the identity, opening the device and publishing both is one step:
    // two concurrent first connections must not end up with device_ pointing at
    // one adapter and resolvedConfig_ at another.
    std::lock_guard<std::mutex> identityGuard(identityMutex_);
    if (device_.load(std::memory_order_acquire) != nullptr) { return Status::OK(); }

    // The GID is only known once the port has been queried, and it is part of the
    // identity: two providers on the same adapter and port but with different
    // GIDs (two IP addresses on one NIC, say) must not share a protection domain,
    // because the GID index is what every queue pair puts into the global route
    // header.  So open first and let the resolved identity decide the bucket; a
    // candidate that turns out to be a duplicate is simply closed again.
    auto candidate = std::make_unique<DeviceEntry>();
    Status opened = VerbDevice::Open(config, candidate->device, error);
    if (!opened.ok()) { return opened; }
    candidate->name = candidate->device.Name();
    candidate->port = config.port;
    const DeviceKey key{candidate->name, candidate->port, candidate->device.GidIndex()};

    // Remember the identity that was actually opened, which is what later calls
    // (queue pairs, registrations, further links) have to reuse.
    RecordIdentity(candidate->device, config.localIp);

    ProcessState& state = ProcessState::Instance();
    std::lock_guard<std::mutex> guard(state.deviceMutex);
    auto existing = state.devices.find(key);
    if (existing != state.devices.end()) {
        device_.store(&existing->second->device, std::memory_order_release);
        return Status::OK();
    }
    device_.store(&candidate->device, std::memory_order_release);
    state.devices.emplace(key, std::move(candidate));
    return Status::OK();
}

void CpuKvOverRoceTransProvider::RecordIdentity(const VerbDevice& device,
                                                const std::string& localIp)
{
    std::lock_guard<std::mutex> guard(configMutex_);
    if (deviceResolved_) { return; }
    resolvedConfig_ = VerbQpConfig{};
    resolvedConfig_.hcaName = device.Name();
    resolvedConfig_.port = static_cast<std::uint8_t>(device.Port());
    resolvedConfig_.gidIndex = static_cast<int>(device.GidIndex());
    resolvedConfig_.localIp = localIp;
    deviceResolved_ = true;
}

Status CpuKvOverRoceTransProvider::ResolvePeerDevice(const std::string& remoteIp,
                                                     std::uint16_t port, VerbQpConfig& config,
                                                     std::string& error) const
{
    if (!UseVerbsBackend()) {
        // The simulated backend never reaches a NIC, so there is nothing to pick.
        return Status::OK();
    }
    if (config.gidIndex >= 0 && !config.hcaName.empty()) {
        // Adapter and GID were configured by hand; a pinned deployment is left
        // exactly as it is.
        return Status::OK();
    }

    // The route decides which local address faces the store, and the adapter
    // carrying that address is the one whose queue pairs can reach it.
    std::string localAddress = config.localIp;
    if (localAddress.empty() && IsIpv4Literal(remoteIp)) {
        std::string routed;
        std::string routeError;
        const Status routeStatus = ResolveRouteSourceIpv4(remoteIp, port, routed, routeError);
        if (!routeStatus.ok()) {
            // Without a route the link cannot reach the store whatever adapter is
            // picked, so say that instead of falling through to an ambiguity report
            // that blames the store address the operator has no reason to change.
            error = "no route to the store address " + remoteIp + ": " + routeError;
            return Failure(StatusCode::CONNECTION_ERROR, error);
        }
        localAddress = routed;
    }

    const std::uint32_t portFilter = HasAttr("roce_hca_port") ? config.port : 0;
    std::vector<PeerCandidate> candidates;
    Status listed = EnumeratePeerCandidates(config.hcaName, portFilter, candidates, error);
    if (!listed.ok()) { return listed; }

    PeerCandidate chosen;
    Status selected = SelectPeerCandidate(candidates, config.hcaName, portFilter, config.gidIndex,
                                          localAddress, chosen, error);
    if (!selected.ok()) { return selected; }

    config.hcaName = chosen.device;
    config.port = static_cast<std::uint8_t>(chosen.port);
    config.gidIndex = static_cast<int>(chosen.gidIndex);
    if (config.localIp.empty()) { config.localIp = chosen.address; }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::EffectiveConfig(const std::string& localIp, VerbQpConfig& config,
                                                   std::string& error) const
{
    Status built = BuildVerbConfig(localIp, config, error);
    if (!built.ok()) { return built; }

    std::lock_guard<std::mutex> guard(configMutex_);
    if (deviceResolved_) {
        config.hcaName = resolvedConfig_.hcaName;
        config.port = resolvedConfig_.port;
        config.gidIndex = resolvedConfig_.gidIndex;
        if (config.localIp.empty()) { config.localIp = resolvedConfig_.localIp; }
        return Status::OK();
    }
    // A device that BindMemory adopted from a registration is enough for the queue
    // pairs: the adapter, the port and the GID index are the identity, and all
    // three are on the device itself.
    const VerbDevice* open = device_.load(std::memory_order_acquire);
    if (open != nullptr) {
        config.hcaName = open->Name();
        config.port = static_cast<std::uint8_t>(open->Port());
        config.gidIndex = static_cast<int>(open->GidIndex());
    }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::EnsureIdentity(const std::string& peerIp,
                                                  const std::string& localIp, std::uint16_t port,
                                                  std::string& error)
{
    if (device_.load(std::memory_order_acquire) != nullptr) { return Status::OK(); }
    if (!UseVerbsBackend()) {
        // The simulated backend never reaches a NIC, so there is nothing to pick.
        return Status::OK();
    }

    VerbQpConfig config;
    const std::string matchAddress = localIp.empty() ? Attr("roce_local_ip") : localIp;
    Status built = EffectiveConfig(matchAddress, config, error);
    if (!built.ok()) { return built; }

    // An adapter and a GID configured by hand need no route: a pinned deployment
    // is left exactly as it is.
    if (config.gidIndex >= 0 && !config.hcaName.empty()) { return OpenDeviceWith(config, error); }

    std::vector<std::string> endpoints;
    endpoints.reserve(config_.endpoints.size());
    for (const NodeEndpoint& endpoint : config_.endpoints) {
        if (!endpoint.ip.empty()) { endpoints.push_back(endpoint.ip); }
    }
    const std::string peer = SelectResolutionTarget(peerIp, endpoints);
    Status resolved = ResolvePeerDevice(peer, port, config, error);
    if (resolved.ok()) { return OpenDeviceWith(config, error); }

    // The route could not decide: the store is unreachable from this host, or
    // every candidate is ambiguous.  A registration-only provider is exactly the
    // case where another instance in this process already connected, so adopt the
    // device that produced the registrations it is about to bind.
    const std::string resolveError = error;
    Status adopted = AdoptOpenDevice(error);
    if (adopted.ok()) { return adopted; }
    error = resolveError + "; " + error;
    return Failure(resolved.code, error);
}

Status CpuKvOverRoceTransProvider::AdoptOpenDevice(std::string& error)
{
    std::lock_guard<std::mutex> identityGuard(identityMutex_);
    ProcessState& state = ProcessState::Instance();
    DeviceEntry* chosen = nullptr;
    std::string listing;
    {
        std::lock_guard<std::mutex> guard(state.deviceMutex);
        for (const auto& entry : state.devices) {
            if (!listing.empty()) { listing += ", "; }
            listing += entry.second->name + "@" + std::to_string(entry.second->device.GidIndex());
            if (chosen == nullptr) { chosen = entry.second.get(); }
        }
        if (state.devices.size() == 1U) {
            // The entries outlive this provider, so the pointer stays valid.
            device_.store(&chosen->device, std::memory_order_release);
        }
    }
    if (state.devices.empty()) {
        error =
            "no RDMA device is open in this process yet, and none could be resolved from the "
            "configured store address";
        return Failure(StatusCode::NOT_INITIALIZED, error);
    }
    if (device_.load(std::memory_order_acquire) == nullptr) {
        error = "several RDMA devices are in use (" + listing +
                "); set roce_hca_name and roce_gid_index to pick one for this provider, or set "
                "asu_shared_provider=1 so links and registrations share a provider";
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }
    RecordIdentity(chosen->device, std::string());
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::SendFrame(const Link& link,
                                             const std::vector<std::uint8_t>& frame,
                                             std::string& error) const
{
    return SendFrame(link, frame, error, HandshakeTimeout());
}

Status CpuKvOverRoceTransProvider::SendFrame(const Link& link,
                                             const std::vector<std::uint8_t>& frame,
                                             std::string& error, std::uint32_t timeoutMs) const
{
    Status status = link.channel.SendAll(frame.data(), frame.size(), timeoutMs, error);
    if (!status.ok()) {
        error = "send of command " + std::to_string(frame[kWireCmdOffset]) + " failed: " + error;
        return Failure(status.code, error);
    }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::ReceiveFrame(const Link& link, Message& message,
                                                std::string& error) const
{
    std::uint8_t header[kWireHeaderBytes] = {0};
    Status status = link.channel.RecvAll(header, sizeof(header), HandshakeTimeout(), error);
    if (!status.ok()) {
        error = "receive of the message header failed: " + error;
        return Failure(status.code, error);
    }
    std::uint32_t bodyLength = 0;
    if (!PeekBodyLength(header, sizeof(header), bodyLength)) {
        error = "peer sent a truncated message header";
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }
    if (bodyLength > kWireBodyBytes) {
        error = "peer announced a body of " + std::to_string(bodyLength) + " bytes";
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }

    std::vector<std::uint8_t> frame(kWireHeaderBytes + bodyLength, 0U);
    std::memcpy(frame.data(), header, sizeof(header));
    if (bodyLength > 0U) {
        status = link.channel.RecvAll(frame.data() + kWireHeaderBytes, bodyLength,
                                      HandshakeTimeout(), error);
        if (!status.ok()) {
            error = "receive of the message body failed: " + error;
            return Failure(status.code, error);
        }
    }

    std::string decodeError;
    status = DecodeMessage(frame.data(), frame.size(), message, decodeError);
    if (!status.ok()) {
        error = decodeError;
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::ReceiveMessage(const Link& link,
                                                  const std::vector<std::uint8_t>& acceptedCommands,
                                                  Message& message, std::string& error) const
{
    Status status = ReceiveFrame(link, message, error);
    if (!status.ok()) { return status; }
    const bool accepted = std::any_of(acceptedCommands.begin(), acceptedCommands.end(),
                                      [&message](std::uint8_t cmd) { return message.cmd == cmd; });
    if (!accepted) {
        error = "unexpected message command " + std::to_string(message.cmd);
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }
    return Status::OK();
}

namespace {
// Both directions of the capability exchange report a version mismatch the same
// way, so a mixed deployment fails with the same sentence on either side.
std::string CapabilityMismatch(std::uint8_t peerMajor, std::uint8_t peerMinor,
                               const Capabilities& local)
{
    return "peer speaks capability version " + std::to_string(peerMajor) + "." +
           std::to_string(peerMinor) + " while this provider speaks " +
           std::to_string(local.majorVersion) + "." + std::to_string(local.minorVersion);
}
}  // namespace

Status CpuKvOverRoceTransProvider::ExchangeCapabilities(Link& link, std::string& error)
{
    const bool initiator = IsInitiator();

    std::vector<std::uint8_t> frame;
    Message message;

    if (initiator) {
        CapabilityRequest request;
        Status encoded = EncodeCapabilityRequest(request, frame);
        if (!encoded.ok()) {
            error = "failed to encode the capability request";
            return encoded;
        }
        Status sent = SendFrame(link, frame, error);
        if (!sent.ok()) { return sent; }
        Status received = ReceiveMessage(link, {kWireCmdCapability}, message, error);
        if (!received.ok()) { return received; }
        if (!message.capabilityReply) {
            error = "peer answered the capability request with a request";
            return Failure(StatusCode::INVALID_ARGUMENT, error);
        }
        link.peerCapabilities = message.capabilities;
        if (message.capabilities.majorVersion != link.localCapabilities.majorVersion) {
            error = CapabilityMismatch(message.capabilities.majorVersion,
                                       message.capabilities.minorVersion, link.localCapabilities);
            return Failure(StatusCode::INVALID_ARGUMENT, error);
        }
        link.negotiatedCapabilities =
            AdoptCapabilities(link.localCapabilities, link.peerCapabilities);
        return Status::OK();
    }

    Status received = ReceiveMessage(link, {kWireCmdCapability}, message, error);
    if (!received.ok()) { return received; }
    if (message.capabilityReply) {
        error = "peer answered before sending its capability request";
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }
    if (message.requestMajorVersion != link.localCapabilities.majorVersion) {
        // Answering a peer this end cannot speak to would move the failure to
        // the far side and hide which end is out of date.
        error = CapabilityMismatch(message.requestMajorVersion, message.requestMinorVersion,
                                   link.localCapabilities);
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }
    Status encoded = EncodeCapabilityReply(link.localCapabilities, frame);
    if (!encoded.ok()) {
        error = "failed to encode the capability reply";
        return encoded;
    }
    return SendFrame(link, frame, error);
}

Status CpuKvOverRoceTransProvider::ValidateTimeoutAttrs(std::string& error) const
{
    // These used to fall back to their default when they did not parse, so a
    // typo looked like a working configuration while every other knob rejected.
    const char* keys[] = {kAttrConnectTimeout, kAttrHandshakeTimeout};
    for (const char* key : keys) {
        const std::string value = Attr(key);
        if (value.empty()) { continue; }
        std::uint64_t parsed = 0;
        if (!ParseUnsigned(value, parsed)) {
            error = std::string(key) + " '" + value + "' is not a number";
            return Status::Error(StatusCode::INVALID_ARGUMENT, error);
        }
        if (parsed > 0xFFFFFFFFULL) {
            error = std::string(key) + " " + std::to_string(parsed) + " does not fit in 32 bits";
            return Status::Error(StatusCode::INVALID_ARGUMENT, error);
        }
    }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::ValidateCapabilityLimits(std::string& error) const
{
    // These limits travel in 16 bit capability fields. Truncating them would
    // advertise a value the provider cannot keep and would corrupt the handshake
    // silently, so a limit that does not fit is rejected up front.
    constexpr std::uint32_t kMaxCapabilityValue = 0xFFFFU;
    struct Limit {
        const char* name;
        std::size_t value;
    };
    const Limit limits[] = {
        {"max_inflight_tasks",     config_.maxInflightTasks},
        {"asu_batch_store_io_num", config_.batchStoreIoNum },
        {"asu_batch_load_io_num",  config_.batchLoadIoNum  },
        {"asu_query_io_num",       config_.queryIoNum      },
        {"asu_delete_io_num",      config_.deleteIoNum     },
    };
    for (const Limit& limit : limits) {
        if (limit.value > kMaxCapabilityValue) {
            error = std::string(limit.name) + " is " + std::to_string(limit.value) +
                    ", which exceeds the " + std::to_string(kMaxCapabilityValue) +
                    " limit of a capability field";
            return Failure(StatusCode::INVALID_ARGUMENT, error);
        }
    }
    return Status::OK();
}

Capabilities CpuKvOverRoceTransProvider::LocalCapabilities(std::uint32_t qpNum) const
{
    // Every value below fits: the queue pair count is capped by kMaxQpPerLink and
    // CreateConnection rejects limits that do not fit a capability field.
    Capabilities local;
    local.majorVersion = kWireCapabilityMajorVersion;
    local.minorVersion = kWireCapabilityMinorVersion;
    local.queueNum = static_cast<std::uint16_t>(qpNum);
    local.ioqKeyBatch = static_cast<std::uint16_t>(AtLeastOne(config_.maxInflightTasks));
    local.totalKeyBatch = static_cast<std::uint16_t>(AtLeastOne(config_.maxInflightTasks));
    local.storeKeyBatch = static_cast<std::uint16_t>(AtLeastOne(config_.batchStoreIoNum));
    local.retrieveKeyBatch = static_cast<std::uint16_t>(AtLeastOne(config_.batchLoadIoNum));
    local.deleteKeyBatch = static_cast<std::uint16_t>(AtLeastOne(config_.deleteIoNum));
    local.existKeyBatch = static_cast<std::uint16_t>(AtLeastOne(config_.queryIoNum));
    local.keyLength = kKeyLengthBytes;
    return local;
}

Status CpuKvOverRoceTransProvider::CreateQueuePairs(Link& link, std::uint32_t qpNum,
                                                    const std::string& localIp, std::string& error)
{
    link.localQpInfo = QpInfo{};
    // qpNum never exceeds kMaxQpPerLink here, so this byte cannot wrap.
    link.localQpInfo.totalQpNum = static_cast<std::uint8_t>(qpNum);
    link.localQpInfo.mtu = 5;

    if (!UseVerbsBackend()) {
        // Test backend: the protocol runs end to end while the queue pairs are
        // simulated, so the handshake can be exercised without RDMA hardware.
        link.linkPsn = NextPsn();
        link.localQpInfo.startPsn = link.linkPsn;
        for (std::uint32_t index = 0; index < qpNum; ++index) {
            link.localQpInfo.qpn[index] = 0x1000U + index;
        }
        link.linkQpCount = qpNum;
        return Status::OK();
    }

    Status opened = OpenDevice(error);
    if (!opened.ok()) { return opened; }
    VerbQpConfig verbConfig;
    Status built = EffectiveConfig(localIp, verbConfig, error);
    if (!built.ok()) { return built; }
    link.linkPsn = NextPsn();
    link.localQpInfo.startPsn = link.linkPsn;
    for (std::uint32_t index = 0; index < qpNum; ++index) {
        auto qp = std::make_unique<VerbQp>();
        Status created = VerbQp::Create(Device(), verbConfig, *qp, error);
        if (!created.ok()) { return created; }
        link.localQpInfo.qpn[index] = qp->Qpn();
        link.queuePairs.push_back(std::move(qp));
    }
    link.linkQpCount = static_cast<std::uint32_t>(link.queuePairs.size());
    std::memcpy(link.localQpInfo.gid, Device().Gid(), sizeof(link.localQpInfo.gid));
    link.localQpInfo.lid = Device().Lid();
    link.localQpInfo.mtu = Device().MtuCode();
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::ExchangeConnectRequests(Link& link, std::string& error)
{
    const bool initiator = IsInitiator();
    const std::uint8_t cmd = initiator ? kWireCmdConnectRequest : kWireCmdConnectResponse;

    std::vector<std::uint8_t> frame;
    Status encoded = EncodeConnectRequest(cmd, link.localQpInfo, frame);
    if (!encoded.ok()) {
        error = "failed to encode the connect request";
        return encoded;
    }
    Status sent = SendFrame(link, frame, error);
    if (!sent.ok()) { return sent; }

    Message message;
    Status received =
        ReceiveMessage(link, {kWireCmdConnectRequest, kWireCmdConnectResponse}, message, error);
    if (!received.ok()) { return received; }
    if (message.qp.totalQpNum == 0U) {
        error = "peer reported zero queue pairs";
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }
    // Both sides keep the smaller of the two counts, so a store that accepts
    // fewer queue pairs than requested still links successfully.
    const std::uint32_t local = link.localQpInfo.totalQpNum;
    const std::uint32_t remote = message.qp.totalQpNum;
    const std::uint32_t effective = local < remote ? local : remote;
    link.peerQpInfo = message.qp;
    link.linkQpCount = effective;
    if (effective < local) {
        KV_WARN_UNLIMITED(
            "CpuKvOverRoceTransProvider: link queue pair count lowered to {} from the local {} "
            "because the peer accepted {}",
            effective, local, remote);
        TrimQueuePairs(link, effective);
        link.localQpInfo.totalQpNum = static_cast<std::uint8_t>(effective);
    }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::ConnectQueuePairs(Link& link, std::string& error)
{
    if (!UseVerbsBackend()) { return Status::OK(); }
    VerbQpConfig verbConfig;
    Status built = EffectiveConfig(std::string(), verbConfig, error);
    if (!built.ok()) { return built; }
    for (std::size_t index = 0; index < link.queuePairs.size(); ++index) {
        Status connected = link.queuePairs[index]->Connect(
            Device(), verbConfig, link.peerQpInfo, link.peerQpInfo.qpn[index], link.linkPsn, error);
        if (!connected.ok()) {
            error = "queue pair " + std::to_string(index) + ": " + error;
            return connected;
        }
    }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::StartIoConnections(Link& link, std::string& error)
{
    if (!UseVerbsBackend()) { return Status::OK(); }
    VerbQpConfig config;
    Status built = BuildVerbConfig(std::string(), config, error);
    if (!built.ok()) { return built; }
    std::uint32_t receiveDepth =
        config.recvDepth == 0U ? kDefaultReceiveDepth : config.recvDepth;
    // The store may advertise a smaller IO queue depth; the receive ring cannot
    // exceed it, because each outstanding answer claims one of its slots.
    const std::uint32_t advertisedDepth = link.negotiatedCapabilities.ioqDepth;
    if (advertisedDepth != 0U && receiveDepth > advertisedDepth) {
        receiveDepth = advertisedDepth;
    }
    std::uint64_t maxInflightPerQp = 0;
    if (ParseUnsigned(Attr("max_inflight_kv_per_qp"), maxInflightPerQp) && maxInflightPerQp != 0U &&
        receiveDepth > NarrowTimeout(maxInflightPerQp)) {
        receiveDepth = NarrowTimeout(maxInflightPerQp);
    }
    if (receiveDepth > kMaxReceiveDepth) {
        error = "roce_rq_depth is " + std::to_string(receiveDepth) + ", above the supported " +
                std::to_string(kMaxReceiveDepth) + " receive slots";
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }

    link.ioConnections.clear();
    for (auto& queuePair : link.queuePairs) {
        std::unique_ptr<VerbsConnection> connection;
        Status opened =
            VerbsConnection::Open(Device(), *queuePair, receiveDepth, connection, error);
        if (!opened.ok()) {
            // The connections opened so far own receive memory of a link that is
            // about to fail, so they are released before the caller tears it down.
            for (auto& openedConnection : link.ioConnections) {
                if (openedConnection != nullptr) { openedConnection->Shutdown(); }
            }
            link.ioConnections.clear();
            return opened;
        }
        link.ioConnections.push_back(std::move(connection));
    }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::ExchangeConnectDone(Link& link, std::string& error)
{
    std::vector<std::uint8_t> frame;
    Status encoded = EncodeConnectDone(frame);
    if (!encoded.ok()) {
        error = "failed to encode the connect done message";
        return encoded;
    }
    // The connect done message is a one-way notification: the peer does not
    // answer it, so waiting for a frame here would only stall until the
    // handshake timeout expires.
    return SendFrame(link, frame, error);
}

auto CpuKvOverRoceTransProvider::FindLinkPosition(std::uint64_t linkId)
    -> std::vector<std::unique_ptr<Link>>::iterator
{
    return std::find_if(links_.begin(), links_.end(), [linkId](const std::unique_ptr<Link>& link) {
        return link != nullptr && link->id == linkId;
    });
}

void CpuKvOverRoceTransProvider::TeardownLink(Link& link) noexcept
{
    // The data paths own receive memory and completion state, so they are
    // released before the queue pairs behind them go away.
    for (auto& connection : link.ioConnections) {
        if (connection != nullptr) { connection->Shutdown(); }
    }
    link.ioConnections.clear();
    link.queuePairs.clear();
}


Capabilities CpuKvOverRoceTransProvider::AdoptCapabilities(const Capabilities& local,
                                                           const Capabilities& peer)
{
    // The values the store side reported become the connection's operating point.
    Capabilities adopted = peer;
    PreferAdvertised(adopted.queueNum, local.queueNum);
    // The contract hands back at most the requested number of handles, so a
    // store that offers more queue pairs than we asked for is pulled down to
    // the request instead of widening the connection.
    if (peer.queueNum != 0U && peer.queueNum < local.queueNum) {
        KV_WARN_UNLIMITED(
            "CpuKvOverRoceTransProvider: negotiated queue pair count lowered to {} from the "
            "configured {} because the peer advertised {}",
            adopted.queueNum, local.queueNum, peer.queueNum);
    }
    if (adopted.queueNum > local.queueNum) { adopted.queueNum = local.queueNum; }
    PreferAdvertised(adopted.adminqDepth, local.adminqDepth);
    PreferAdvertised(adopted.ioqDepth, local.ioqDepth);
    PreferAdvertised(adopted.ioqKeyBatch, local.ioqKeyBatch);
    PreferAdvertised(adopted.totalKeyBatch, local.totalKeyBatch);
    PreferAdvertised(adopted.srMdts, local.srMdts);
    PreferAdvertised(adopted.bsrMdts, local.bsrMdts);
    PreferAdvertised(adopted.storeKeyBatch, local.storeKeyBatch);
    PreferAdvertised(adopted.retrieveKeyBatch, local.retrieveKeyBatch);
    PreferAdvertised(adopted.existKeyBatch, local.existKeyBatch);
    PreferAdvertised(adopted.deleteKeyBatch, local.deleteKeyBatch);
    PreferAdvertised(adopted.keyLength, local.keyLength);

    // A single link carries at most this many queue pairs on the wire.
    if (adopted.queueNum > kMaxQpPerLink) {
        KV_WARN_UNLIMITED(
            "CpuKvOverRoceTransProvider: negotiated queue pair count lowered to the protocol "
            "maximum {} from {}",
            kMaxQpPerLink, adopted.queueNum);
        adopted.queueNum = static_cast<std::uint16_t>(kMaxQpPerLink);
    }
    return adopted;
}

std::uint32_t CpuKvOverRoceTransProvider::NegotiatedQpNum(const Link& link) const
{
    // AdoptCapabilities() substituted the local wish when the store advertised
    // nothing, so only the protocol ceiling is left to apply.
    const std::uint32_t agreed = link.negotiatedCapabilities.queueNum;
    return agreed > kMaxQpPerLink ? kMaxQpPerLink : agreed;
}

void CpuKvOverRoceTransProvider::TrimQueuePairs(Link& link, std::uint32_t count)
{
    if (link.queuePairs.size() > count) { link.queuePairs.resize(count); }
    for (std::uint32_t index = count; index < kMaxQpPerLink; ++index) {
        link.localQpInfo.qpn[index] = 0U;
    }
    link.linkQpCount = count;
}

Status CpuKvOverRoceTransProvider::CreateConnection(
    const std::string& localIp, const std::string& remoteIp, std::uint32_t port,
    std::uint32_t qpNum, std::uint32_t timeout, std::vector<ConnectionHandle>& connectionHandles)
{
    // The contract requires the handle list to stay empty when the call fails.
    connectionHandles.clear();

    if (qpNum == 0) { return InvalidArgument("qpNum must be greater than zero"); }
    if (qpNum > kMaxQpPerLink) {
        return InvalidArgument("qpNum " + std::to_string(qpNum) +
                               " exceeds the protocol maximum of " + std::to_string(kMaxQpPerLink) +
                               " queue pairs per link");
    }
    if (remoteIp.empty()) { return InvalidArgument("remote IP must not be empty"); }
    if (port == 0 || port > 0xFFFFU) {
        return InvalidArgument("port " + std::to_string(port) + " is out of range");
    }
    const std::string backend = Attr(kAttrQpBackend);
    if (!backend.empty() && backend != kBackendVerbs && backend != kBackendSimulated) {
        return InvalidArgument("unsupported " + std::string(kAttrQpBackend) + " '" + backend +
                               "', expected 'verbs' or 'simulated'");
    }
#if !defined(UCM_ASU_ENABLE_ROCE_PROVIDER)
    if (UseVerbsBackend()) {
        // The stub device layer cannot open a real adapter. Failing here rather
        // than in CreateQueuePairs keeps a mis-built deployment from paying for a
        // TCP handshake and a capability exchange before it hears about it.
        return Failure(
            StatusCode::UNSUPPORTED,
            "the CPU-over-RoCE provider was built without BUILD_KV_CLIENT_PROVIDER_ROCE");
    }
#endif
    std::string limitError;
    Status limits = ValidateCapabilityLimits(limitError);
    if (!limits.ok()) { return Failure(limits.code, limitError); }
    std::string timeoutError;
    Status timeouts = ValidateTimeoutAttrs(timeoutError);
    if (!timeouts.ok()) { return Failure(timeouts.code, timeoutError); }

    // Validate the queue pair knobs and settle the adapter, port and GID before
    // a TCP connection is opened: a bad value would otherwise only surface on
    // the first real problem, and on the simulated backend never at all.  The
    // store address is what lets the route pick the adapter when none was pinned.
    {
        VerbQpConfig checked;
        std::string configError;
        Status built = BuildVerbConfig(localIp, checked, configError);
        if (!built.ok()) { return Failure(built.code, configError); }
        if (UseVerbsBackend()) {
            // The first thing that needs the identity settles it: a link, or the
            // registration that came before it.  Every later call reuses it.
            Status identity =
                EnsureIdentity(remoteIp, localIp, static_cast<std::uint16_t>(port), configError);
            if (!identity.ok()) { return Failure(identity.code, configError); }
        }
    }

    TcpChannel channel;
    Status opened = OpenLink(localIp, remoteIp, port, timeout, channel);
    if (!opened.ok()) { return opened; }

    auto link = std::make_unique<Link>();
    link->channel = std::move(channel);
    link->localCapabilities = LocalCapabilities(qpNum);
    link->negotiatedCapabilities = link->localCapabilities;

    std::string error;
    Status handshake = ExchangeCapabilities(*link, error);
    if (handshake.ok()) {
        // The store side decided how many queue pairs it accepts, so create that
        // many instead of insisting on the requested count.
        handshake = CreateQueuePairs(*link, NegotiatedQpNum(*link), localIp, error);
    }
    if (handshake.ok()) { handshake = ExchangeConnectRequests(*link, error); }
    if (handshake.ok()) { handshake = ConnectQueuePairs(*link, error); }
    if (handshake.ok()) { handshake = ExchangeConnectDone(*link, error); }
    // The data path needs queue pairs in RTS, so it starts once the handshake is
    // through and before the handles are handed out.
    if (handshake.ok()) { handshake = StartIoConnections(*link, error); }
    if (!handshake.ok()) {
        TeardownLink(*link);
        return Failure(handshake.code, "linking with " + remoteIp + ":" + std::to_string(port) +
                                           " failed: " + error);
    }

    std::unique_lock<std::shared_mutex> guard(mutex_);
    link->id = nextLinkId_++;
    const std::uint64_t linkId = link->id;

    connectionHandles.reserve(link->linkQpCount);
    for (std::uint32_t index = 0; index < link->linkQpCount; ++index) {
        const ConnectionHandle handle = MakeHandle(linkId, index);
        handleToLink_.emplace(handle, linkId);
        connectionHandles.push_back(handle);
    }
    links_.push_back(std::move(link));
    return Status::OK();
}

std::vector<Status> CpuKvOverRoceTransProvider::DeleteConnections(
    const std::vector<ConnectionHandle>& connectionHandles)
{
    std::vector<Status> results;
    results.reserve(connectionHandles.size());

    for (const ConnectionHandle handle : connectionHandles) {
        std::uint64_t linkId = 0;
        bool lastHandle = false;
        {
            std::unique_lock<std::shared_mutex> guard(mutex_);
            const auto found = handleToLink_.find(handle);
            if (found == handleToLink_.end()) {
                results.push_back(InvalidArgument("unknown connection handle"));
                continue;
            }
            linkId = found->second;
            handleToLink_.erase(found);
            lastHandle =
                std::none_of(handleToLink_.begin(), handleToLink_.end(),
                             [linkId](const auto& entry) { return entry.second == linkId; });
        }

        if (lastHandle) {
            std::unique_ptr<Link> closing;
            {
                std::unique_lock<std::shared_mutex> guard(mutex_);
                const auto position = FindLinkPosition(linkId);
                if (position != links_.end()) {
                    closing = std::move(*position);
                    links_.erase(position);
                }
            }
            if (closing != nullptr) {
                std::string error;
                std::vector<std::uint8_t> frame;
                if (EncodeDisconnect(frame).ok()) {
                    // The disconnect request is one-way as well: announce the
                    // teardown, then drop the link without waiting for an answer.
                    static_cast<void>(SendFrame(*closing, frame, error, kDisconnectTimeoutMs));
                }
                TeardownLink(*closing);
            }
        }
        results.push_back(Status::OK());
    }
    return results;
}

Status CpuKvOverRoceTransProvider::GetServerCapabilities(ConnectionHandle connectionHandle,
                                                         ServerKvCapabilities& capabilities)
{
    capabilities = ServerKvCapabilities{};
    std::unique_lock<std::shared_mutex> guard(mutex_);
    const auto found = handleToLink_.find(connectionHandle);
    if (found == handleToLink_.end()) { return InvalidArgument("unknown connection handle"); }
    const auto position = FindLinkPosition(found->second);
    if (position == links_.end()) {
        return InvalidArgument("connection handle refers to a closed link");
    }
    const Link& link = **position;
    // Report what the link settled on rather than the raw advertisement: a zero
    // field means the store did not advertise it, and the negotiated copy carries
    // the local value that is actually in force.
    const Capabilities& peer = link.negotiatedCapabilities;
    // The negotiated count, not what the store advertised: it is what the link
    // actually carries, and the caller sizes its channels from the handles.
    capabilities.queueNum = static_cast<std::uint16_t>(link.linkQpCount);
    capabilities.ioQueueDepth = peer.ioqDepth;
    capabilities.ioQueueKeyConcurrency = peer.ioqKeyBatch;
    capabilities.connectionKeyConcurrency = peer.totalKeyBatch;
    capabilities.singleValueMaxBytes = peer.srMdts;
    capabilities.batchValueMaxBytes = peer.bsrMdts;
    capabilities.batchStoreKeys = peer.storeKeyBatch;
    capabilities.batchLoadKeys = peer.retrieveKeyBatch;
    capabilities.deleteKeys = peer.deleteKeyBatch;
    capabilities.queryKeys = peer.existKeyBatch;
    capabilities.keyLength = peer.keyLength;
    capabilities.kvCapabilities = 0;
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::ResolveHandle(ConnectionHandle handle, Link*& link,
                                                 std::uint32_t& qpIndex)
{
    link = nullptr;
    qpIndex = 0;
    const auto found = handleToLink_.find(handle);
    if (found == handleToLink_.end()) { return InvalidArgument("unknown connection handle"); }
    const auto position = FindLinkPosition(found->second);
    if (position == links_.end()) {
        return InvalidArgument("connection handle refers to a closed link");
    }
    const auto raw = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handle));
    const auto encodedIndex = static_cast<std::uint32_t>(raw & kHandleIndexMask);
    if (encodedIndex == 0U) { return InvalidArgument("malformed connection handle"); }
    qpIndex = encodedIndex - 1U;
    link = position->get();
    // The simulated backend creates a queue pair record per handle without a
    // verbs object, so the agreed count is what a handle can address.
    if (qpIndex >= link->linkQpCount) {
        return InvalidArgument("connection handle refers to a queue pair the link does not carry");
    }
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::ResolveSendLkey(std::uintptr_t addr, std::size_t size,
                                                   std::uint32_t& lkey, std::string& error) const
{
    lkey = 0;
    if (addr == 0U || size == 0U) {
        error = "the buffer address and size must not be zero";
        return Failure(StatusCode::INVALID_ARGUMENT, error);
    }

    ProcessState& state = ProcessState::Instance();
    std::lock_guard<std::mutex> guard(state.memoryMutex);
    bool backendMismatch = false;
    bool deviceMismatch = false;
    const MRHandle handle = FindCoveringRegistration(
        addr, size, device_.load(std::memory_order_acquire), backendMismatch, deviceMismatch);
    if (handle == 0) {
        if (backendMismatch) {
            error = "the covering registration was made by the simulated queue pair backend";
            return Failure(StatusCode::UNSUPPORTED, error);
        }
        if (deviceMismatch) {
            error = "the covering registration belongs to another (adapter, port) pair";
            return Failure(StatusCode::UNSUPPORTED, error);
        }
        error = "no registered region of this provider covers the send buffer";
        return Failure(StatusCode::BUFFER_NOT_REGISTERED, error);
    }

    const Registration& registration = state.registrations.at(handle);
    lkey = registration.device != nullptr ? registration.device->Lkey(registration.mr) : 0U;
    if (lkey == 0U) {
        error = "the covering registration has no local key";
        return Failure(StatusCode::BUFFER_NOT_REGISTERED, error);
    }
    return Status::OK();
}

std::vector<Status> CpuKvOverRoceTransProvider::Send(const std::vector<SendIoBatch>& ioBatches,
                                                     std::uint32_t kernelCount,
                                                     std::uint32_t quietCount)
{
    // The CPU posts every request on its own and reaps every completion, so the
    // on-device launch knobs have nothing to configure on this path.
    (void)kernelCount;
    (void)quietCount;

    std::vector<Status> results(ioBatches.size(), Status::OK());
    if (ioBatches.empty()) { return results; }

    // Shared: Send only has to keep the link alive while it posts, so it never
    // excludes the completion loop or another send; only create and teardown
    // take the lock exclusively.
    std::shared_lock<std::shared_mutex> guard(mutex_);
    std::string error;
    for (std::size_t index = 0; index < ioBatches.size(); ++index) {
        const SendIoBatch& batch = ioBatches[index];
        Link* link = nullptr;
        std::uint32_t qpIndex = 0;
        Status status = ResolveHandle(batch.connectionHandle, link, qpIndex);
        if (!status.ok()) { results[index] = status; continue; }
        if (!UseVerbsBackend()) {
            // Without a device there is no completion queue to poll: the simulated
            // backend keeps the handshake testable, not the data path.
            results[index] = Failure(
                StatusCode::UNSUPPORTED,
                "Send needs the verbs queue pair backend; set asu_roce_qp_backend to verbs");
            continue;
        }
        if (batch.sendBuffer == nullptr || batch.flagBuffer == nullptr || batch.len == 0U) {
            results[index] = InvalidArgument(
                "send buffer, flag buffer and length have to be set for every batch");
            continue;
        }
        if (qpIndex >= link->ioConnections.size() || link->ioConnections[qpIndex] == nullptr) {
            results[index] = Failure(StatusCode::NOT_INITIALIZED,
                                     "the queue pair of this handle has no data path");
            continue;
        }

        // The send/response mode needs a request that does not ask for the
        // writeback: the store answers with an RDMA send instead, and the
        // completion is published into the flag buffer by PollCompletion().
        RequestDescription description;
        status = DescribeRequest(batch.sendBuffer, batch.len, description);
        if (!status.ok()) { results[index] = status; continue; }
        if (description.writeback) {
            results[index] = InvalidArgument(
                "the SQE asks for a response writeback; the CPU path needs send_response");
            continue;
        }
        if (batch.opcode != 0U && batch.opcode != description.opcode) {
            results[index] = InvalidArgument("the batch opcode does not match the packed SQE");
            continue;
        }

        std::uint32_t lkey = 0;
        error.clear();
        status = ResolveSendLkey(reinterpret_cast<std::uintptr_t>(batch.sendBuffer), batch.len,
                                 lkey, error);
        if (!status.ok()) { results[index] = Failure(status.code, error); continue; }

        error.clear();
        results[index] = link->ioConnections[qpIndex]->PostRequest(
            batch.sendBuffer, static_cast<std::size_t>(batch.len), lkey, batch.flagBuffer,
            description.cid, description.responseBytes, error);
    }
    return results;
}

void CpuKvOverRoceTransProvider::PollCompletion()
{
    // Shared: publishing answers only reads the link table; a teardown waits for
    // the poll to finish before the queue pairs go away.
    std::shared_lock<std::shared_mutex> guard(mutex_);
    for (auto& link : links_) {
        if (link == nullptr) { continue; }
        for (auto& connection : link->ioConnections) {
            if (connection != nullptr) { connection->PollCompletion(); }
        }
    }
}

Status CpuKvOverRoceTransProvider::RegisterMemory(
    const std::vector<RegisterMemoryDesc>& memoryDescs, std::vector<MRHandle>& mrHandles)
{
    mrHandles.clear();
    if (memoryDescs.empty()) { return InvalidArgument("no memory descriptor was given"); }
    for (const RegisterMemoryDesc& desc : memoryDescs) {
        if (desc.addr == 0) { return InvalidArgument("memory address must not be zero"); }
        if (desc.size == 0) { return InvalidArgument("memory size must not be zero"); }
    }

    ProcessState& state = ProcessState::Instance();
    // The simulated backend has no protection domain to register against; the
    // bookkeeping still runs so the rest of the client path stays identical.
    const bool verbs = UseVerbsBackend();
    if (verbs) {
        std::string openError;
        Status opened = OpenDevice(openError);
        if (!opened.ok()) { return opened; }
    }

    std::vector<MRHandle> handles;
    std::vector<Registration> staged;
    handles.reserve(memoryDescs.size());
    staged.reserve(memoryDescs.size());

    for (const RegisterMemoryDesc& desc : memoryDescs) {
        Registration registration;
        registration.addr = desc.addr;
        registration.size = desc.size;
        registration.memoryType = desc.memoryType;
        registration.owner = this;
        MRHandle handle = 0;
        if (verbs) {
            registration.device = device_.load(std::memory_order_acquire);
            std::uint32_t rkey = 0;
            std::string registerError;
            const Status registered =
                Device().RegisterMemory(reinterpret_cast<void*>(desc.addr), desc.size,
                                        kRegistrationAccess, registration.mr, rkey, registerError);
            if (!registered.ok()) {
                std::string hint;
                if (desc.memoryType == MemType::MEM_DEVICE) {
                    // Host mapped device memory hands us the device alias while the host address
                    // stays valid; the transport is expected to allocate plain host memory for
                    // providers that cannot use the device address space. The label alone says
                    // nothing about the address, so the generic wording stays conditional.
                    hint = desc.localAddr != 0 && desc.localAddr != desc.addr
                               ? "; this region is host mapped device memory, whose device alias "
                                 "cannot be registered; allocate plain host memory for it"
                               : "; registration pins addr as a host address, so host mapped "
                                 "device memory has to be registered through its host address "
                                 "and plain device memory needs peer-memory support on the HCA "
                                 "(nvidia-peermem or the dmabuf support of the driver)";
                }
                std::string ignored;
                for (const Registration& done : staged) {
                    if (done.mr != nullptr && done.device != nullptr) {
                        static_cast<void>(done.device->UnregisterMemory(done.mr, ignored));
                    }
                }
                return Failure(registered.code, "registering " + std::to_string(desc.size) +
                                                    " bytes failed: " + registerError + hint);
            }
            registration.tokenId = rkey;
            handle = static_cast<MRHandle>(reinterpret_cast<std::uintptr_t>(registration.mr));
        } else {
            std::lock_guard<std::mutex> guard(state.memoryMutex);
            handle = state.nextBookkeepingId++;
            registration.tokenId = kSimulatedRkeyBase + static_cast<std::uint32_t>(handle);
        }

        staged.push_back(registration);
        handles.push_back(handle);
    }

    {
        std::lock_guard<std::mutex> guard(state.memoryMutex);
        for (std::size_t index = 0; index < handles.size(); ++index) {
            state.registrations[handles[index]] = staged[index];
        }
    }
    mrHandles = std::move(handles);
    return Status::OK();
}

Status CpuKvOverRoceTransProvider::BindMemory(const std::vector<BindMemoryDesc>& memoryDescs,
                                              std::vector<MRHandle>& mrHandles)
{
    mrHandles.clear();
    if (memoryDescs.empty()) { return InvalidArgument("no memory descriptor was given"); }
    for (const BindMemoryDesc& desc : memoryDescs) {
        if (desc.addr == 0) { return InvalidArgument("memory address must not be zero"); }
        if (desc.size == 0) { return InvalidArgument("memory size must not be zero"); }
    }

    ProcessState& state = ProcessState::Instance();
    std::lock_guard<std::mutex> guard(state.memoryMutex);
    // The process is the memory provider for every region its providers touch:
    // an address is only bindable when some provider in the process registered
    // it and the requested range fits inside that registration.  A token that
    // describes memory registered nowhere cannot be honoured, so it is refused
    // outright instead of being recorded against a stale key.
    std::vector<MRHandle> sources(memoryDescs.size(), 0);
    // A provider that has not opened its device yet may adopt the device of the
    // regions it binds, but only once the whole batch passed: pinning the device
    // on the way to a failure would leave the provider unable to serve the
    // retry, which is the batch the caller actually wants.
    VerbDevice* seeded = device_.load(std::memory_order_acquire);
    for (std::size_t index = 0; index < memoryDescs.size(); ++index) {
        const BindMemoryDesc& desc = memoryDescs[index];
        bool backendMismatch = false;
        bool deviceMismatch = false;
        const MRHandle source =
            FindCoveringRegistration(desc.addr, desc.size, seeded, backendMismatch, deviceMismatch);
        if (source == 0) {
            // A region registered by the simulated backend has no access record,
            // so a verbs provider cannot address it, and the other way round the
            // token of a real region would be replaced by a synthetic one.
            if (backendMismatch) {
                return Failure(StatusCode::UNSUPPORTED,
                               "the covering registration was made with a different queue pair "
                               "backend");
            }
            // The token of a real registration is its rkey, and an rkey is only
            // valid on the device that produced it.
            if (deviceMismatch) {
                const VerbDevice* mine = device_.load(std::memory_order_acquire);
                const std::string used =
                    mine == nullptr ? std::string("no device has been opened for this provider yet")
                                    : "this provider uses " + mine->Name() + "@" +
                                          std::to_string(mine->GidIndex());
                return Failure(StatusCode::UNSUPPORTED,
                               "the covering registration belongs to another adapter (" + used +
                                   "); a token is only valid on the device that produced it");
            }
            return Failure(StatusCode::UNSUPPORTED,
                           "binding memory that this provider did not register is not supported");
        }
        const Registration& covering = state.registrations.at(source);
        // Every descriptor of the batch is checked against the same device, so a
        // batch that spans two adapters fails instead of pinning one of them.
        if (seeded == nullptr && covering.device != nullptr) {
            seeded = const_cast<VerbDevice*>(covering.device);
        }
        sources[index] = source;
    }

    // Commit the adopted device only now that every descriptor passed.
    if (seeded != nullptr && device_.load(std::memory_order_acquire) == nullptr) {
        std::lock_guard<std::mutex> identityGuard(identityMutex_);
        VerbDevice* expected = nullptr;
        if (!device_.compare_exchange_strong(expected, seeded, std::memory_order_acq_rel)) {
            if (expected != seeded) {
                return Failure(StatusCode::UNSUPPORTED,
                               "the covering registrations belong to another (adapter, port) pair");
            }
        }
        // Adopting the device also fixes the identity: the registrations this
        // provider binds only produce tokens on that one adapter.
        RecordIdentity(*seeded, std::string());
    }

    // The token travels through untouched, so GetMemTokenId() on the returned
    // handle reports exactly what the caller passed in, which is what the
    // client verifies once the call returns.
    mrHandles.reserve(memoryDescs.size());
    for (std::size_t index = 0; index < memoryDescs.size(); ++index) {
        const BindMemoryDesc& desc = memoryDescs[index];
        Registration registration;
        registration.addr = desc.addr;
        registration.size = desc.size;
        registration.tokenId = desc.tokenId;
        registration.source = sources[index];
        registration.owner = this;
        // A binding describes the very region the source registration owns, so it
        // carries the address space of that region as well.
        registration.memoryType = state.registrations.at(sources[index]).memoryType;
        const MRHandle handle = state.nextBookkeepingId++;
        state.registrations[handle] = registration;
        mrHandles.push_back(handle);
    }
    return Status::OK();
}

MRHandle CpuKvOverRoceTransProvider::FindCoveringRegistration(std::uintptr_t addr, std::size_t size,
                                                              const VerbDevice* device,
                                                              bool& backendMismatch,
                                                              bool& deviceMismatch) const
{
    backendMismatch = false;
    deviceMismatch = false;
    const bool verbs = UseVerbsBackend();
    MRHandle adoptable = 0;
    for (const auto& entry : ProcessState::Instance().registrations) {
        const Registration& registration = entry.second;
        // A binding is not a registration: only entries created by
        // RegisterMemory() can cover another range.
        if (registration.source != 0) { continue; }
        // Containment without the overflow `addr + size` would risk.
        if (addr < registration.addr || size > registration.size ||
            addr - registration.addr > registration.size - size) {
            continue;
        }
        // A simulated region has no access record and a real one only has one on
        // its own device, so a registration of the other backend cannot be used
        // whatever the addresses say.
        if ((registration.mr != nullptr) != verbs) {
            backendMismatch = true;
            continue;
        }
        if (registration.device != device) {
            // Usable only when this provider has not fixed its own device yet;
            // otherwise it belongs to another (adapter, port) pair.
            if (device == nullptr) {
                if (adoptable == 0) { adoptable = entry.first; }
            } else {
                deviceMismatch = true;
            }
            continue;
        }
        return entry.first;
    }
    return adoptable;
}

std::vector<Status> CpuKvOverRoceTransProvider::UnregisterMemory(
    const std::vector<UnregisterMemoryDesc>& memoryDescs)
{
    std::vector<Status> results;
    results.reserve(memoryDescs.size());
    ProcessState& state = ProcessState::Instance();
    for (const UnregisterMemoryDesc& desc : memoryDescs) {
        Registration registration;
        {
            std::lock_guard<std::mutex> guard(state.memoryMutex);
            const auto entry = state.registrations.find(desc.mrHandle);
            if (entry == state.registrations.end()) {
                results.push_back(InvalidArgument("unknown memory registration handle"));
                continue;
            }
            // Another provider may be using this region right now, so only the
            // provider that registered it may take it away.
            if (entry->second.owner != this) {
                results.push_back(
                    InvalidArgument("memory registration belongs to another provider"));
                continue;
            }
            registration = entry->second;
            // Claim the entry before dropping the lock: a second thread that
            // unregisters the same handle then sees an unknown handle instead
            // of deregistering the same memory twice.
            state.registrations.erase(entry);
        }
        if (registration.mr != nullptr) {
            std::string releaseError;
            const Status released =
                registration.device == nullptr
                    ? Status::Error(StatusCode::INVALID_ARGUMENT,
                                    "the memory region does not belong to a device")
                    : registration.device->UnregisterMemory(registration.mr, releaseError);
            if (!released.ok()) {
                std::lock_guard<std::mutex> guard(state.memoryMutex);
                // Roll the claim back so the caller can retry the release.
                state.registrations[desc.mrHandle] = registration;
                results.push_back(
                    Failure(released.code, "unregistering the memory failed: " + releaseError));
                continue;
            }
        }
        {
            std::lock_guard<std::mutex> guard(state.memoryMutex);
            // A binding is only meaningful while the registration it points at
            // exists, so it retires together with it.
            for (auto binding = state.registrations.begin();
                 binding != state.registrations.end();) {
                if (binding->second.source == desc.mrHandle) {
                    binding = state.registrations.erase(binding);
                } else {
                    ++binding;
                }
            }
        }
        results.push_back(Status::OK());
    }
    return results;
}

Status CpuKvOverRoceTransProvider::AllocThread(std::uint32_t threadNum,
                                               const std::vector<std::uint32_t>& notifyNumPerThread,
                                               std::vector<ThreadHandle>& threads)
{
    (void)threadNum;
    (void)notifyNumPerThread;
    // The data path is reaped by the transport's completion loop, so there is no
    // SDK thread to hand out.  Reporting success keeps the client code path
    // identical to the other providers.
    threads.clear();
    return Status::OK();
}

std::vector<Status> CpuKvOverRoceTransProvider::FreeThread(const std::vector<ThreadHandle>& threads)
{
    (void)threads;
    return std::vector<Status>(threads.size(), Status::OK());
}

Status CpuKvOverRoceTransProvider::GetMemTokenId(MRHandle mrHandle, std::uint32_t& tokenId)
{
    tokenId = 0;
    ProcessState& state = ProcessState::Instance();
    std::lock_guard<std::mutex> guard(state.memoryMutex);
    const auto entry = state.registrations.find(mrHandle);
    if (entry == state.registrations.end()) {
        return InvalidArgument("unknown memory registration handle");
    }
    // The remote key is what the peer needs; the local lkey is not exported.
    tokenId = entry->second.tokenId;
    return Status::OK();
}

std::size_t CpuKvOverRoceTransProvider::ConnectionCount() const
{
    std::unique_lock<std::shared_mutex> guard(mutex_);
    return links_.size();
}

std::size_t CpuKvOverRoceTransProvider::HandleCount() const
{
    std::unique_lock<std::shared_mutex> guard(mutex_);
    return handleToLink_.size();
}

const char* CpuKvOverRoceTransProvider::Name() const noexcept { return kProviderName; }

const TransportConfig& CpuKvOverRoceTransProvider::Config() const noexcept { return config_; }

std::shared_ptr<TransProvider> CreateCpuKvOverRoceTransProvider(const TransportConfig& config)
{
    return std::make_shared<CpuKvOverRoceTransProvider>(config);
}

}  // namespace roce
}  // namespace kv
