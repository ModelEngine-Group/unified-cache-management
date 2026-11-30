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
#include "roce_route.h"
#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace kv {
namespace roce {
namespace {

Status Fail(StatusCode code, const std::string& message) { return Status::Error(code, message); }

}  // namespace

bool IsIpv4Literal(const std::string& text)
{
    in_addr address{};
    return inet_pton(AF_INET, text.c_str(), &address) == 1;
}

Status ResolveRouteSourceIpv4(const std::string& remoteIp, std::uint16_t port,
                              std::string& sourceIpv4, std::string& error)
{
    sourceIpv4.clear();
    if (!IsIpv4Literal(remoteIp)) {
        error = "'" + remoteIp + "' is not an IPv4 address";
        return Fail(StatusCode::INVALID_ARGUMENT, error);
    }

    const int fd = ::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        error = std::string("socket: ") + std::strerror(errno);
        return Fail(StatusCode::IO_ERROR, error);
    }

    sockaddr_in remote{};
    remote.sin_family = AF_INET;
    // The port only steers the route lookup; any port works, so use the one the
    // caller will really connect to and fall back to a fixed one when it is 0.
    remote.sin_port = htons(port == 0 ? 1 : port);
    if (inet_pton(AF_INET, remoteIp.c_str(), &remote.sin_addr) != 1) {
        ::close(fd);
        error = "'" + remoteIp + "' is not an IPv4 address";
        return Fail(StatusCode::INVALID_ARGUMENT, error);
    }

    // connect() on a datagram socket only installs the peer and asks the
    // routing table for a source address; it sends nothing.
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&remote), sizeof(remote)) != 0) {
        const std::string reason = std::strerror(errno);
        ::close(fd);
        error = "the host has no route to " + remoteIp + ": " + reason;
        return Fail(StatusCode::CONNECTION_ERROR, error);
    }

    sockaddr_in local{};
    socklen_t length = sizeof(local);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&local), &length) != 0) {
        const std::string reason = std::strerror(errno);
        ::close(fd);
        error = std::string("getsockname: ") + reason;
        return Fail(StatusCode::IO_ERROR, error);
    }
    ::close(fd);

    char text[INET_ADDRSTRLEN] = {0};
    if (inet_ntop(AF_INET, &local.sin_addr, text, sizeof(text)) == nullptr) {
        error = "could not format the local address the route picked";
        return Fail(StatusCode::IO_ERROR, error);
    }
    sourceIpv4 = text;
    return Status::OK();
}

}  // namespace roce
}  // namespace kv
