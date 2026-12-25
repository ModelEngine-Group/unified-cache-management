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

#include "detail/Process.h"
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <string_view>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>

namespace ucm::kv::simulator::detail {
fs::path resources() { return fs::read_symlink("/proc/self/exe").parent_path(); }
using namespace std::chrono;
using Clock = steady_clock;

Directory::Directory()
{
    auto pattern = (fs::temp_directory_path() / "kv-sim-XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("Cannot create private directory");
    path = fs::absolute(pattern);
}

Directory::~Directory()
{
    std::error_code ec;
    fs::remove_all(path, ec);
}

void sendPacket(int fd, const Json& value)
{
    auto s = value.dump();
    if (send(fd, s.data(), s.size(), MSG_NOSIGNAL | MSG_DONTWAIT) != ssize_t(s.size()))
        throw std::runtime_error("Failed to send request or reply");
}

Json receivePacket(int fd, double seconds)
{
    pollfd p{fd, POLLIN, 0};
    if (poll(&p, 1, seconds < 0 ? -1 : int(seconds * 1000)) <= 0)
        throw std::runtime_error("Request timed out or interrupted");
    std::string data(192 * 1024, 0);
    auto n = recv(fd, data.data(), data.size(), MSG_TRUNC);
    if (n == 0) return nullptr;
    if (n < 0 || size_t(n) > data.size()) throw std::runtime_error("Invalid packet size");
    data.resize(n);
    return Json::parse(data);
}

// Membership threads may fork concurrently. All sockets are close-on-exec
// except the private endpoint explicitly handed to one worker.
Process::Process(const fs::path& root, const std::string& label, std::vector<std::string> args,
                 double shutdown, bool worker)
    : grace(shutdown), isWorker(worker)
{
    auto cwd = worker ? root / label : root;
    if (worker) fs::create_directory(cwd);
    auto log = cwd / (label + ".log");
    int pair[2];
    if (socketpair(AF_UNIX, (worker ? SOCK_SEQPACKET : SOCK_STREAM) | SOCK_CLOEXEC, 0, pair))
        throw std::runtime_error("socketpair failed");
    // Use the shell only for PATH lookup of bare executable names.
    if (args.at(0).find('/') == std::string::npos)
        args.insert(args.begin(), {"/bin/sh", "-c", "exec \"$@\"", "sh"});
    if (worker) args.push_back(std::to_string(pair[1]));
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    // Build the environment before fork. Do not call setenv or stdio in the child.
    std::string home = "HOME=" + root.string();
    std::vector<char*> env{home.data()};
    for (auto entry = environ; *entry; ++entry)
        if (std::string_view(*entry).substr(0, 5) != "HOME=") env.push_back(*entry);
    env.push_back(nullptr);
    auto owner = getpid();
    id = fork();
    if (id == 0) {
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != owner) _exit(125);
        setpgid(0, 0);
        close(pair[0]);
        int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (fd < 0 || chdir(cwd.c_str()) || dup2(fd, STDERR_FILENO) < 0 ||
            dup2(worker ? fd : pair[1], STDOUT_FILENO) < 0)
            _exit(126);
        close(fd);
        if (worker && fcntl(pair[1], F_SETFD, 0) < 0) _exit(126);
        int input = open("/dev/null", O_RDONLY);
        if (input < 0 || dup2(input, STDIN_FILENO) < 0) _exit(126);
        if (input != STDIN_FILENO) close(input);
        execve(argv[0], argv.data(), env.data());
        _exit(127);
    }
    close(pair[1]);
    if (id < 0) {
        close(pair[0]);
        throw std::runtime_error("fork failed");
    }
    setpgid(id, id);
    channel = pair[0];
}

bool Process::running()
{
    if (id < 0) return false;
    auto rc = waitpid(id, &status, WNOHANG);
    if (rc == id || (rc < 0 && errno == ECHILD)) id = -1;
    return id > 0;
}

void Process::Signal(int signal)
{
    if (!running()) throw std::logic_error("Worker exited");
    if (kill(id, signal) != 0)
        throw std::system_error(errno, std::generic_category(), "Signal worker");
}

bool Process::wait(double seconds)
{
    auto deadline = Clock::now() + duration<double>(seconds);
    while (running()) {
        if (Clock::now() >= deadline) return false;
        std::this_thread::sleep_for(milliseconds(10));
    }
    return true;
}

Process::~Process()
{
    close(channel);
    if (!wait(isWorker ? grace : 0.1)) {
        kill(-id, SIGTERM);
        if (!wait(grace)) {
            kill(-id, SIGKILL);
            while (waitpid(id, nullptr, 0) < 0 && errno == EINTR) {}
        }
    }
}

std::string Process::output(double seconds)
{
    auto deadline = Clock::now() + duration<double>(seconds);
    std::string result;
    char buf[8192];
    for (;;) {
        auto left = duration_cast<milliseconds>(deadline - Clock::now()).count();
        pollfd p{channel, POLLIN, 0};
        if (left <= 0 || poll(&p, 1, left) <= 0) throw std::runtime_error("Command timeout");
        auto n = read(channel, buf, sizeof buf);
        if (n == 0) break;
        if (n < 0) throw std::runtime_error("Command output failed");
        result.append(buf, n);
    }
    if (!wait(duration<double>(deadline - Clock::now()).count()) || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0)
        throw std::runtime_error("Command failed");
    while (!result.empty() && isspace((unsigned char)result.back())) result.pop_back();
    return result;
}

Json Process::call(const Json& request, double seconds)
{
    if (!running()) throw std::runtime_error("Worker exited");
    Json response;
    try {
        sendPacket(channel, request);
        response = receivePacket(channel, seconds);
        if (response.is_null()) throw std::runtime_error("Worker disconnected");
    } catch (...) {
        // Never let a late callback satisfy a later request.
        ::shutdown(channel, SHUT_RDWR);
        if (running()) kill(id, SIGKILL);
        throw;
    }
    if (response.contains("error"))
        throw std::runtime_error(response.at("error").get<std::string>());
    return response.at("result");
}

}  // namespace ucm::kv::simulator::detail
