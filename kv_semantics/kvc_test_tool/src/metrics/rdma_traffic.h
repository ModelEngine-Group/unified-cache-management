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

#include <cstdint>
#include <string>

/**
 * RDMA 网卡计数器读取器（/sys/class/infiniband/<dev>/ports/<n>/counters 的
 * port_xmit_data / port_rcv_data）。计数器单位为 4 字节块，读取时换算为字节。
 * 计数为机器级网卡累计（整卡口径，非按进程划分）；sysfs 缺失（CPU / FAKE 环境）
 * 时构造失败，调用方降级跳过全部 RDMA 输出。
 */
class RdmaTrafficSource {
public:
    /** root 下首个设备名；无 RDMA 设备返回空串 */
    static std::string DetectDevice(const std::string &root = "/sys/class/infiniband");

    RdmaTrafficSource() = default;  // 无效空源；Start 时经带参构造赋值

    /**
     * @param device 设备名（如 mlx5_0）；空串时自动探测
     * @param port 网卡端口号（从 1 起）
     * @param err 构造失败原因（无效 / 不可读时写回）
     * @param root sysfs 根路径，默认真实路径；测试可注入伪 sysfs
     */
    RdmaTrafficSource(const std::string &device, int port, std::string *err,
                      const std::string &root = "/sys/class/infiniband");

    bool Valid() const { return valid_; }
    const std::string &Device() const { return device_; }

    /** 读当前收发累计字节；失败返回 false（设备热移除等，调用方跳过本窗口） */
    bool ReadCounters(std::uint64_t &xmitBytes, std::uint64_t &rcvBytes) const;

private:
    std::string device_;
    std::string counterDir_;
    bool valid_{false};
};
