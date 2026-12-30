// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "kvclient/base.h"

#ifdef __linux__
#include <cstdio>
#include <sched.h>
#include <unistd.h>
#endif

namespace kvclient {

// Respect the process CPU mask, including restrictions imposed by a container.
inline Status NumaAffinity(std::int32_t node, std::size_t ordinal, bool bind)
{
    if (node == -1) { return Status::OK(); }
#ifdef __linux__
    cpu_set_t permitted;
    if (sched_getaffinity(0, sizeof(permitted), &permitted) != 0) {
        return {StatusCode::INTERNAL_ERROR, {}};
    }
    int candidates[CPU_SETSIZE];
    std::size_t count = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &permitted)) { continue; }
        char path[96];
        std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpu%d", node, cpu);
        if (access(path, F_OK) == 0) { candidates[count++] = cpu; }
    }
    if (!count) { return {StatusCode::INVALID_ARGUMENT, {}}; }
    if (bind) {
        cpu_set_t selected;
        CPU_ZERO(&selected);
        CPU_SET(candidates[ordinal % count], &selected);
        if (sched_setaffinity(0, sizeof(selected), &selected) != 0) {
            return {StatusCode::INTERNAL_ERROR, {}};
        }
    }
    return Status::OK();
#else
    (void)ordinal;
    (void)bind;
    return {StatusCode::UNSUPPORTED, {}};
#endif
}

inline Status CheckNuma(std::int32_t node) { return NumaAffinity(node, 0, false); }
inline Status BindNuma(std::int32_t node, std::size_t ordinal)
{
    return NumaAffinity(node, ordinal, true);
}

}  // namespace kvclient
