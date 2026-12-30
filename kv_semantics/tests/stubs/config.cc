// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "config.h"
#include "kv_client_instance.h"

namespace kvclient {

// Isolated tests use the in-memory defaults and one fixed destination. No config file IO.
Status ParseConfig(const kv::KvClientConfig& config, RuntimeConfig& out)
{
    out = {};
    const auto mode = config.attrs.find("view.mode");
    if (mode != config.attrs.end() && mode->second == "1") { out.view.mode = ViewMode::Dynamic; }
    auto& node = out.view.staticView.nodeViews[10];
    node.nodeId = 10;
    node.state = NodeState::Up;
    out.view.staticView.kvnsViews[42] = {node.nodeId};
    out.view.virtualNodes = 1;
    return Status::OK();
}
Status ReadSgeGroupCapacity(const kv::KvClientConfig&, IoLimits& limits)
{
    limits.sgesPerGroup = IoLimits{}.sgesPerGroup;
    return Status::OK();
}
}  // namespace kvclient

namespace kv {
Status KvClientConfig::LoadFromFile(const std::string&, KvClientConfig&)
{
    return {StatusCode::UNSUPPORTED, {}};
}
Status Init(const std::string&, const std::string&) { return {StatusCode::UNSUPPORTED, {}}; }
}  // namespace kv
