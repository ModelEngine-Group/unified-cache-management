// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#include "kvclient/view_manager.h"
#include "test_check.h"

using namespace kvclient;

int main()
{
    auto exchange = std::make_unique<LocalViewExchange>();
    auto& local = *exchange;
    ViewManager views(std::move(exchange));
    ViewConfig config{};
    config.mode = ViewMode::Static;
    config.role = ViewRole::Master;
    config.virtualNodes = 4;
    config.staticView.nodeViews[10] = {10, Target::M900, 1, {}, NodeState::Up, {{}}};
    config.staticView.kvnsViews[42] = {10};
    REQUIRE(views.Init(config).ok());
    REQUIRE(views.Start().ok());
    SharedView copy{};
    REQUIRE(local.Read(copy).ok());
    REQUIRE(copy.view.kvnsViews.at(42) == std::vector<NodeId>{10});
    copy.view.nodeViews.clear();
    REQUIRE(local.Read(copy).ok() && copy.view.nodeViews.count(10) == 1);
    REQUIRE(views.Stop().ok());
}
