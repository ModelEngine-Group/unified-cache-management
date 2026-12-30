/* 左侧目录默认按层级展开
 *
 * Material 只预展开当前页面所在路径（服务端给对应 checkbox 加 checked），
 * 其他分组默认折叠。这里在首次渲染后把指定层级以内的分组勾选展开，
 * 让左侧目录直接看到完整的分类树；更深的层级保持折叠，仍可手动点开。
 *
 * 层级对应 <nav data-md-level="N">：展开 N <= NAV_EXPAND_LEVEL 的分组，
 * 即默认可见到第 NAV_EXPAND_LEVEL + 1 层。当前值 2 展开到模型系列
 * （GLM、Qwen 等），具体模型页保持折叠；当前页路径由 Material 服务端
 * 预展开，不受此值影响。
 */
(function () {
  "use strict";

  var NAV_EXPAND_LEVEL = 2;

  function run() {
    var nav = document.querySelector(".md-sidebar--primary .md-nav--primary");
    if (!nav) return;

    var toggles = nav.querySelectorAll(".md-nav__toggle");
    for (var i = 0; i < toggles.length; i++) {
      var toggle = toggles[i];
      var item = toggle.parentElement;
      if (!item || !item.classList.contains("md-nav__item--nested")) continue;
      var parentNav = item.closest(".md-nav");
      var level = parentNav
        ? parseInt(parentNav.getAttribute("data-md-level") || "0", 10)
        : 0;
      if (level <= NAV_EXPAND_LEVEL) toggle.checked = true;
    }
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", run);
    } else {
      run();
    }
    if (typeof document$ !== "undefined") document$.subscribe(run);
  }
})();
