/* 模型页多设备页签的目录高亮接管
 *
 * 背景：设备页签（A2/A3/A5/H100）中，仅 A2 页签的步骤标题使用 Markdown 标题
 * （生成右侧目录），其余页签使用无 id 的等价 <h2> 避免目录重复。
 * Material 内置 scrollspy 只观察带 id 的标题，隐藏页签面板观察不到，
 * 因此切到其他页签时目录不会高亮。
 *
 * 本脚本仅在满足以下条件的页面接管目录高亮：
 *   每个目录项都能在正文找到 >= 2 个同名 <h2>（多页签重复步骤结构）。
 * 接管后：
 *   - 滚动任意页签，目录按当前可见步骤高亮（含 passed 渐隐，观感与原生一致）
 *   - 点击目录项平滑滚动到当前页签中的对应步骤
 *   - 第 5 节（性能测试数据）目录项跟随页签：当前模型页签没有该章节时隐藏，
 *     避免目录与正文不对应
 * 其他页面不受影响，保持原生行为。
 */

(function () {
  "use strict";

  var HEADER_OFFSET = 120; /* 粘性头部 + 页签栏高度 */

  function run() {
    var sidebar = document.querySelector(".md-sidebar--secondary");
    if (!sidebar) return;
    var links = [].slice.call(sidebar.querySelectorAll(".md-nav__link[href^='#']"));
    if (!links.length) return;
    var article = document.querySelector(".md-content__inner");
    if (!article) return;

    var labels = links.map(function (a) {
      var el = a.querySelector(".md-ellipsis") || a;
      return el.textContent.trim();
    });

    function collect() {
      /* 设备页签内的步骤标题可能降级为 <h3>（如 A5 页签内分多个模型小节），
         因此同时匹配 h2 与 h3 */
      var h2s = [].slice.call(article.querySelectorAll("h2, h3"));
      return labels.map(function (label) {
        return h2s.filter(function (h) {
          /* Markdown 生成的标题末尾带 a.headerlink（¶ 永久链接），
             比较前先从副本中移除，避免 textContent 对不上目录文案 */
          var copy = h.cloneNode(true);
          var permalink = copy.querySelector("a.headerlink");
          if (permalink) permalink.remove();
          return copy.textContent.trim() === label;
        });
      });
    }

    var groups = collect();

    /* 非目标页面（每个目录项只有 1 个同名标题）→ 不接管 */
    if (groups.some(function (g) { return g.length < 2; })) return;

    /* 让内置 scrollspy 失效：把带 id 的步骤标题替换为无 id 克隆，
       内置已缓存的元素引用脱离文档，不会再产生 IntersectionObserver 事件 */
    groups.forEach(function (g) {
      g.forEach(function (h) {
        if (h.id) {
          var clone = h.cloneNode(true);
          clone.removeAttribute("id");
          var permalink = clone.querySelector("a.headerlink");
          if (permalink) permalink.remove();
          h.parentNode.replaceChild(clone, h);
        }
      });
    });
    groups = collect();

    var current = -2; /* -2 表示尚未初始化 */

    /* 第 5 节（性能测试数据）目录项的下标；并非每个模型页签都有该章节 */
    var idx5 = -1;
    labels.forEach(function (label, i) {
      if (idx5 < 0 && /^5\./.test(label)) idx5 = i;
    });

    function visible(el) {
      return !!(el.offsetParent || el.getClientRects().length);
    }

    function setState(idx) {
      if (idx === current) return;
      current = idx;
      links.forEach(function (a, i) {
        a.classList.toggle("md-nav__link--active", i === idx);
        a.classList.toggle("md-nav__link--passed", idx > -1 && i < idx);
      });
      /* 目录跟随：当前项保持在侧栏可视区域内 */
      if (idx > -1) {
        var a = links[idx];
        var wrap = a.closest(".md-sidebar__scrollwrap");
        if (wrap) {
          var top = a.offsetTop - wrap.offsetTop;
          if (top < wrap.scrollTop || top + a.clientHeight > wrap.scrollTop + wrap.clientHeight) {
            wrap.scrollTop = top - (wrap.clientHeight - a.clientHeight) / 2;
          }
        }
      }
    }

    function recompute() {
      var best = -1;
      for (var i = 0; i < groups.length; i++) {
        for (var j = 0; j < groups[i].length; j++) {
          var h = groups[i][j];
          if (visible(h) && h.getBoundingClientRect().top <= HEADER_OFFSET) {
            best = i; /* 同名标题在隐藏页签中不可见；可见的那份按文档顺序取最后一个满足条件的组 */
          }
        }
      }
      setState(best);
      /* 第 5 节目录项跟随当前页签：当前可见页签没有测试数据章节时隐藏该目录项 */
      if (idx5 > -1) {
        var has5 = false;
        for (var k = 0; k < groups[idx5].length; k++) {
          if (visible(groups[idx5][k])) {
            has5 = true;
            break;
          }
        }
        links[idx5].parentNode.style.display = has5 ? "" : "none";
      }
    }

    /* 滚动 → rAF 节流重算（rAF 晚于内置逻辑的微任务，保证最终状态正确） */
    var pending = false;
    function schedule() {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () {
        pending = false;
        recompute();
      });
    }
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule, { passive: true });

    /* 页签切换 → 立即重算 + 延迟兜底 */
    document.addEventListener("change", function (ev) {
      if (ev.target && ev.target.matches && ev.target.matches(".tabbed-set input")) {
        schedule();
        window.setTimeout(schedule, 120);
      }
    });

    /* 点击目录 → 滚动到当前页签中的对应步骤；当前页签没有时先激活对应页签 */
    links.forEach(function (a, i) {
      a.addEventListener("click", function (ev) {
        /* 同名步骤可能在一个页签内出现多次（如 A5 页签内分多个模型小节）；
           优先选择距当前阅读位置最近的可见标题，避免跳到另一节的同名步骤 */
        var target = null;
        var bestDist = Infinity;
        for (var j = 0; j < groups[i].length; j++) {
          var h = groups[i][j];
          if (!visible(h)) continue;
          var dist = Math.abs(h.getBoundingClientRect().top - HEADER_OFFSET);
          if (dist < bestDist) {
            bestDist = dist;
            target = h;
          }
        }
        if (!target) {
          for (var k = 0; k < groups[i].length; k++) {
            var h = groups[i][k];
            var set = h.closest(".tabbed-set");
            var block = h.closest(".tabbed-block");
            if (set && block) {
              var idx = [].indexOf.call(block.parentNode.children, block);
              var input = set.querySelectorAll("input")[idx];
              if (input) {
                input.checked = true;
                target = h;
                break;
              }
            }
          }
        }
        if (target) {
          ev.preventDefault();
          window.scrollTo({
            top: target.getBoundingClientRect().top + window.pageYOffset - HEADER_OFFSET + 8,
            behavior: "smooth"
          });
          setState(i);
          schedule();
        }
      });
    });

    recompute();
  }

  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(run);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", run);
  } else {
    run();
  }
})();
