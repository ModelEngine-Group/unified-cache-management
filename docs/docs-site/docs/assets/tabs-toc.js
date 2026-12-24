// Activate the content tab that contains a hash-linked heading, then scroll to it.
// Material's content tabs do not switch panels when navigating to an anchor
// inside an inactive tab (e.g. a TOC entry for another tab's section).
//
// The page TOC is additionally scoped to the active tabs: an entry whose
// target heading lives inside an unselected tab (at any nesting level) is
// hidden until that tab is selected.
(function () {
  // Pair the configuration and launch panels within the same model.
  function syncIntegration(target) {
    var match = target.id.match(/^(h100-.+?)(-config)?-(hicache|linker)$/);
    if (!match) return;
    var peerId = match[1] + (match[2] ? "-" : "-config-") + match[3];
    var peer = document.getElementById(peerId);
    if (peer) activateTabsFor(peer);
  }

  document.addEventListener("change", function (event) {
    var input = event.target;
    if (!input.matches(".tabbed-set > input[type=radio]:checked")) return;
    var tabs = input.parentElement;
    var index = Array.from(tabs.querySelectorAll(":scope > input[type=radio]")).indexOf(input);
    var block = tabs.querySelectorAll(":scope > .tabbed-content > .tabbed-block")[index];
    var anchor = block && block.querySelector(":scope > p > span[id]");
    if (anchor) syncIntegration(anchor);
  });

  "use strict";

  function tabBlocks(set) {
    return set.querySelectorAll(":scope > .tabbed-content > .tabbed-block");
  }

  function tabInputs(set) {
    return set.querySelectorAll(":scope > input[type=radio]");
  }

  function activateTabsFor(target) {
    var el = target;
    while (el && el !== document.body) {
      if (el.classList && el.classList.contains("tabbed-set")) {
        var blocks = tabBlocks(el);
        var inputs = tabInputs(el);
        for (var i = 0; i < blocks.length && i < inputs.length; i++) {
          if (blocks[i].contains(target) && !inputs[i].checked) {
            inputs[i].checked = true;
            inputs[i].dispatchEvent(new Event("change", { bubbles: true }));
          }
        }
      }
      el = el.parentElement;
    }
  }

  // A heading belongs to the visible page only when every enclosing
  // tabbed-set shows the block that contains it and no ancestor
  // Model Tour variant block is hidden.
  function isInsideActiveTabs(target) {
    if (target && target.closest && target.closest(".ucm-variant[hidden]")) {
      return false;
    }
    var el = target;
    while (el && el !== document.body) {
      if (el.classList && el.classList.contains("tabbed-set")) {
        var blocks = tabBlocks(el);
        var inputs = tabInputs(el);
        var active = false;
        for (var i = 0; i < blocks.length && i < inputs.length; i++) {
          if (blocks[i].contains(target) && inputs[i].checked) {
            active = true;
            break;
          }
        }
        if (!active) {
          return false;
        }
      }
      el = el.parentElement;
    }
    return true;
  }

  function linkTarget(link) {
    var href = link.getAttribute("href") || "";
    if (href.charAt(0) !== "#") {
      return null;
    }
    var id = decodeURIComponent(href.slice(1));
    return id ? document.getElementById(id) : null;
  }

  function refreshToc() {
    var sidebar = document.querySelector(".md-sidebar--secondary");
    if (!sidebar) {
      return;
    }
    var items = Array.prototype.slice.call(
      sidebar.querySelectorAll("li.md-nav__item")
    );
    var visible = new Map();
    // Reverse document order: nested items are decided before their
    // parents, so a parent stays visible when any child is.
    items.reverse();
    items.forEach(function (li) {
      var shown = true;
      var link = li.querySelector(":scope > a.md-nav__link");
      if (link) {
        var target = linkTarget(link);
        if (target) {
          shown = isInsideActiveTabs(target);
        }
      }
      li.querySelectorAll("li.md-nav__item").forEach(function (child) {
        if (visible.get(child)) {
          shown = true;
        }
      });
      visible.set(li, shown);
      li.style.display = shown ? "" : "none";
    });
  }

  var lastHandledHash = null;

  function handleHash() {
    var id = decodeURIComponent(window.location.hash.slice(1));
    if (!id || id === lastHandledHash) {
      return;
    }
    lastHandledHash = id;
    var target = document.getElementById(id);
    if (!target) {
      return;
    }
    activateTabsFor(target);
    syncIntegration(target);
    window.requestAnimationFrame(function () {
      target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  document.addEventListener(
    "change",
    function (event) {
      var t = event.target;
      if (t && t.type === "radio" && t.closest && t.closest(".tabbed-set")) {
        refreshToc();
      }
    },
    true
  );
  window.addEventListener("hashchange", handleHash);
  document.addEventListener("DOMContentLoaded", function () {
    handleHash();
    refreshToc();
    // Re-run once more after the theme finishes its own initialization.
    window.setTimeout(function () {
      handleHash();
      refreshToc();
    }, 100);
  });
})();
