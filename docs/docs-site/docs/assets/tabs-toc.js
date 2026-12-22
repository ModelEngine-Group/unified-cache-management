// Activate the content tab that contains a hash-linked heading, then scroll to it.
// Material's content tabs do not switch panels when navigating to an anchor
// inside an inactive tab (e.g. a TOC entry for another tab's section).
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

  function activateTabsFor(target) {
    var el = target;
    while (el && el !== document.body) {
      if (el.classList && el.classList.contains("tabbed-set")) {
        var blocks = el.querySelectorAll(":scope > .tabbed-content > .tabbed-block");
        var inputs = el.querySelectorAll(":scope > input[type=radio]");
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

  function handleHash() {
    var id = decodeURIComponent(window.location.hash.slice(1));
    if (!id) {
      return;
    }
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

  window.addEventListener("hashchange", handleHash);
  document.addEventListener("DOMContentLoaded", function () {
    handleHash();
    // Re-run once more after the theme finishes its own initialization.
    window.setTimeout(handleHash, 100);
  });
})();
