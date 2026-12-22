// Activate the content tab that contains a hash-linked heading, then scroll to it.
// Material's content tabs do not switch panels when navigating to an anchor
// inside an inactive tab (e.g. a TOC entry for another tab's section).
(function () {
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
