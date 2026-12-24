(function () {
  "use strict";

  var DEVICE_LABELS = {
    a2: "A2",
    a3: "A3",
    a5: "A5",
    "950dt": "A5 950DT",
    "950pr": "A5 950PR",
    h100: "H100",
  };

  var DEVICE_ALIASES = {
    "950dt": "a5",
    "950pr": "a5",
    "a5-950dt": "950dt",
  };

  var TEXT = {
    en: {
      device: "Hardware",
      version: "Engine Version",
    },
    zh: {
      device: "硬件平台",
      version: "推理引擎版本",
    },
  };

  function parseList(raw) {
    if (!raw) return [];
    return String(raw)
      .split(",")
      .map(function (item) {
        return item.trim();
      })
      .filter(Boolean);
  }

  function pageLanguage() {
    var lang = (document.documentElement.lang || "en").toLowerCase();
    return lang.indexOf("zh") === 0 ? "zh" : "en";
  }

  function deviceLabel(id) {
    return DEVICE_LABELS[id.toLowerCase()] || id.toUpperCase();
  }

  function enginePrefix(engineMode, device) {
    if (engineMode === "sglang") return "SGLang";
    if (engineMode === "vllm-ascend") return "vLLM-Ascend";
    if (engineMode === "vllm") return "vLLM";
    return device === "h100" ? "vLLM" : "vLLM-Ascend";
  }

  function versionLabel(engineMode, device, version) {
    if (/^(vLLM|SGLang)/i.test(version)) return version;
    return enginePrefix(engineMode, device) + " " + version;
  }

  function buildCatalog(root, variants) {
    var devices = [];
    var versionsByDevice = Object.create(null);

    function ensureDevice(dev) {
      if (devices.indexOf(dev) === -1) {
        devices.push(dev);
        versionsByDevice[dev] = [];
      }
    }

    function addVersion(dev, ver) {
      if (ver && versionsByDevice[dev].indexOf(ver) === -1) {
        versionsByDevice[dev].push(ver);
      }
    }

    var declared = root.getAttribute("data-catalog");
    if (declared) {
      try {
        var parsed = JSON.parse(declared);
        parsed.forEach(function (entry) {
          var dev = String(entry.device).trim().toLowerCase();
          ensureDevice(dev);
          (entry.versions || []).forEach(function (ver) {
            addVersion(dev, String(ver).trim());
          });
        });
      } catch (_err) {
        // Fall back to DOM discovery below.
      }
    }

    variants.forEach(function (el) {
      var devs = parseList(el.getAttribute("data-device")).map(function (d) {
        return d.toLowerCase();
      });
      var vers = parseList(el.getAttribute("data-version"));
      devs.forEach(function (dev) {
        ensureDevice(dev);
        vers.forEach(function (ver) {
          addVersion(dev, ver);
        });
      });
    });

    return {
      devices: devices,
      versionsByDevice: versionsByDevice,
    };
  }

  function normalizeDevice(candidate, devices) {
    if (!candidate) return null;
    var key = candidate.trim().toLowerCase();
    if (devices.indexOf(key) !== -1) return key;
    var alias = DEVICE_ALIASES[key];
    if (alias && devices.indexOf(alias) !== -1) return alias;
    return null;
  }

  function normalizeVersion(candidate, versions) {
    if (!candidate || !versions.length) return null;
    var raw = candidate.trim().toLowerCase().replace(/^v/, "");
    for (var i = 0; i < versions.length; i++) {
      var v = versions[i];
      if (v.toLowerCase() === candidate.trim().toLowerCase()) return v;
      if (v.toLowerCase().replace(/^v/, "") === raw) return v;
    }
    return null;
  }

  function activateLocalTab(labelMatch) {
    if (!labelMatch) return;
    var target = labelMatch.trim().toLowerCase();
    var sets = document.querySelectorAll(".tabbed-set");
    sets.forEach(function (set) {
      var labels = set.querySelectorAll(":scope > .tabbed-labels > label");
      var inputs = set.querySelectorAll(":scope > input[type=radio]");
      for (var i = 0; i < labels.length && i < inputs.length; i++) {
        if (labels[i].textContent.trim().toLowerCase() === target) {
          if (!inputs[i].checked) {
            inputs[i].checked = true;
            inputs[i].dispatchEvent(new Event("change", { bubbles: true }));
          }
          break;
        }
      }
    });
  }

  function refreshVariantToc() {
    var sidebar = document.querySelector(".md-sidebar--secondary");
    if (!sidebar) return;
    var items = Array.prototype.slice.call(
      sidebar.querySelectorAll("li.md-nav__item")
    );
    var visible = new Map();
    items.reverse();
    items.forEach(function (li) {
      var shown = true;
      var link = li.querySelector(":scope > a.md-nav__link");
      if (link) {
        var href = link.getAttribute("href") || "";
        if (href.charAt(0) === "#") {
          var id = decodeURIComponent(href.slice(1));
          var target = id ? document.getElementById(id) : null;
          if (target) {
            if (target.closest(".ucm-variant[hidden]")) {
              shown = false;
            }
          }
        }
      }
      var hasVisibleChild = false;
      li.querySelectorAll(":scope > nav > ul > li.md-nav__item").forEach(function (child) {
        if (visible.get(child)) {
          hasVisibleChild = true;
        }
      });
      var childNav = li.querySelector(":scope > nav.md-nav");
      if (childNav) {
        childNav.style.display = hasVisibleChild ? "" : "none";
      }
      if (hasVisibleChild) shown = true;
      visible.set(li, shown);
      li.style.display = shown ? "" : "none";
    });
  }

  function initSelector(root) {
    if (root.dataset.ucmSelectorReady === "true") return;
    var article = root.closest(".md-content__inner") || document;
    var variants = Array.prototype.slice.call(
      article.querySelectorAll(".ucm-variant")
    );
    if (!variants.length) return;

    var catalog = buildCatalog(root, variants);
    if (!catalog.devices.length) return;

    root.dataset.ucmSelectorReady = "true";
    var engineMode = (root.getAttribute("data-engine") || "").toLowerCase();
    var text = TEXT[pageLanguage()];

    var state = {
      device: catalog.devices[0],
      version: "",
    };

    var defaultDev = normalizeDevice(
      root.getAttribute("data-default-device"),
      catalog.devices
    );
    if (defaultDev) state.device = defaultDev;

    var defaultVers = catalog.versionsByDevice[state.device] || [];
    state.version =
      normalizeVersion(root.getAttribute("data-default-version"), defaultVers) ||
      (defaultVers.length ? defaultVers[defaultVers.length - 1] : "");

    // Apply URL query parameters if present.
    var params = new URLSearchParams(window.location.search);
    var qDevice = normalizeDevice(params.get("device"), catalog.devices);
    if (qDevice) {
      state.device = qDevice;
      var qVers = catalog.versionsByDevice[state.device] || [];
      state.version = qVers.length ? qVers[qVers.length - 1] : "";
    }
    var qVersion = normalizeVersion(
      params.get("version"),
      catalog.versionsByDevice[state.device] || []
    );
    if (qVersion) state.version = qVersion;

    var qTab = params.get("integration") || params.get("connector");

    function createRow(rowKey, labelText) {
      var row = document.createElement("div");
      row.className = "ucm-selector__row";
      row.setAttribute("data-selector-row", rowKey);

      var label = document.createElement("div");
      label.className = "ucm-selector__label";
      label.textContent = labelText;

      var options = document.createElement("div");
      options.className = "ucm-selector__options";
      options.setAttribute("role", "radiogroup");
      options.setAttribute("aria-label", labelText);

      row.append(label, options);
      return { row: row, options: options };
    }

    var box = document.createElement("div");
    box.className = "ucm-selector";
    var deviceRow = createRow("device", text.device);
    var versionRow = createRow("version", text.version);
    box.append(deviceRow.row, versionRow.row);
    root.replaceChildren(box);

    // Build engine -> unique versions mapping for Document Baseline linkage.
    var baselineContainer = article.querySelector("[data-ucm-baseline-engines]");
    var baselineChips = [];

    function renderBaselineLinks() {
      if (!baselineContainer) return;
      var engineOrder = [];
      var versionsByEngine = Object.create(null);
      catalog.devices.forEach(function (dev) {
        var eng = enginePrefix(engineMode, dev);
        if (engineOrder.indexOf(eng) === -1) {
          engineOrder.push(eng);
          versionsByEngine[eng] = [];
        }
        (catalog.versionsByDevice[dev] || []).forEach(function (ver) {
          if (versionsByEngine[eng].indexOf(ver) === -1) {
            versionsByEngine[eng].push(ver);
          }
        });
      });

      baselineContainer.replaceChildren();
      baselineChips = [];

      engineOrder.forEach(function (eng, idx) {
        if (idx > 0) {
          var sep = document.createElement("span");
          sep.className = "ucm-baseline-sep";
          sep.textContent = " · ";
          baselineContainer.append(sep);
        }
        var group = document.createElement("span");
        group.className = "ucm-baseline-group";
        var name = document.createElement("span");
        name.className = "ucm-baseline-engine-name";
        name.textContent = eng + " ";
        group.append(name);

        versionsByEngine[eng].forEach(function (ver) {
          var btn = document.createElement("button");
          btn.type = "button";
          btn.className = "ucm-baseline-chip";
          btn.textContent = ver;
          btn.setAttribute("data-baseline-engine", eng);
          btn.setAttribute("data-baseline-version", ver);
          btn.addEventListener("click", function () {
            var curEng = enginePrefix(engineMode, state.device);
            var curVers = catalog.versionsByDevice[state.device] || [];
            if (curEng === eng && curVers.indexOf(ver) !== -1) {
              state.version = ver;
            } else {
              for (var i = 0; i < catalog.devices.length; i++) {
                var d = catalog.devices[i];
                if (
                  enginePrefix(engineMode, d) === eng &&
                  (catalog.versionsByDevice[d] || []).indexOf(ver) !== -1
                ) {
                  state.device = d;
                  state.version = ver;
                  break;
                }
              }
            }
            render(true);
          });
          baselineChips.push(btn);
          group.append(btn);
        });
        baselineContainer.append(group);
      });
    }

    function updateBaselineHighlight() {
      var activeEng = enginePrefix(engineMode, state.device);
      baselineChips.forEach(function (btn) {
        var isActive =
          btn.getAttribute("data-baseline-engine") === activeEng &&
          btn.getAttribute("data-baseline-version") === state.version;
        btn.classList.toggle("ucm-baseline-chip--active", isActive);
        btn.setAttribute("aria-pressed", isActive ? "true" : "false");
      });
    }

    renderBaselineLinks();

    function syncUrl() {
      try {
        var url = new URL(window.location.href);
        url.searchParams.set("device", state.device);
        if (state.version) {
          url.searchParams.set("version", state.version);
        } else {
          url.searchParams.delete("version");
        }
        window.history.replaceState(null, "", url.pathname + url.search + url.hash);
      } catch (_err) {
        // Ignore history restrictions on non-HTTP origins.
      }
    }

    function applyVisibility() {
      variants.forEach(function (el) {
        var devs = parseList(el.getAttribute("data-device")).map(function (d) {
          return d.toLowerCase();
        });
        var vers = parseList(el.getAttribute("data-version"));
        var devOk = !devs.length || devs.indexOf(state.device) !== -1;
        var verOk = !vers.length || !state.version || vers.indexOf(state.version) !== -1;
        el.hidden = !(devOk && verOk);
      });
      refreshVariantToc();
    }

    function renderOption(groupName, value, labelText, selected, onSelect) {
      var opt = document.createElement("label");
      opt.className = "ucm-selector__option";
      if (selected) opt.classList.add("ucm-selector__option--selected");

      var input = document.createElement("input");
      input.type = "radio";
      input.className = "ucm-selector__input";
      input.name = groupName;
      input.value = value;
      input.checked = selected;
      input.addEventListener("change", function () {
        if (input.checked) onSelect(value);
      });

      var span = document.createElement("span");
      span.className = "ucm-selector__option-text";
      span.textContent = labelText;

      opt.append(input, span);
      return opt;
    }

    function render(updateUrl) {
      deviceRow.options.replaceChildren();
      catalog.devices.forEach(function (dev) {
        deviceRow.options.append(
          renderOption(
            "ucm-mt-device",
            dev,
            deviceLabel(dev),
            dev === state.device,
            function (nextDev) {
              state.device = nextDev;
              var nextVersions = catalog.versionsByDevice[nextDev] || [];
              if (nextVersions.indexOf(state.version) === -1) {
                state.version = nextVersions.length
                  ? nextVersions[nextVersions.length - 1]
                  : "";
              }
              render(true);
            }
          )
        );
      });

      var versions = catalog.versionsByDevice[state.device] || [];
      versionRow.row.hidden = versions.length === 0;
      versionRow.options.replaceChildren();
      versions.forEach(function (ver) {
        versionRow.options.append(
          renderOption(
            "ucm-mt-version",
            ver,
            versionLabel(engineMode, state.device, ver),
            ver === state.version,
            function (nextVer) {
              state.version = nextVer;
              render(true);
            }
          )
        );
      });

      updateBaselineHighlight();
      applyVisibility();
      if (updateUrl) syncUrl();
    }

    render(false);
    if (qTab) {
      activateLocalTab(qTab);
      window.setTimeout(function () {
        activateLocalTab(qTab);
      }, 120);
    }
  }

  function initialize() {
    var nodes = document.querySelectorAll("[data-ucm-model-selector]");
    nodes.forEach(initSelector);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initialize);
  } else {
    initialize();
  }
  if (typeof document$ !== "undefined") {
    document$.subscribe(initialize);
  }
})();
