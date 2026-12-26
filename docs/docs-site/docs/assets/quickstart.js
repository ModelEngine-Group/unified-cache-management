/* One environment selection drives both installation paths and the Markdown guide. */
(function () {
  var Selector = window.UcmInstallSelector;
  var Manifest = window.UcmReleaseManifest;
  var controllers = new WeakMap();

  function linkedGuide() {
    var target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    return target && target.closest("[data-quickstart-guide]");
  }

  function initialize() {
    var app = document.getElementById("ucm-install-app");
    if (!app || controllers.has(app)) return;
    var messages = Selector.TEXT[app.dataset.locale === "zh" ? "zh" : "en"];
    var guides = Array.from(document.querySelectorAll("[data-quickstart-guide]"));
    var templates = new Map();
    document.querySelectorAll("[data-command-template]").forEach(function (container) {
      templates.set(container, container.querySelector("code").textContent);
    });
    var model = {manifest: null, combinations: []};
    var linked = linkedGuide();
    var requested = linked ? {engine: linked.dataset.quickstartGuide} : {};
    var status = app.querySelector("[data-install-status]");

    function render() {
      var selection = Selector.deriveSelection(model, requested);
      requested = selection.state;
      Selector.renderSelector(app, selection, messages, function (name, value) {
        requested = Object.assign({}, requested);
        requested[name] = value;
        render();
        if (name === "engine") history.replaceState(null, "", "#" + value);
        // Re-rendering radio rows should not lose keyboard focus.
        var input = Array.from(app.querySelectorAll("input")).find(function (node) {
          return node.name === "ucm-selector-" + name && node.value === requested[name];
        });
        if (input) input.focus({preventScroll: true});
      });
      var combination = selection.combination;
      var pythonVersion = selection.wheel
        ? selection.wheel.python_abi.replace(/^cp(\d)(\d+)$/, "$1.$2") : "";
      var pythonCmd = pythonVersion ? "python" + pythonVersion : "python3";
      var values = Object.assign({
        python_cmd: pythonCmd,
        source_platform: selection.sourcePlatform,
      }, combination ? {
        image: selection.imageReference,
        standard_image: selection.standardImageReference,
        docker_platform: "linux/" + requested.architecture,
        engine_package: requested.engine,
        engine_version: combination.engineVersionLabel,
        runtime: combination.runtimeLabel,
        variant: combination.variantLabel,
        os: combination.osLabel,
        architecture: combination.architectureLabel,
        python_version: pythonVersion || "—",
        pip_install: selection.pipCommand
          ? selection.pipCommand.replace(/^pip /, "python" + pythonVersion + " -m pip ") : "",
      } : {});
      guides.forEach(function (guide) {
        guide.hidden = guide.dataset.quickstartGuide !== requested.engine;
        if (guide.hidden) return;
        var runtimeClass = combination && combination.runtime.indexOf("cann-") === 0 ? "cann" : "cuda";
        guide.querySelectorAll("[data-runtime]").forEach(function (node) {
          node.hidden = node.dataset.runtime !== runtimeClass;
        });
        var deviceFamily = combination && combination.variant === "a5" ? "a5" : "a2-a3";
        guide.querySelectorAll("[data-device-family]").forEach(function (node) {
          node.hidden = node.dataset.deviceFamily !== deviceFamily;
        });
        guide.querySelector("[data-environment-summary]").hidden = !combination;
        guide.querySelectorAll("[data-env-value]").forEach(function (node) {
          node.textContent = values[node.dataset.envValue] || "—";
        });
        guide.querySelectorAll("[data-requires]").forEach(function (node) {
          node.hidden = !selection[node.dataset.requires];
        });
        guide.querySelectorAll("[data-artifact-missing]").forEach(function (node) {
          node.hidden = !!selection[node.dataset.artifactMissing];
        });
        guide.querySelectorAll("[data-command-template]").forEach(function (container) {
          // Missing artifacts keep their command sections hidden, including stale commands.
          var requirement = container.closest("[data-requires]");
          if (requirement) {
            var available = !!selection[requirement.dataset.requires];
            requirement.hidden = !available;
            if (!available) return;
          }
          var command = templates.get(container).replace(/\{\{ (\w+) \}\}/g, function (_, key) {
            return values[key] !== undefined ? values[key] : "";
          });
          container.replaceChildren(Selector.commandBlock(command, messages));
        });
      });
      app.dataset.selectedEngine = requested.engine;
    }

    controllers.set(app, function (engine) {
      requested = Object.assign({}, requested, {engine: engine});
      render();
    });
    render();
    Manifest.loadManifest().then(function (manifest) {
      var repositories = document.getElementById("ucm-runtime-repositories");
      model = Selector.buildSelectorModel(
        manifest, repositories ? JSON.parse(repositories.textContent) : {}
      );
      render();
      var releaseLink = document.createElement("a");
      releaseLink.href = manifest.release.url;
      releaseLink.textContent = manifest.release.version;
      status.replaceChildren(document.createTextNode(messages.release + ": "), releaseLink);
      status.className = "ucm-install__status ucm-install__status--ready";
      app.dataset.manifestReady = "1";
      openLinkedGuide();
    }).catch(function (error) {
      status.textContent = error instanceof TypeError ? messages.invalid : messages.unavailable;
      status.className = "ucm-install__status ucm-install__status--unavailable";
    });
  }

  function openLinkedGuide() {
    var guide = linkedGuide();
    var select = controllers.get(document.getElementById("ucm-install-app"));
    if (guide && select) {
      select(guide.dataset.quickstartGuide);
      var target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
      if (target && target.matches("input[type=radio]")) {
        target.click();
      }
      var block = target.closest(".tabbed-block");
      while (block) {
        var tabs = block.closest(".tabbed-set");
        var index = Array.from(block.parentElement.children).indexOf(block);
        var input = tabs.querySelectorAll(":scope > input")[index];
        if (!input.checked) input.click();
        block = tabs.parentElement ? tabs.parentElement.closest(".tabbed-block") : null;
      }
      target.scrollIntoView();
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initialize);
  else initialize();
  if (typeof document$ !== "undefined") document$.subscribe(initialize);
  window.addEventListener("hashchange", openLinkedGuide);
})();
