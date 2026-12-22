(function () {
  "use strict";

  const selector = window.UcmInstallSelector;
  const dataUrl = new URL("support-matrix.json", document.currentScript.src);
  const labels = {
    en: {
      platform: "Platform", engine: "Engine", integration: "UCM integration",
      device: "Device", strategy: "Parallel strategy",
      all: "All models",
      unavailable: "No documented combination",
      selectDevice: "Select a device to see compatible models.",
      empty: "No compatibility entries for these selections.",
      failed: "The compatibility data could not be loaded.",
      count: (n) => `${n} compatible ${n === 1 ? "model" : "models"}`,
      hicacheScope: "HiCache compatibility on H100 depends on the model variant and serving configuration.",
      moreVersions: "Other engine versions",
    },
    zh: {
      platform: "平台", engine: "推理引擎", integration: "UCM 接入方式",
      device: "机型", strategy: "并行策略",
      all: "全部模型",
      unavailable: "暂无适配记录",
      selectDevice: "请选择机型以查看适配模型。",
      empty: "当前筛选条件下暂无适配记录。",
      failed: "无法加载兼容性数据。",
      count: (n) => `${n} 个适配模型`,
      hicacheScope: "HiCache 在 H100 上的兼容性取决于模型变体及部署配置。",
      moreVersions: "更多引擎版本",
    },
  };
  const platforms = [{value: "nvidia", label: "NVIDIA"}, {value: "ascend", label: "Ascend"}];
  const integrations = [{value: "hicache", label: "HiCache"}, {value: "linker", label: "Linker"}];
  const engineNames = {vllm: "vLLM", "vllm-ascend": "vLLM-Ascend", sglang: "SGLang"};
  const strategies = ["tp", "dp", "pp", "pcp", "dcp"];

  function supportsDevice(model, device, mode) {
    const platform = mode === "vllm-ascend" ? "ascend" : "nvidia";
    return device.platform === platform
      && model.status[mode] === "supported"
      && (!device.modes || device.modes.includes(mode))
      && (!device.models || device.models.includes(model.name))
      && (!model.devices || model.devices.includes(device.id));
  }

  function supportsVersionDevice(entry, device) {
    return !entry.devices || entry.devices.includes(device.id);
  }

  function deviceVersions(models, device, mode, defaultVersions) {
    const matches = new Map();
    for (const model of models) {
      if (!supportsDevice(model, device, mode)) continue;
      const versions = model.versions?.[mode] ?? defaultVersions.map((version) => ({version}));
      const compatible = versions
        .filter((entry) => !entry.ucmMax && supportsVersionDevice(entry, device))
        .map((entry) => ({...entry, parallel: entry.parallel ?? model.parallel}));
      if (compatible.length) matches.set(model.name, compatible);
    }
    return matches;
  }

  function cell(tag, value) {
    const node = document.createElement(tag);
    node.textContent = value;
    return node;
  }

  function familyBody(table, family, columns) {
    const body = table.createTBody();
    const heading = cell("th", family);
    heading.colSpan = columns;
    heading.scope = "rowgroup";
    const headingRow = body.insertRow();
    headingRow.className = "ucm-matrix-family";
    headingRow.append(heading);
    return body;
  }

  function renderHistory(section, modelGroups, device, mode) {
    const table = section.querySelector("table");
    table.replaceChildren(table.tHead);
    if (mode !== "vllm-ascend" || !device) {
      section.hidden = true;
      section.open = false;
      return;
    }

    for (const [family, models] of modelGroups) {
      let body;
      for (const model of models) {
        if (!supportsDevice(model, device, mode)) continue;
        for (const entry of model.versions?.[mode] ?? []) {
          if (!entry.ucmMax || !supportsVersionDevice(entry, device)) continue;
          const ucmOperator = entry.ucmMaxExclusive ? "<" : "≤";
          const name = cell("th", model.name);
          name.scope = "row";
          body ??= familyBody(table, family, 3);
          body.insertRow().append(
            name,
            cell("td", device.label),
            cell("td", `${engineNames[mode]} ${entry.version} (UCM ${ucmOperator} ${entry.ucmMax})`),
          );
        }
      }
    }
    section.hidden = !table.tBodies.length;
    if (section.hidden) section.open = false;
  }

  function appendVersions(container, items, prefix) {
    if (prefix) container.append(document.createTextNode(prefix));
    items.forEach((item, index) => {
      if (index > 0) container.append(document.createTextNode(" · "));
      if (item.href) {
        const link = document.createElement("a");
        link.href = item.href;
        link.textContent = item.version;
        container.append(link);
      } else {
        container.append(document.createTextNode(item.version));
      }
    });
  }

  function versionCell(versions, engine, text) {
    const perLine = 3;
    const firstItems = versions.slice(0, perLine);
    const firstLine = `${engine} ${firstItems.map((item) => item.version).join(" · ")}`;
    if (versions.length <= perLine) {
      const node = document.createElement("td");
      appendVersions(node, firstItems, `${engine} `);
      return node;
    }

    const details = document.createElement("details");
    details.className = "ucm-matrix-versions";
    const summary = document.createElement("summary");
    appendVersions(summary, firstItems, `${engine} `);
    summary.setAttribute("aria-label", `${firstLine}. ${text.moreVersions}`);
    const arrow = document.createElement("span");
    arrow.className = "ucm-matrix-version-arrow";
    arrow.setAttribute("aria-hidden", "true");
    summary.append(arrow);
    details.append(summary);
    for (let offset = perLine; offset < versions.length; offset += perLine) {
      const line = document.createElement("div");
      appendVersions(line, versions.slice(offset, offset + perLine));
      details.append(line);
    }
    const node = document.createElement("td");
    node.append(details);
    return node;
  }

  function mount(app, data) {
    const text = labels[app.dataset.locale];
    const context = app.querySelector("[data-matrix-context]");
    const strategyRow = app.querySelector("[data-matrix-strategy]");
    const models = app.querySelector("[data-matrix-model]");
    const status = app.querySelector("[data-matrix-status]");
    const table = app.querySelector("[data-matrix-table]");
    const resultTable = table.querySelector("table");
    const history = app.querySelector("[data-matrix-history]");
    const modelGroups = Object.entries(data.models);
    const catalog = Object.values(data.models).flat();
    const state = {
      platform: "nvidia", engine: "vllm", integration: "hicache",
      device: "", model: "", strategy: [strategies[0]],
    };

    function drawRow(name, options) {
      const row = {visible: true, options, multiple: name === "strategy"};
      return selector.renderRow(name, row, state[name], text, select);
    }

    function select(name, value, checked) {
      if (name === "strategy") {
        if (checked) state.strategy.push(value);
        else if (state.strategy.length > 1) state.strategy = state.strategy.filter((item) => item !== value);
      } else {
        state[name] = value;
      }
      render();
      if (name !== "model") {
        const inputs = app.querySelectorAll(`[data-selector-row="${name}"] input`);
        Array.from(inputs).find((input) => input.value === value)?.focus();
      }
    }

    function render() {
      const isAscend = state.platform === "ascend";
      const vllm = isAscend ? "vllm-ascend" : "vllm";
      const engines = [{value: "vllm", label: engineNames[vllm]}];
      if (!isAscend) engines.push({value: "sglang", label: engineNames.sglang});
      if (!engines.some((engine) => engine.value === state.engine)) state.engine = engines[0].value;

      const isSglang = state.engine === "sglang";
      const mode = isSglang ? state.integration : vllm;
      const engine = isSglang ? "sglang" : vllm;
      const deviceOptions = data.devices.filter((device) => device.platform === state.platform);
      const eligible = new Map(deviceOptions.map((device) => [
        device.id, deviceVersions(catalog, device, mode, data.versions[engine]),
      ]));
      if (!eligible.get(state.device)?.size) {
        state.device = deviceOptions.find((device) => eligible.get(device.id).size)?.id || "";
      }
      const matchingVersions = new Map();
      for (const [model, entries] of eligible.get(state.device) || []) {
        const versions = new Map();
        for (const entry of entries) {
          if (!isSglang && !state.strategy.every((strategy) => entry.parallel?.includes(strategy))) continue;
          if (!versions.has(entry.version) || entry.href) {
            versions.set(entry.version, {version: entry.version, href: entry.href});
          }
        }
        if (versions.size) matchingVersions.set(model, [...versions.values()]);
      }
      if (!matchingVersions.has(state.model)) state.model = "";
      const strategyOptions = strategies.map((value) => ({
        value, label: value.toUpperCase(), disabled: !state.device,
      }));

      const rows = [drawRow("platform", platforms), drawRow("engine", engines)];
      if (isSglang) rows.push(drawRow("integration", integrations));
      rows.push(drawRow("device", deviceOptions.map((device) => {
        const disabled = !eligible.get(device.id).size;
        return {value: device.id, label: device.label, disabled, title: disabled ? text.unavailable : undefined};
      })));
      context.replaceChildren(...rows);
      if (isSglang) strategyRow.replaceChildren();
      else strategyRow.replaceChildren(drawRow("strategy", strategyOptions));

      models.replaceChildren(new Option(text.all, ""));
      if (state.device) {
        for (const [family, entries] of modelGroups) {
          const group = document.createElement("optgroup");
          group.label = family;
          for (const model of entries) {
            if (matchingVersions.has(model.name)) group.append(new Option(model.name, model.name));
          }
          if (group.children.length) models.append(group);
        }
      }
      models.value = state.model;
      models.disabled = !state.device;

      const count = state.model ? 1 : matchingVersions.size;
      resultTable.replaceChildren(resultTable.tHead);
      for (const [family, entries] of modelGroups) {
        const group = entries.filter((model) => (
          matchingVersions.has(model.name) && (!state.model || model.name === state.model)
        ));
        if (!group.length) continue;
        const body = familyBody(resultTable, family, 2);
        for (const model of group) {
          const name = cell("th", model.name);
          name.scope = "row";
          body.insertRow().append(name, versionCell(matchingVersions.get(model.name), engineNames[engine], text));
        }
      }
      table.hidden = !count;
      if (!state.device) status.textContent = text.selectDevice;
      else if (!count) status.textContent = text.empty;
      else if (mode === "hicache") status.textContent = `${text.count(count)} · ${text.hicacheScope}`;
      else status.textContent = text.count(count);
      renderHistory(history, modelGroups, deviceOptions.find(({id}) => id === state.device), mode);
    }

    models.addEventListener("change", () => select("model", models.value));
    render();
  }

  function initialize() {
    const app = document.querySelector("[data-support-matrix]");
    if (!app || app.dataset.initialized) return;
    app.dataset.initialized = "true";
    fetch(dataUrl)
      .then((response) => {
        if (!response.ok) throw new Error("Support matrix data unavailable");
        return response.json();
      })
      .then((data) => mount(app, data))
      .catch(() => {
        app.querySelector("[data-matrix-status]").textContent = labels[app.dataset.locale].failed;
      });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initialize);
  else initialize();
  if (typeof document$ !== "undefined") document$.subscribe(initialize);
})();
