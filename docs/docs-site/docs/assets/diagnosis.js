// The Markdown links also form a readable, navigable guide without JavaScript.
(() => {
  const root = document.querySelector("#ucm-diagnosis");
  if (!root) return;

  const steps = new Map(Array.from(root.querySelectorAll(":scope > [id^=diag-]"),
    step => ["#" + step.id, step]));
  const start = steps.get("#diag-start");
  const nav = root.querySelector("nav");
  const back = nav.querySelector("a");
  const record = root.querySelector(".diag-record");
  const notes = record.querySelector("#diag-notes");
  const status = record.querySelector("[role=status]");
  const fallback = record.querySelector("[readonly]");
  const measures = root.querySelector("#diag-measures");
  const fields = Array.from(measures.querySelectorAll("input"));
  const result = measures.querySelector("output");
  const path = [start];

  function compare() {
    const [bw, latency, jitter, minimum, maximum, limit] = fields.map(f => f.valueAsNumber);
    const issues = [];
    if (bw === 0) issues.push("带宽为零，检查链路");
    else if (bw < minimum) issues.push("带宽不足，检查网络和挂载");
    if (latency > maximum) issues.push("时延偏高，检查 I/O 排队");
    if (jitter > limit) issues.push("波动过大，核对流控");

    if (fields.some(f => !f.validity.valid) || minimum <= 0 || maximum <= 0) {
      result.textContent = "请填写完整目标。最低带宽和最高时延须大于零，各项均不能为负数。";
    } else if (issues.length) {
      result.textContent = issues.join("。") + "。";
    } else if (fields.slice(0, 3).some(f => !f.value)) {
      result.textContent = "填齐三项实测值后可判断是否全部达标。";
    } else {
      result.textContent = "三项均达标，可继续验证服务或分析推理性能。";
    }
  }

  function clearMessage() {
    status.textContent = "";
    fallback.hidden = true;
    fallback.value = "";
  }

  function show(step, focus) {
    if (step === start) {
      path.length = 1;
      notes.value = "";
      fields.forEach(f => { f.value = f.defaultValue; });
      compare();
    } else if (step === path.at(-2)) {
      path.pop();
    } else if (step !== path.at(-1)) {
      path.push(step);
    }
    clearMessage();
    for (const panel of steps.values()) {
      panel.classList.toggle("diag-inactive", panel !== step);
    }
    nav.hidden = record.hidden = step === start;
    if (step !== start) {
      back.href = "#" + path.at(-2).id;
      nav.querySelector("span").textContent = "第 " + (path.length - 1) + " 步";
    }
    if (focus) {
      step.firstElementChild.tabIndex = -1;
      step.firstElementChild.focus({preventScroll: true});
      root.scrollIntoView({block: "start"});
    }
  }

  function summary() {
    const lines = ["UCM 故障排查"];
    path.slice(1).forEach((step, i) => {
      const choice = path[i].querySelector('a[href="#' + step.id + '"]');
      lines.push((i + 1) + ". " + (choice?.textContent || step.firstElementChild.textContent));
    });
    lines.push("当前检查项　" + path.at(-1).firstElementChild.textContent);
    if (fields.slice(0, 3).some(f => f.value)) {
      for (const field of fields) {
        lines.push(field.parentElement.textContent.trim() + "　" + (field.value || "未填写"));
      }
      lines.push(result.textContent);
    }
    if (notes.value.trim()) lines.push(notes.value.trim());
    return lines.join("\n");
  }

  root.addEventListener("input", clearMessage);
  measures.addEventListener("input", compare);
  record.querySelector("button").addEventListener("click", async () => {
    const text = summary();
    try {
      await navigator.clipboard.writeText(text);
      status.textContent = "已复制";
    } catch {
      fallback.value = text;
      fallback.hidden = false;
      fallback.select();
      status.textContent = "请手动复制选中的文字";
    }
  });

  // Keep direct links from the FAQ and browser back/forward navigation usable.
  window.addEventListener("hashchange", () => {
    const step = steps.get(location.hash);
    if (step) show(step, true);
    else if (!location.hash) show(start, false);
  });
  measures.hidden = false;
  compare();
  show(steps.get(location.hash) || start, steps.has(location.hash));
})();
