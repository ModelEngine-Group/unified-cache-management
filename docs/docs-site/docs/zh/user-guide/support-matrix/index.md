# 支持矩阵

选择平台、推理引擎和机型，查询 UCM Prefix Cache 适配范围。

<div id="model-compatibility" class="ucm-support-matrix" data-support-matrix data-locale="zh">
  <div class="ucm-matrix-filters">
    <div data-matrix-context></div>
    <div class="ucm-selector__row">
      <label class="ucm-selector__label" for="ucm-matrix-model">模型</label>
      <div class="ucm-selector__options">
        <select class="ucm-matrix-model-select" id="ucm-matrix-model" data-matrix-model disabled></select>
      </div>
    </div>
    <div id="parallelism-support" data-matrix-strategy></div>
  </div>
  <p class="ucm-matrix-summary" data-matrix-status role="status">正在加载兼容性数据……</p>
  <div class="ucm-matrix-scroll" data-matrix-table tabindex="0" role="region" aria-label="筛选后的兼容性结果" hidden>
    <table class="ucm-support-table">
      <thead><tr><th scope="col">模型</th><th scope="col">推理引擎版本</th></tr></thead>
    </table>
  </div>
  <details id="historical-support" data-matrix-history hidden>
    <summary>历史支持</summary>
    <div class="ucm-matrix-scroll" tabindex="0" role="region" aria-label="历史兼容性">
      <table class="ucm-support-table">
        <thead><tr><th scope="col">模型</th><th scope="col">机型</th><th scope="col">推理引擎版本</th></tr></thead>
      </table>
    </div>
  </details>
</div>

<noscript>请启用 JavaScript 以使用兼容性筛选。</noscript>

发布产物见[快速开始](../quick_start/index.md)，模型部署配置见[模型选型](../model-tour/index.md)。
