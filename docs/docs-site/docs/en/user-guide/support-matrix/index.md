# Support Matrix

Select a platform, inference engine, and device to filter UCM Prefix Cache compatibility.

<div id="model-compatibility" class="ucm-support-matrix" data-support-matrix data-locale="en">
  <div class="ucm-matrix-filters">
    <div data-matrix-context></div>
    <div class="ucm-selector__row">
      <label class="ucm-selector__label" for="ucm-matrix-model">Model</label>
      <div class="ucm-selector__options">
        <select class="ucm-matrix-model-select" id="ucm-matrix-model" data-matrix-model disabled></select>
      </div>
    </div>
    <div id="parallelism-support" data-matrix-strategy></div>
  </div>
  <p class="ucm-matrix-summary" data-matrix-status role="status">Loading compatibility data…</p>
  <div class="ucm-matrix-scroll" data-matrix-table tabindex="0" role="region" aria-label="Filtered compatibility results" hidden>
    <table class="ucm-support-table">
      <thead><tr><th scope="col">Model</th><th scope="col">Inference engine version</th></tr></thead>
    </table>
  </div>
  <details id="historical-support" data-matrix-history hidden>
    <summary>Historical support</summary>
    <div class="ucm-matrix-scroll" tabindex="0" role="region" aria-label="Historical compatibility">
      <table class="ucm-support-table">
        <thead><tr><th scope="col">Model</th><th scope="col">Device</th><th scope="col">Inference engine version</th></tr></thead>
      </table>
    </div>
  </details>
</div>

<noscript>Enable JavaScript to use the compatibility filters.</noscript>

See [Quickstart](../quick_start/index.md) for release artifacts and [Model Tour](../model-tour/index.md) for deployment configurations.
