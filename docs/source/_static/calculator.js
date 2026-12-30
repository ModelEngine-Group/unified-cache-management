/**
 * KV Cache Calculator - Core Calculation Logic & UI
 *
 * This file contains:
 * 1. Global state management
 * 2. Formula data for different architectures
 * 3. Model source & config loading
 * 4. KV cache calculation (Standard Models only)
 * 5. Hybrid Models placeholder (calculation formula TBD)
 * 6. Display functions
 * 7. Toast notification system
 * 8. Event listeners
 */

// Global state
let currentLanguage = 'en';
let detailSectionNodes = [];
let modelConfigs = {};
let lastCalcMode = 'kv';
let recalcTimer = null;
const Core = window.KVCalcCore;
const I18N = window.KVCalcI18N;

// ============================================================
// Formula Data for Standard Architectures (MHA, MQA, GQA, MLA, DSA)
// ============================================================

const formulaData = {
    'MHA': {
        title: 'MHA (Multi-Head Attention)',
        icon: '🔹',
        color: '#3b82f6',
        formula: 'block_data_size = 2 × num_hidden_layers × block_size × max(1, floor(num_kv_heads / TP)) × head_dim × dtype_bytes   (kv_heads = attn_heads)',
        params: [
            { name: '2', desc: 'Key and Value stored separately' },
            { name: 'num_hidden_layers', desc: 'Number of layers in the model' },
            { name: 'block_size', desc: 'vLLM block size (hash / allocation granularity, vLLM default 64 / Ascend default 128)' },
            { name: 'num_kv_heads', desc: 'KV head count (= num_attention_heads for MHA)' },
            { name: 'TP', desc: 'Tensor parallelism — KV is sharded by head; floor at 1 head per rank, so ranks replicate when TP > KV heads' },
            { name: 'head_dim', desc: 'Head dimension' },
            { name: 'dtype_bytes', desc: 'Data type bytes (float16/bfloat16=2, float32=4, int8/fp8=1)' }
        ],
        models: 'GPT-2, BERT',
        note: 'Each attention head has independent Key and Value. kv_heads = attn_heads. KV is head-sharded across TP ranks (floor 1 head/rank), so UCM stores every TP rank.',
        why: 'Each head stores KV independently',
        keyPoint: 'Factor 2 (K+V); KV heads split by TP (floor 1 per rank)'
    },
    'MQA': {
        title: 'MQA (Multi-Query Attention)',
        icon: '🔹',
        color: '#10b981',
        formula: 'block_data_size = 2 × num_hidden_layers × block_size × head_dim × dtype_bytes   (kv_heads = 1; replicated across TP ranks)',
        params: [
            { name: '2', desc: 'Key and Value matrices' },
            { name: 'block_size', desc: 'vLLM block size (vLLM default 64 / Ascend default 128)' },
            { name: '1', desc: 'KV head count = 1 (shared by all query heads)' },
            { name: 'TP', desc: 'TP only adds replicas when 1 KV head < TP' },
            { name: 'head_dim', desc: 'Head dimension' }
        ],
        models: 'PaLM',
        note: 'All Query heads share a single KV head. kv_heads = 1. Still factor 2; replicated across TP ranks.',
        why: 'All heads share single KV, highest efficiency',
        keyPoint: 'Minimum KV Cache; ×2, replicated across TP'
    },
    'GQA': {
        title: 'GQA (Grouped-Query Attention)',
        icon: '🔹',
        color: '#8b5cf6',
        formula: 'block_data_size = 2 × num_hidden_layers × block_size × max(1, floor(num_kv_heads / TP)) × head_dim × dtype_bytes',
        params: [
            { name: '2', desc: 'Key and Value stored separately' },
            { name: 'num_kv_heads', desc: 'KV head count (less than attn_heads)' },
            { name: 'block_size', desc: 'vLLM block size (vLLM default 64 / Ascend default 128)' },
            { name: 'TP', desc: 'KV heads split by TP, floor at 1 head per rank' },
            { name: 'head_dim', desc: 'Dimension per head (= hidden_size / attn_heads when not given)' }
        ],
        models: 'LLaMA-3.1-70B, Qwen3-32B, Mistral-7B, GLM-4.5',
        note: 'Multiple Query heads share a group of KV heads. kv_heads < attn_heads. KV heads are split by TP (floor 1 head/rank); UCM stores each TP rank.',
        why: 'Grouped sharing, balances efficiency and quality',
        keyPoint: 'Factor 2 (K+V); KV heads split by TP (floor 1 per rank)'
    },
    'MLA': {
        title: 'MLA (Multi-head Latent Attention)',
        icon: '🔸',
        color: '#f59e0b',
        formula: 'block_data_size = num_hidden_layers × block_size × (kv_lora_rank + qk_rope_head_dim) × dtype_bytes   (rank-shared, NOT divided by TP)',
        params: [
            { name: 'No factor 2', desc: 'K and V compressed into one latent' },
            { name: 'kv_lora_rank', desc: 'KV compressed latent dimension (e.g., 512)' },
            { name: 'qk_rope_head_dim', desc: 'RoPE positional encoding dimension (e.g., 64)' },
            { name: 'block_size', desc: 'vLLM block size (vLLM default 64 / Ascend default 128)' },
            { name: 'No /TP', desc: 'Latent is rank-shared — one physical page holds the full latent; UCM stores one copy across TP ranks' }
        ],
        models: 'DeepSeek V3, DeepSeek R1, Kimi K2, GLM-4.7-Flash',
        note: 'KV compressed to low-rank latent space. The latent is replicated across TP ranks, so it is NOT divided by TP; UCM stores one copy across TP ranks.',
        why: 'KV compressed to latent space, saving memory',
        keyPoint: 'No ×2, no /TP; rank-shared latent'
    },
    'DSA': {
        title: 'DSA (DeepSeek Sparse Attention)',
        icon: '🔮',
        color: '#9333ea',
        formula: 'block_data_size = num_hidden_layers × block_size × (kv_lora_rank + qk_rope_head_dim) × kv_dtype_bytes + indexer_layers × block_size × indexer_bytes   (rank-shared, NOT divided by TP)',
        params: [
            { name: 'No factor 2', desc: 'K and V compressed into one latent (MLA)' },
            { name: 'kv_lora_rank', desc: 'KV compressed dimension (512)' },
            { name: 'qk_rope_head_dim', desc: 'RoPE dimension (64)' },
            { name: 'indexer_bytes', desc: 'Lightning Indexer cache bytes per token per layer (dtype/scale selected above)' },
            { name: 'indexer_layers', desc: 'Layers that keep the indexer cache (defaults to all layers; shared indexers count once)' },
            { name: 'block_size', desc: 'vLLM block size (vLLM default 64 / Ascend default 128)' },
            { name: 'No /TP', desc: 'Latent is rank-shared — NOT divided by TP; UCM stores one copy across TP ranks' }
        ],
        models: 'DeepSeek V3.2, GLM-5, GLM-5.1, GLM-5.2, GLM-5.3',
        note: 'MLA + Lightning Indexer, for sparse retrieval. Main latent is rank-shared (no /TP); the indexer cache is sized separately (dtype/scale).',
        why: 'MLA with sparse retrieval + independent indexer precision',
        keyPoint: 'Main latent + separate indexer cache; no ×2, no /TP'
    },
    'MSA': {
        title: 'MSA (Sparse Attention)',
        icon: '🕸️',
        color: '#0ea5e9',
        formula: 'block_data_size = 2 × num_hidden_layers × block_size × max(1, floor(num_kv_heads / TP)) × head_dim × dtype_bytes + sparse_attention_layers × block_size × indexer_bytes',
        params: [
            { name: '2', desc: 'Key and Value stored separately' },
            { name: 'num_hidden_layers', desc: 'Number of layers in the model' },
            { name: 'block_size', desc: 'vLLM block size (vLLM default 64 / Ascend default 128)' },
            { name: 'TP', desc: 'KV heads split by TP, floor at 1 head per rank' },
            { name: 'sparse_attention_layers', desc: 'Layers that additionally keep a block-index cache' },
            { name: 'indexer_bytes', desc: 'Block-index row bytes per token per sparse layer (BF16)' }
        ],
        models: 'MiniMax-M3, MiniMax-M3.1-Flash',
        note: 'KV heads use the GQA layout. Sparse-attention layers additionally keep a block-index cache; full-attention layers do not.',
        why: 'Sparse attention selects top-k blocks via a compact block index per sparse layer',
        keyPoint: 'GQA KV + sparse layer block-index cache; KV head-sharded by TP'
    },
    'Standard': {
        title: 'Standard Transformer (MHA/MQA/GQA)',
        icon: '🔹',
        color: '#3b82f6',
        formula: 'block_data_size = 2 × num_hidden_layers × block_size × max(1, floor(num_kv_heads / TP)) × head_dim × dtype_bytes',
        params: [
            { name: '2', desc: 'Key and Value matrices' },
            { name: 'num_kv_heads', desc: 'KV head count' },
            { name: 'block_size', desc: 'vLLM block size (vLLM default 64 / Ascend default 128)' },
            { name: 'TP', desc: 'TP only adds replicas when 1 KV head < TP' },
            { name: 'head_dim', desc: 'Head dimension' }
        ],
        models: 'Auto-detected by kv_heads / attn_heads ratio',
        note: 'Auto-detect: kv_heads = attn_heads → MHA, kv_heads = 1 → MQA, otherwise → GQA.',
        why: 'Auto-detect architecture type',
        keyPoint: 'Generic formula, auto-adapt'
    }
};

// ============================================================
// Formula Display Functions
// ============================================================

function getArchKey(modelArch) {
    if (modelArch.isMSA) return 'MSA';
    if (modelArch.isDSA) return 'DSA';
    if (modelArch.isMLA) return 'MLA';
    if (modelArch.isGQA) return 'GQA';
    const kvHeads = modelArch.kv_heads || modelArch.num_key_value_heads;
    const attnHeads = modelArch.num_attention_heads;
    if (kvHeads === attnHeads) return 'MHA';
    if (kvHeads === 1) return 'MQA';
    return 'GQA';
}

function getFormulaInfo(modelArch) {
    return formulaData[getArchKey(modelArch)] || formulaData['Standard'];
}

function generateFormulaCard(formulaInfo, config, modelArch) {
    const archKey = modelArch ? getArchKey(modelArch) : 'Standard';
    const platform = getStandardPlatform();
    const tpEl = document.getElementById('tp');
    const tp = tpEl ? (parseInt(tpEl.value, 10) || 1) : 1;
    const bsEl = document.getElementById('block-size');
    const blockSize = bsEl ? (parseInt(bsEl.value, 10) || platform.defaultBlockSize) : platform.defaultBlockSize;
    const dtypeEl = document.getElementById('dtype-select');
    const dtype = dtypeEl ? dtypeEl.value : 'bfloat16';
    const dtypeSizes = { 'float32': 4, 'float16': 2, 'bfloat16': 2, 'int8': 1, 'fp8': 1 };
    const dtypeSize = dtypeSizes[dtype] || 2;
    const idxEl = document.getElementById('indexer-precision');
    const indexerPrecision = idxEl ? idxEl.value : 'auto';
    const spec = config ? Core.computeStandardSpec(config, {
        tp: tp, blockSize: blockSize, dtypeSize: dtypeSize,
        indexerPrecision: indexerPrecision, isAscend: platform.isAscend, modelArch: modelArch
    }) : null;
    const numLayers = config ? (Number(config.num_hidden_layers) || 0) : 0;
    const mainBlockBytes = spec ? (numLayers * blockSize * spec.mainLayerBytes) : 0;
    const idxBlockBytes = spec ? Math.max(0, spec.blockDataSize - mainBlockBytes) : 0;
    const tpPillText = spec && spec.rankShared
        ? getI18nText('std.ucmShared')
        : getI18nText('std.ucmSharded', { tp: tp });
    const pills = [
        '<span class="formula-meta-pill">' + getI18nText('dsv4.pillPlatform') + ': <strong>' + platform.short + '</strong></span>',
        '<span class="formula-meta-pill">' + getI18nText('std.pillDtype') + ': <strong>' + dtype + ' (' + dtypeSize + ' B)</strong></span>',
        '<span class="formula-meta-pill">' + getI18nText('std.pillBlockSize') + ': <strong>' + blockSize + ' ' + getI18nText('kpi.tokensUnit') + '</strong></span>',
        '<span class="formula-meta-pill">' + getI18nText('std.pillTp') + ': <strong>' + tpPillText + '</strong></span>'
    ];
    if (spec && spec.indexerBytes > 0) {
        pills.push('<span class="formula-meta-pill">' + getI18nText('std.pillIndexer') + ': <strong>' + spec.indexerBytes + ' B/tok × ' + spec.indexerLayers + 'L (' + indexerPrecision + ')</strong></span>');
    }
    const rows = [
        '<tr><th>' + getI18nText('std.metricGeneral') + '</th><td class="formula-cell" colspan="2">' + formulaInfo.formula + '</td></tr>'
    ];
    if (spec) {
        rows.push('<tr><th>' + getI18nText('std.metricBlock') + '</th><td class="formula-cell">' + spec.blockFormula + '</td><td class="num-cell">' + spec.blockDataSize.toLocaleString() + ' B (' + formatBytes(spec.blockDataSize) + ')</td></tr>');
        if (idxBlockBytes > 0) {
            rows.push('<tr><th>' + getI18nText('std.metricMain') + '</th><td class="formula-cell">' + numLayers + ' × ' + blockSize + ' × ' + spec.mainLayerBytes + ' B</td><td class="num-cell">' + mainBlockBytes.toLocaleString() + ' B (' + formatBytes(mainBlockBytes) + ')</td></tr>');
            rows.push('<tr><th>' + getI18nText('std.metricIndexer') + '</th><td class="formula-cell">' + spec.indexerLayers + ' × ' + blockSize + ' × ' + spec.indexerBytes + ' B</td><td class="num-cell">' + idxBlockBytes.toLocaleString() + ' B (' + formatBytes(idxBlockBytes) + ')</td></tr>');
        }
    }
    return [
        '<div class="formula-card">',
        '    <div class="formula-header"><span>' + formulaInfo.title + '</span></div>',
        '    <div class="formula-content">',
        '        <div class="formula-main">' + getI18nText('std.lead.' + archKey) + '</div>',
        '        <div class="formula-meta-pills">' + pills.join('') + '</div>',
        '        <div class="table-scroll"><table class="reference-table">',
        '            <thead><tr><th>' + getI18nText('formula.colMetric') + '</th><th>' + getI18nText('formula.colFormula') + '</th><th>' + getI18nText('formula.colSize') + '</th></tr></thead>',
        '            <tbody>' + rows.join('') + '</tbody>',
        '        </table></div>',
        '    </div>',
        '</div>'
    ].join('');
}

function updateFormulaReference(config) {
    const container = document.getElementById('dynamic-formula-container');
    if (!container) return;

    if (!config) {
        container.innerHTML = `
            <div class="text-center" style="padding: 2rem;">
                <div style="font-size: 3rem; margin-bottom: 1rem;">📊</div>
                <div class="subtitle" style="color: var(--text-secondary);">${getI18nText('empty.formula')}</div>
            </div>
        `;
        return;
    }

    const modelArch = detectArchitectureType(config);
    modelArch.kv_heads = config.num_key_value_heads;
    modelArch.num_attention_heads = config.num_attention_heads;

    const formulaInfo = getFormulaInfo(modelArch);
    container.innerHTML = generateFormulaCard(formulaInfo, config, modelArch);
}

// ============================================================
// Helper Functions
// ============================================================

function getModelDisplayName(modelName) {
    if (modelName.startsWith('http://') || modelName.startsWith('https://')) {
        try {
            const urlObj = new URL(modelName);
            const pathParts = urlObj.pathname.split('/').filter(part => part);

            if (urlObj.hostname.includes('modelscope.cn') && pathParts[0] === 'models') {
                if (pathParts.length >= 3) return pathParts.slice(1, 3).join('/');
            } else if (urlObj.hostname.includes('huggingface.co')) {
                const modelPathParts = pathParts.filter(part =>
                    !['tree', 'blob', 'raw', 'commit', 'discussions', 'issues', 'pull', 'models'].includes(part)
                );
                if (modelPathParts.length >= 2) return modelPathParts.slice(0, 2).join('/');
            }
        } catch (e) {
            console.warn('Failed to parse model URL:', e);
        }
    }

    if (modelName.includes('/')) {
        const parts = modelName.split('/');
        if (parts.length >= 2) return parts.slice(0, 2).join('/');
    }
    return modelName;
}

function clearResults() {
    const resultsContainer = document.getElementById('results-container');
    if (resultsContainer) {
        resultsContainer.innerHTML = '<div class="empty-state"><div class="empty-state-icon">∑</div><div class="subtitle">' + getI18nText('empty.results') + '</div></div>';
    }
    const detailsContainer = document.getElementById('calculation-details');
    if (detailsContainer) detailsContainer.classList.add('hidden');
    const stepsContainer = document.getElementById('calculation-steps');
    if (stepsContainer) stepsContainer.innerHTML = '';
    clearDetailSections();
}

// ============================================================
// Initialization
// ============================================================

window.onload = function() {
    loadModelConfigs();
    initializeEventListeners();
    initializePlatformControls();
};

// ============================================================
// Model Configuration Loading
// ============================================================

function loadModelConfigs() {
    modelConfigs = getEmbeddedModelConfigs();
    console.log('Model configurations loaded:', Object.keys(modelConfigs).length, 'models');
    populateModelDropdown();
}

function getModelFamilyName(modelName, config) {
    if (config && config.family) {
        return config.family.indexOf('Qwen') === 0 ? 'Qwen' : config.family;
    }
    if (modelName.indexOf('deepseek-ai/') === 0) return 'DeepSeek';
    if (modelName.indexOf('Qwen/') === 0) return 'Qwen';
    if (modelName.indexOf('zai-org/') === 0) return 'GLM';
    if (modelName.indexOf('moonshot/') === 0) return 'Kimi';
    if (modelName.indexOf('meta-llama/') === 0) return 'Llama';
    if (modelName.indexOf('minimax/') === 0) return 'MiniMax';
    return modelName.split('/')[0];
}

const MODEL_FAMILY_ORDER = ['DeepSeek', 'GLM', 'Qwen', 'Kimi', 'MiniMax', 'Llama'];
const textOriginals = new WeakMap();
let translationObserver = null;

function getModelShortName(modelName) {
    return modelName.indexOf('/') >= 0 ? modelName.split('/').pop() : modelName;
}

function isHybridConfig(config) {
    return !!(config && (config.is_dsv4 || config.is_dsv41 || config.is_linear_hybrid));
}

// Whether TP changes any KV-cache number shown by the calculator.
// - GQA / MHA / MQA: KV heads split by TP (MHA), floor 1 per rank; MQA
//   replicates one head across ranks; UCM stores every rank's copy.
// - MSA: GQA KV part is head-sharded, so TP still applies.
// - Linear hybrids: linear-attention state (conv/SSM) is head-sharded by TP
//   even when the full-attention part is MLA (Kimi-K3 / GLM-5.3-Flash).
// - MLA / DSA / DeepSeek V4 / V4.1: latent and indexer are rank-shared;
//   per-card HBM is unchanged and UCM stores one copy (x1).
function tpAffectsKvCache(config) {
    if (!config) return false;
    if (config.is_linear_hybrid) return true;
    if (config.is_dsv4 || config.is_dsv41) return false;
    if (config.sparse_attention) return true;
    const arch = detectArchitectureType(config);
    if (arch.isMLA || arch.isDSA) return false;
    return !!(config.head_dim || config.hidden_size || (config.num_attention_heads && config.num_key_value_heads));
}

function getModelTypeKey(config) {
    if (config && config.sparse_attention) return 'modelType.msa';
    if (isHybridConfig(config)) return 'modelType.hybrid';
    const arch = detectArchitectureType(config || {});
    if (arch.isDSA) return 'modelType.dsa';
    if (arch.isMLA) return 'modelType.mla';
    const kvHeads = config && (config.num_key_value_heads || config.num_attention_heads);
    if (config && kvHeads === config.num_attention_heads) return 'modelType.mha';
    if (kvHeads === 1) return 'modelType.mqa';
    if (config && (config.head_dim || config.hidden_size)) return 'modelType.gqa';
    return 'modelType.unknown';
}

function getI18nText(key, vars) {
    const lang = currentLanguage === 'zh' ? 'zh' : 'en';
    const dict = (I18N && I18N.STATIC && I18N.STATIC[lang]) || {};
    let text = dict[key];
    if (text === undefined) text = (I18N && I18N.STATIC && I18N.STATIC.en && I18N.STATIC.en[key]) || key;
    if (vars) {
        Object.keys(vars).forEach(function(name) { text = text.split('{' + name + '}').join(String(vars[name])); });
    }
    return text;
}

function getModelsByFamily() {
    const byFamily = {};
    Object.keys(modelConfigs).forEach(function(name) {
        const family = getModelFamilyName(name, modelConfigs[name]);
        if (!byFamily[family]) byFamily[family] = [];
        byFamily[family].push(name);
    });
    return byFamily;
}

function getSortedFamilies(byFamily) {
    return Object.keys(byFamily).sort(function(x, y) {
        const ix = MODEL_FAMILY_ORDER.indexOf(x);
        const iy = MODEL_FAMILY_ORDER.indexOf(y);
        if (ix !== -1 || iy !== -1) {
            if (ix === -1) return 1;
            if (iy === -1) return -1;
            return ix - iy;
        }
        return x.localeCompare(y);
    });
}

function populateModelsForFamily(family, byFamily) {
    const modelSelect = document.getElementById('preset-model-select');
    if (!modelSelect) return;
    const map = byFamily || getModelsByFamily();
    // Newest models first: reverse of the natural (numeric-aware) name order.
    const names = (map[family] || []).slice().sort(function(x, y) { return x.localeCompare(y, undefined, { numeric: true, sensitivity: 'base' }); }).reverse();
    modelSelect.innerHTML = '';
    names.forEach(function(name) {
        const option = document.createElement('option');
        option.value = name;
        option.textContent = getModelShortName(name);
        modelSelect.appendChild(option);
    });
    if (names.length > 0) modelSelect.value = names[0];
}

function populateModelDropdown() {
    const familySelect = document.getElementById('family-select');
    if (!familySelect) return;
    const byFamily = getModelsByFamily();
    const families = getSortedFamilies(byFamily);
    familySelect.innerHTML = '';
    families.forEach(function(family) {
        const option = document.createElement('option');
        option.value = family;
        option.textContent = family;
        familySelect.appendChild(option);
    });
    if (families.length > 0) {
        familySelect.value = families[0];
        populateModelsForFamily(families[0], byFamily);
    }
}

function getSelectedModelName() {
    const el = document.getElementById('preset-model-select');
    return el ? el.value : '';
}

function getSelectedConfig() {
    const name = getSelectedModelName();
    return (name && modelConfigs[name]) || null;
}

function onModelFamilyChange() {
    const familySelect = document.getElementById('family-select');
    if (!familySelect) return;
    populateModelsForFamily(familySelect.value);
    onModelSelect();
}

function onModelSelect() {
    updateModelInputsVisibility();
    updateCurrentFormulaReference();
    updateResultsArchBadge(getSelectedConfig());
    translateDynamicContent();
    // Recalculate immediately after the user picks a model (or model family).
    if (getSelectedConfig()) calculateCurrentModel();
}

function setTokenPreset(tokens) {
    const input = document.getElementById('token-input');
    if (input) input.value = String(tokens);
    syncTokenPresetChips();
    calculateCurrentModel();
}

function syncTokenPresetChips() {
    const input = document.getElementById('token-input');
    const current = input ? parseInt(input.value, 10) : NaN;
    document.querySelectorAll('.token-chip').forEach(function(btn) {
        const val = parseInt(btn.getAttribute('data-tokens'), 10);
        btn.classList.toggle('active', val === current);
    });
}

function updateResultsArchBadge(config) {
    const badge = document.getElementById('results-arch-badge');
    if (!badge) return;
    if (!config) { badge.classList.add('hidden'); badge.textContent = ''; return; }
    const typeLabel = getI18nText(getModelTypeKey(config));
    const parts = [typeLabel];
    if (config.is_dsv41) {
        parts[0] = 'DSv4.1';
        if (getPlatform().isAscend) parts.push(getI18nText('badge.swaReplay'));
    } else if (config.is_dsv4) {
        parts[0] = 'DSv4';
    } else if (config.is_linear_hybrid) {
        parts[0] = config.is_mla ? 'MLA + Linear' : (config.is_qwen4_exp ? 'GQA + QSA' : 'GQA + Linear');
    }
    parts.push(tpAffectsKvCache(config) ? getI18nText('badge.tpSharded') : getI18nText('badge.tpShared'));
    badge.textContent = parts.join(' · ');
    badge.classList.remove('hidden');
}

function buildKpiStripHtml(items) {
    if (!items || !items.length) return '';
    return '<div class="kpi-strip">' + items.map(function(it) {
        return '<div class="kpi-card">' +
            '<div class="kpi-label">' + it.label + '</div>' +
            '<div class="kpi-value">' + it.value + '</div>' +
            (it.sub ? '<div class="kpi-sub">' + it.sub + '</div>' : '') +
            '</div>';
    }).join('') + '</div>';
}

function buildBreakdownBarHtml(segments) {
    const valid = (segments || []).filter(function(s) { return s && s.bytes > 0; });
    if (valid.length < 2) return '';
    const total = valid.reduce(function(sum, s) { return sum + s.bytes; }, 0);
    if (total <= 0) return '';
    const bar = valid.map(function(s) {
        const pct = Math.max(0.5, (s.bytes / total) * 100);
        return '<div class="breakdown-seg" style="width:' + pct.toFixed(2) + '%;background:' + s.color + ';" title="' + s.label + ': ' + formatBytes(s.bytes) + '"></div>';
    }).join('');
    const legend = valid.map(function(s) {
        const pct = ((s.bytes / total) * 100).toFixed(1);
        return '<span class="breakdown-item"><span class="breakdown-dot" style="background:' + s.color + ';"></span>' + s.label + ' ' + pct + '% (' + formatBytes(s.bytes) + ')</span>';
    }).join('');
    return '<div class="breakdown-wrap"><div class="breakdown-bar">' + bar + '</div><div class="breakdown-legend">' + legend + '</div></div>';
}

function scheduleRecalculate(immediate, mode) {
    if (recalcTimer) { clearTimeout(recalcTimer); recalcTimer = null; }
    const run = function() {
        const targetMode = mode || lastCalcMode;
        if (!getSelectedConfig()) return;
        if (targetMode === 'maxTokens') calculateCurrentMaxTokens();
        else calculateCurrentModel();
    };
    if (immediate) run();
    else recalcTimer = setTimeout(run, 150);
}

function getPlatform() {
    const el = document.getElementById('platform-select');
    return Core.getPlatform(el ? el.value : 'vllm');
}

function getStandardPlatform() { return getPlatform(); }
function getHybridPlatform() { return getPlatform(); }

function getHybridBlockSize(platform) {
    const el = document.getElementById('hybrid-base-block-size');
    const fallback = platform && platform.isAscend ? 128 : 256;
    return (el && parseInt(el.value)) || fallback;
}

function getHybridChunkPrefill() {
    const el = document.getElementById('hybrid-chunk-prefill');
    return (el && parseInt(el.value)) || 2048;
}

function currentHybridModelName() {
    const el = document.getElementById('preset-model-select');
    return el ? el.value : '';
}

function updatePlatformHint() {
    const platform = getPlatform();
    const hint = document.getElementById('platform-hint');
    if (hint) hint.textContent = getI18nText('platformHint.' + (platform.id === 'vllm' ? 'vllm' : (platform.isA5 ? 'a5' : 'a2')));
    const blockHint = document.getElementById('block-size-hint');
    if (blockHint) blockHint.textContent = getI18nText('blockSizeHint', { default: platform.defaultBlockSize, short: platform.short });
}

function updateStandardPlatformHint() { updatePlatformHint(); }

function onPlatformChange() {
    const platform = getPlatform();
    const bs = document.getElementById('block-size');
    if (bs) bs.value = platform.defaultBlockSize;
    updatePlatformHint();
    updateModelInputsVisibility();
    updateCurrentFormulaReference();
    updateResultsArchBadge(getSelectedConfig());
    scheduleRecalculate(true);
}

function onStandardPlatformChange() { onPlatformChange(); }

function updateModelSummary(config) {
    const el = document.getElementById('model-summary');
    if (!el) return;
    if (!config) { el.textContent = ''; return; }
    let text = getI18nText('modelSummary.type', { type: getI18nText(getModelTypeKey(config)) });
    if (config.is_dsv4) text += ' ' + getI18nText('modelSummary.dsv4');
    else if (config.is_dsv41) text += ' ' + getI18nText('modelSummary.dsv41');
    else if (config.is_linear_hybrid) text += ' ' + getI18nText('modelSummary.hybridLinear', { dtype: config.dtype || 'bfloat16' });
    if (!tpAffectsKvCache(config)) text += ' ' + getI18nText('modelSummary.tpIndependent');
    el.textContent = text;
}

function setGroupVisible(id, visible) {
    const el = document.getElementById(id);
    if (!el) return;
    if (visible) el.classList.remove('hidden');
    else el.classList.add('hidden');
}

function updateModelInputsVisibility() {
    const config = getSelectedConfig();
    const platform = getPlatform();
    const hybrid = isHybridConfig(config);
    const standardDsa = !!(config && !hybrid && ((config.kv_lora_rank && config.qk_rope_head_dim && config.index_head_dim && !config.compress_ratios) || config.sparse_attention));
    setGroupVisible('tp-group', tpAffectsKvCache(config));
    setGroupVisible('standard-dtype-group', !!config && !hybrid);
    setGroupVisible('standard-block-size-group', !!config && !hybrid);
    setGroupVisible('indexer-precision-group', standardDsa);
    setGroupVisible('hybrid-kv-dtype-group', !!(config && (config.is_dsv4 || config.is_dsv41) && platform.isAscend));
    const showV41PageLayout = !!(config && config.is_dsv41 && platform.isAscend);
    setGroupVisible('hybrid-vllm-block-size-group', !!(config && (config.is_dsv4 || showV41PageLayout)));
    setGroupVisible('hybrid-chunk-prefill-group', !!(config && (config.is_linear_hybrid || config.is_dsv4)));
    setGroupVisible('dsv4-draft-group', !!(config && config.is_dsv4));
    setGroupVisible('hybrid-mtp-group', !!(config && config.mtp_supported && !config.is_dsv4));
    updateHybridBlockSizeOptions();
    updateHybridDtypeOptions();
    updateModelSummary(config);
}

function updateHybridInputsVisibility() { updateModelInputsVisibility(); }

function updateHybridDtypeOptions() {
    const platform = getPlatform();
    const select = document.getElementById('hybrid-kv-dtype');
    if (!select) return;
    Array.from(select.options).forEach(function(opt) {
        if (opt.value === 'fp8') opt.disabled = !platform.isA5;
        if (opt.value === 'int8') opt.disabled = platform.isA5;
    });
    const selected = select.selectedOptions && select.selectedOptions[0];
    if (selected && selected.disabled) select.value = 'auto';
}

function onHybridDeploymentChange() { onPlatformChange(); }

function updateHybridFormulaReferenceFromInputs() { updateCurrentFormulaReference(); }

function updateHybridBlockSizeOptions() {
    const select = document.getElementById('hybrid-base-block-size');
    if (!select) return;
    const platform = getPlatform();
    const config = getSelectedConfig();
    const isV41 = !!(config && config.is_dsv41);
    // V4.1 Ascend supports block sizes 32/64/96/128 (int8_swa_bf16 needs the same set).
    const opts = platform.isAscend ? (isV41 ? [32, 64, 96, 128] : [32, 64, 128]) : [256];
    const fallback = platform.isAscend ? 128 : 256;
    const cur = parseInt(select.value) || fallback;
    select.innerHTML = '';
    for (const v of opts) {
        const o = document.createElement('option');
        o.value = String(v);
        o.textContent = String(v);
        select.appendChild(o);
    }
    select.value = String(opts.includes(cur) ? cur : fallback);
}

function updateCurrentFormulaReference() {
    const config = getSelectedConfig();
    const modelName = getSelectedModelName();
    if (!config) { updateFormulaReference(null); return; }
    if (isHybridConfig(config)) updateHybridFormulaReference(modelName);
    else updateFormulaReference(config);
    attachDetailSections();
    translateDynamicContent();
}

function onHybridModelSelect() { onModelSelect(); }

function calculateCurrentModel() {
    lastCalcMode = 'kv';
    const config = getSelectedConfig();
    updateResultsArchBadge(config);
    if (isHybridConfig(config)) calculateHybrid();
    else calculateKVCache();
}

function calculateCurrentMaxTokens() {
    lastCalcMode = 'maxTokens';
    const config = getSelectedConfig();
    updateResultsArchBadge(config);
    if (isHybridConfig(config)) calculateHybridMaxTokens();
    else calculateMaxTokens();
}

// Bottom "Current Model Formula Reference" card for the Hybrid tab:
// linear-attention hybrid vs DeepSeek V4 (sparse attention) have different formulas.
function updateHybridFormulaReference(modelName) {
    const container = document.getElementById('dynamic-formula-container');
    if (!container) return;
    const config = modelConfigs[modelName];
    const platform = getHybridPlatform();
    if (!config) {
        container.innerHTML = '<div class="empty-state" style="padding: 1.5rem 0;"><div class="subtitle">' + getI18nText('empty.formula') + '</div></div>';
        return;
    }
    if (config.is_linear_hybrid) {
        const isMLA = !!config.is_mla;
        const isGLM = !!config.is_glm5next;
        const tp = parseInt(document.getElementById('tp').value) || 1;
        const mtpEl = document.getElementById('hybrid-mtp');
        const mtp = config.mtp_supported && mtpEl ? mtpEl.checked : false;
        const p = deriveLinearHybridParams(config, tp, platform.isAscend, mtp);
        const kernel = Core.resolveLinearHybridKernel(isMLA, platform.isAscend);
        const headerLabel = isGLM
            ? 'MLA + KDA + Indexer hybrid (GLM-5.3-Flash)'
            : (isMLA ? 'MLA + KDA linear hybrid (Kimi-K3)'
                : (config.is_qwen4_exp ? 'GQA + QSA linear hybrid (Qwen3.8-Flash-Next / Qwen4)' : 'GQA + linear hybrid'));
        const html = [
            '<div class="formula-card">',
            '    <div class="formula-header">' + headerLabel + '</div>',
            '    <div class="formula-content">',
            '        <div class="formula-main">' + getI18nText('lh.lead') + '</div>',
            '        <div class="formula-meta-pills">',
            '            <span class="formula-meta-pill">' + getI18nText('dsv4.pillPlatform') + ': <strong>' + platform.short + '</strong></span>',
            '            <span class="formula-meta-pill">' + getI18nText('lh.pillKernel') + ': <strong>' + kernel + '</strong></span>',
            '            <span class="formula-meta-pill">' + getI18nText('lh.pillFaType') + ': <strong>' + (isMLA ? 'MLA (×1)' : 'GQA (×TP)') + '</strong></span>',
            '            <span class="formula-meta-pill">' + getI18nText('lh.pillMambaGroups') + ': <strong>' + p.numMambaGroups + '</strong></span>',
            '        </div>',
            '        <div class="table-scroll"><table class="reference-table">',
            '            <thead><tr><th>' + getI18nText('formula.colMetric') + '</th><th>' + getI18nText('formula.colFormula') + '</th><th>' + getI18nText('formula.colSize') + '</th></tr></thead>',
            '            <tbody>',
            '                <tr><th>' + getI18nText('lh.metricMambaState') + '</th><td class="formula-cell">ssm ' + p.ssmSize.toLocaleString() + ' B + conv ' + p.convSize.toLocaleString() + ' B</td><td class="num-cell">' + p.mambaTotal.toLocaleString() + ' B (' + formatBytes(p.mambaTotal) + ')</td></tr>',
            '                <tr><th>' + getI18nText('lh.metricBlockSize') + '</th><td class="formula-cell">' + p.blockSizeFormula + '</td><td class="num-cell">' + p.blockSize.toLocaleString() + ' ' + getI18nText('kpi.tokensUnit') + '</td></tr>',
            '                <tr><th>' + getI18nText('lh.metricPageSize') + '</th><td class="formula-cell">' + p.pageSizeFormula + '</td><td class="num-cell">' + p.pageSize.toLocaleString() + ' B (' + formatBytes(p.pageSize) + ')</td></tr>',
            '                <tr><th>' + getI18nText('lh.metricBlockData') + '</th><td class="formula-cell">' + p.blockDataSizeFormula + '</td><td class="num-cell">' + p.blockDataSize.toLocaleString() + ' B (' + formatBytes(p.blockDataSize) + ')</td></tr>',
            '            </tbody>',
            '        </table></div>',
            '        <ul class="mini-list">',
            '            <li>' + getI18nText('lh.noteBlocks') + '</li>',
            '            <li>' + getI18nText(isMLA ? 'lh.noteTpMla' : 'lh.noteTpGqa') + '</li>',
            '            <li>' + getI18nText('lh.noteChunk') + '</li>',
            '        </ul>',
            '    </div>',
            '</div>'
        ].join('');
        container.innerHTML = html;
        return;
    }
    if (config.is_dsv4) {
        const bsEl = document.getElementById('hybrid-base-block-size');
        const bs = bsEl ? (parseInt(bsEl.value) || (platform.isAscend ? 128 : 256)) : (platform.isAscend ? 128 : 256);
        const kvDtypeEl = document.getElementById('hybrid-kv-dtype');
        const kvDtype = platform.isAscend ? (kvDtypeEl ? kvDtypeEl.value : 'auto') : 'auto';
        const draftEl = document.getElementById('dsv4-draft-mode');
        const draftMode = draftEl ? draftEl.value : 'dspark';
        let p;
        try {
            p = deriveDSv4Params(config, bs, platform.id, kvDtype, draftMode);
        } catch (e) {
            container.innerHTML = '<div class="warning-box"><strong>Unsupported combination:</strong> ' + e.message + '</div>';
            return;
        }
        const pagePill = p.pagePads
            ? '<span class="formula-meta-pill">' + getI18nText('dsv4.pillPageTable') + ' (' + p.pageTableKey + '): <strong>[' + p.pageLayout.join(', ') + ']</strong> · ' + p.pagePads[0].toLocaleString() + ' / ' + p.pagePads[1].toLocaleString() + ' B</span>'
            : '';
        const html = [
            '<div class="formula-card">',
            '    <div class="formula-header">DeepSeek V4 (MLA + SWA + Compressor)</div>',
            '    <div class="formula-content">',
            '        <div class="formula-main">' + getI18nText('dsv4.formulaLead') + '</div>',
            '        <div class="formula-meta-pills">',
            '            <span class="formula-meta-pill">' + getI18nText('dsv4.pillPlatform') + ': <strong>' + platform.short + '</strong></span>',
            '            <span class="formula-meta-pill">' + getI18nText('dsv4.pillDtype') + ': <strong>' + p.kvDtype + '</strong></span>',
            '            <span class="formula-meta-pill">' + getI18nText('dsv4.pillRows') + ': <strong>' + p.rows.main + ' / ' + p.rows.swa + ' / ' + p.rows.indexer + ' B</strong></span>',
            '            <span class="formula-meta-pill">' + getI18nText('dsv4.pillHashBs') + ': <strong>' + p.hashBlockSize + ' ' + getI18nText('kpi.tokensUnit') + '</strong></span>',
            pagePill,
            '        </div>',
            '        <div class="table-scroll"><table class="reference-table">',
            '            <thead><tr><th>' + getI18nText('formula.colMetric') + '</th><th>' + getI18nText('formula.colFormula') + '</th><th>' + getI18nText('formula.colSize') + '</th></tr></thead>',
            '            <tbody>',
            '                <tr><th>' + getI18nText('dsv4.metricHbm') + '</th><td class="formula-cell">' + p.hbmFormula + '</td><td class="num-cell">' + p.hbmBlockDataSize.toLocaleString() + ' B (' + formatBytes(p.hbmBlockDataSize) + ')</td></tr>',
            '                <tr><th>' + getI18nText('dsv4.metricFa') + '</th><td class="formula-cell">round_up(' + p.faFormula + ', 4096)</td><td class="num-cell">' + p.faFile.toLocaleString() + ' B (' + formatBytes(p.faFile) + ')</td></tr>',
            '                <tr><th>' + getI18nText('dsv4.metricWa') + '</th><td class="formula-cell">round_up(' + p.waFormula + ', 4096)</td><td class="num-cell">' + p.waFile.toLocaleString() + ' B (' + formatBytes(p.waFile) + ')</td></tr>',
            '                <tr><th>' + getI18nText('dsv4.metricTotal') + '</th><td class="formula-cell">FA + WA</td><td class="num-cell">' + (p.faFile + p.waFile).toLocaleString() + ' B (' + formatBytes(p.faFile + p.waFile) + ')</td></tr>',
            '            </tbody>',
            '        </table></div>',
            '        <ul class="mini-list">',
            '            <li>' + getI18nText('dsv4.noteTp') + '</li>',
            '            <li>' + getI18nText('dsv4.noteArch') + '</li>',
            '            <li>' + getI18nText('dsv4.notePlatform') + '</li>',
            '        </ul>',
            '    </div>',
            '</div>'
        ].join('');
        container.innerHTML = html;
        return;
    }
    if (config.is_dsv41) {
        const kvDtypeEl = document.getElementById('hybrid-kv-dtype');
        const kvDtype = platform.isAscend ? (kvDtypeEl ? kvDtypeEl.value : 'auto') : 'auto';
        const tokens = parseInt(document.getElementById('token-input').value) || 4096;
        const opts = { blockSize: getHybridBlockSize(platform), chunkPrefill: getHybridChunkPrefill() };
        let p;
        try { p = Core.deriveDSv41Params(config, platform.id, kvDtype, tokens, opts); }
        catch (e) { container.innerHTML = '<div class="warning-box"><strong>Unsupported combination:</strong> ' + e.message + '</div>'; return; }
        if (p.isPagePacked) {
            const slotRowsHtml = p.sources.map(function(src) {
                const foldedTag = src.foldedIndexPageBytes ? ' (+' + src.foldedIndexPageBytes.toLocaleString() + ' folded)' : '';
                return '<tr>' +
                    '<td>' + (src.label || src.id) + '</td>' +
                    '<td>' + (src.ratioLabel || src.ratio) + '</td>' +
                    '<td>' + src.logicalPageBytes.toLocaleString() + ' B' + foldedTag + '</td>' +
                    '<td>' + p.swaPageBytes.toLocaleString() + ' B</td>' +
                    '<td>' + (src.statePageBytes ? src.statePageBytes.toLocaleString() + ' B' : '—') + '</td>' +
                    '<td class="num-cell">' + src.capacityBytes.toLocaleString() + ' B</td>' +
                    '<td>' + src.paddingBytes.toLocaleString() + ' B</td>' +
                    '</tr>';
            }).join('');
            const logicalPerTok = (p.logicalBytesPerBlock / p.blockSize).toFixed(0);
            const physPerTok = (p.poolBytesPerBlock / p.blockSize).toFixed(0);
            const totalRowHtml = '<tr>' +
                '<th>' + getI18nText('dsv41.slotTable.total') + '</th>' +
                '<td>—</td>' +
                '<td class="num-cell">' + p.logicalBytesPerBlock.toLocaleString() + ' B (' + logicalPerTok + ' B/tok)</td>' +
                '<td>—</td>' +
                '<td>—</td>' +
                '<td class="num-cell">' + p.poolBytesPerBlock.toLocaleString() + ' B (' + physPerTok + ' B/tok)</td>' +
                '<td class="num-cell">' + p.paddingBytesPerBlock.toLocaleString() + ' B (' + p.paddingRatio.toFixed(2) + '×)</td>' +
                '</tr>';
            const extraNotes = [];
            if (p.kvDtype === 'int8_swa_bf16') extraNotes.push('<li>' + getI18nText('dsv41.int8PackNote') + '</li>');
            if (p.isA5) extraNotes.push('<li>' + getI18nText('dsv41.foldedNote') + '</li>');
            const html = [
                '<div class="formula-card">',
                '    <div class="formula-header">' + getI18nText('dsv41.formulaTitle') + '</div>',
                '    <div class="formula-content">',
                '        <div class="formula-main">' + getI18nText('dsv41.pageFormulaMain') + '</div>',
                '        <div class="formula-meta-pills">',
                '            <span class="formula-meta-pill">' + getI18nText('dsv41.platformLabel') + ': <strong>' + platform.short + '</strong></span>',
                '            <span class="formula-meta-pill">' + getI18nText('dsv41.effectiveDtype') + ': <strong>' + p.kvDtype + '</strong></span>',
                '            <span class="formula-meta-pill">' + getI18nText('dsv41.blockSizeLabel') + ': <strong>' + p.blockSize + '</strong></span>',
                '            <span class="formula-meta-pill">' + getI18nText('dsv41.rowsLabel') + ': <strong>' + p.kvEntryBytes + ' / ' + (p.swaPageBytes / p.blockSize) + ' / ' + p.indexerEntryBytes + ' B</strong></span>',
                '        </div>',
                '        <div class="table-scroll"><table class="reference-table">',
                '            <thead><tr><th>' + getI18nText('dsv41.slotTable.source') + '</th><th>' + getI18nText('dsv41.slotTable.ratio') + '</th><th>' + getI18nText('dsv41.slotTable.longIndex') + '</th><th>' + getI18nText('dsv41.slotTable.swaPage') + '</th><th>' + getI18nText('dsv41.slotTable.statePage') + '</th><th>' + getI18nText('dsv41.slotTable.page') + '</th><th>' + getI18nText('dsv41.slotTable.padding') + '</th></tr></thead>',
                '            <tbody>' + slotRowsHtml + totalRowHtml + '</tbody>',
                '        </table></div>',
                '        <div class="formula-code">pool/block = ' + p.sources.map(function(s) { return s.capacityBytes.toLocaleString(); }).join(' + ') + ' = ' + p.poolBytesPerBlock.toLocaleString() + ' B' + (p.faBytesPerBlock !== p.poolBytesPerBlock ? '<br>UCM FA/block = round_up(' + p.poolBytesPerBlock.toLocaleString() + ', 4096) = ' + p.faBytesPerBlock.toLocaleString() + ' B' : '') + '<br>HBM = floor(' + p.tokens.toLocaleString() + '/' + p.blockSize + ') × ' + p.poolBytesPerBlock.toLocaleString() + ' = ' + p.hashBlocks.toLocaleString() + ' × ' + p.poolBytesPerBlock.toLocaleString() + ' = ' + p.hbmOccupancyBytes.toLocaleString() + ' B<br>' + getI18nText('dsv41.replayShort') + '</div>',
                '        <ul class="mini-list">',
                extraNotes.join(''),
                '            <li>' + getI18nText('dsv41.pageNote') + '</li>',
                '            <li>' + getI18nText('dsv41.tpNote') + '</li>',
                '        </ul>',
                '    </div>',
                '</div>'
            ].join('');
            container.innerHTML = html;
            return;
        }
        const html = [
            '<div class="formula-card">',
            '    <div class="formula-header">' + getI18nText('dsv41.formulaTitle') + '</div>',
            '    <div class="formula-content">',
            '        <div class="formula-main">' + getI18nText('dsv41.formulaMain') + '</div>',
            '        <div class="formula-meta-pills">',
            '            <span class="formula-meta-pill">' + getI18nText('dsv41.platformLabel') + ': <strong>' + platform.short + '</strong></span>',
            '            <span class="formula-meta-pill">' + getI18nText('dsv41.effectiveDtype') + ': <strong>' + p.kvDtype + '</strong></span>',
            '            <span class="formula-meta-pill">' + getI18nText('dsv41.kvEntry') + ' / ' + getI18nText('dsv41.idxEntry') + ': <strong>' + p.kvEntryBytes + ' / ' + p.indexerEntryBytes + ' B</strong></span>',
            '        </div>',
            '        <div class="formula-code">entries = ' + p.ratio2Sources + ' × floor(' + p.tokens + '/2) + ' + p.ratio1Sources + ' × ' + p.tokens + ' = ' + p.entries.toLocaleString() + '<br>bytes/seq = ' + p.entries.toLocaleString() + ' × (' + p.kvEntryBytes + ' + ' + p.indexerEntryBytes + ') = ' + p.bytesPerSequence.toLocaleString() + ' B<br>bytes/token = ' + p.bytesPerToken.toFixed(2) + ' B</div>',
            '        <ul class="mini-list">',
            '            <li>' + getI18nText('dsv41.cudaNote') + '</li>',
            '            <li>KV source layers: ' + p.kvSourceLayers.join(', ') + ' (ratio-2: ' + p.ratio2Sources + ', ratio-1: ' + p.ratio1Sources + ')</li>',
            '            <li>' + getI18nText('dsv41.tpNote') + '</li>',
            '        </ul>',
            '    </div>',
            '</div>'
        ].join('');
        container.innerHTML = html;
        return;
    }
    container.innerHTML = '<div class="empty-state" style="padding: 1.5rem 0;"><div class="subtitle">No formula is available for this model yet.</div></div>';
}

// ============================================================
// Detect Model Architecture Type (Standard Models Only)
// ============================================================

function detectArchitectureType(config) {
    // Check if it's a hybrid model (various indicators for mixed/hybrid/sparse attention)
    // Support nested config (text_config) for multimodal models

    const textConfig = config.text_config || config;

    const hybridIndicators = [
        // DeepSeek V4 style
        config.compress_ratios,
        // MiMo style: hybrid_layer_pattern or swa_* fields
        config.hybrid_layer_pattern,
        config.swa_num_key_value_heads,
        config.swa_num_attention_heads,
        config.swa_head_dim,
        config.add_swa_attention_sink_bias,
        // General sliding window indicators
        config.sliding_window,
        config.window_attention,
        config.attention_window,
        // Qwen/Gemma style: layer_types array in text_config
        (textConfig.layer_types && Array.isArray(textConfig.layer_types) &&
         textConfig.layer_types.some(t => t !== 'full_attention')),
        // Linear attention indicators (Qwen3.6)
        textConfig.linear_attention,
        textConfig.linear_num_key_heads,
        textConfig.linear_key_head_dim,
        // Gemma-4 global attention
        textConfig.global_head_dim,
        textConfig.num_global_key_value_heads,
        // Other indicators
        config.mixed_attention,
        (config.full_attention_layers && config.sliding_attention_layers),
        (config.full_attention_layers && config.linear_attention_layers),
        (config.attention_layers && typeof config.attention_layers === 'object'),
        (Array.isArray(config.attention_type) || Array.isArray(config.layer_attention_type)),
        (config.attention_mode && ['sliding', 'linear', 'mixed', 'sparse'].includes(config.attention_mode.toLowerCase()))
    ];

    const isHybridModel = hybridIndicators.some(indicator => indicator);

    // DSA: MLA + Lightning Indexer
    const isDSA = config.kv_lora_rank && config.qk_rope_head_dim && config.index_head_dim && !config.compress_ratios;

    // MLA: has kv_lora_rank and qk_rope_head_dim (no index_head_dim)
    const isMLA = config.kv_lora_rank && config.qk_rope_head_dim && !config.index_head_dim && !config.compress_ratios;

    // GQA with explicit head_dim
    const isMSA = !!config.sparse_attention;
    const isGQA = config.head_dim && !isMLA && !isDSA && !isMSA && !isHybridModel;

    return {
        isDSA,
        isMLA,
        isGQA,
        isMSA,
        isHybridModel,
        kv_heads: config.num_key_value_heads,
        num_attention_heads: config.num_attention_heads
    };
}

// ============================================================
// Calculate KV Cache Size (Standard Models)
// ============================================================

async function calculateKVCache() {
    clearResults();

    const tokenInput = document.getElementById('token-input').value.trim();
    const tokens = parseInt(tokenInput);
    const dtype = document.getElementById('dtype-select').value;

    if (!tokenInput || isNaN(tokens) || tokens <= 0) {
        displayError('Invalid Input', 'Please enter a valid positive number for tokens.');
        return;
    }

    let config;
    let modelName;
    let hasError = false;

    const calculateBtn = document.querySelector('button[onclick="calculateCurrentModel()"]');
    const originalText = calculateBtn ? calculateBtn.innerHTML : '';
    if (calculateBtn) {
        calculateBtn.innerHTML = '<span>⏳</span> <span>Calculating...</span>';
        calculateBtn.disabled = true;
    }

    try {
        const presetSelect = document.getElementById('preset-model-select');
        modelName = presetSelect.value;
        if (!modelName || !modelConfigs[modelName]) {
            displayError('Model Not Found', 'The selected preset model configuration is not available.');
            hasError = true;
            throw new Error('Model not found');
        }
        config = modelConfigs[modelName];

        if (!config || !config.num_attention_heads || !config.num_hidden_layers || (!config.hidden_size && !config.head_dim)) {
            displayError('Invalid Configuration', 'The model configuration is incomplete.');
            hasError = true;
            throw new Error('Incomplete model configuration');
        }

        const result = performCalculation(config, tokens, dtype, modelName);
        displayResults(result);

    } catch (error) {
        if (!hasError) console.error('Calculation error:', error);
    } finally {
        if (calculateBtn) {
            calculateBtn.innerHTML = originalText;
            calculateBtn.disabled = false;
        }
    }
}

// ============================================================
// Core Calculation: KV Cache Size (Standard Models, block granularity)
// ============================================================

// Format a byte count into a compact "GiB / MiB / KiB" string.
function formatBytes(bytes) {
    if (bytes >= Math.pow(1024, 3)) return (bytes / Math.pow(1024, 3)).toFixed(4) + ' GiB';
    if (bytes >= Math.pow(1024, 2)) return (bytes / Math.pow(1024, 2)).toFixed(2) + ' MiB';
    if (bytes >= 1024) return (bytes / 1024).toFixed(2) + ' KiB';
    return bytes + ' B';
}

function performCalculation(config, tokens, dtype, modelName) {
    const batchSize = parseInt(document.getElementById('batch-size').value) || 1;
    const tp = parseInt(document.getElementById('tp').value) || 1;
    const platform = getStandardPlatform();
    const blockSize = parseInt(document.getElementById('block-size').value) || platform.defaultBlockSize;
    const dtypeSizes = { 'float32': 4, 'float16': 2, 'bfloat16': 2, 'int8': 1, 'fp8': 1 };
    const dtypeSize = dtypeSizes[dtype] || 2;
    const indexerPrecisionEl = document.getElementById('indexer-precision');
    const indexerPrecision = indexerPrecisionEl ? indexerPrecisionEl.value : 'auto';
    const modelArch = detectArchitectureType(config);
    const spec = Core.computeStandardSpec(config, {
        tp: tp, blockSize: blockSize, dtypeSize: dtypeSize,
        indexerPrecision: indexerPrecision, isAscend: platform.isAscend, modelArch: modelArch
    });

    // Only full blocks (with hash) are dumped to UCM and persist in HBM.
    const blocksPerRequest = Math.floor(tokens / blockSize);
    const totalBlocks = batchSize * blocksPerRequest;
    const hashBlocksPerRequest = Math.floor(tokens / blockSize);
    const totalHashBlocks = batchSize * hashBlocksPerRequest;
    const loopSwaLayers = spec.loopSwaLayers || 0;
    const loopSwaWindow = spec.loopSwaWindow || 0;
    const loopSwaBytesPerReq = loopSwaLayers > 0
        ? loopSwaLayers * Math.min(tokens, loopSwaWindow) * spec.mainLayerBytes
        : 0;
    const hbmOccupancyBytes = totalHashBlocks * spec.blockDataSize + batchSize * loopSwaBytesPerReq;
    // GQA: every TP rank stores its own head shard. MLA/DSA: latent is
    // replicated in HBM but UCM stores one copy across TP ranks.
    const tpFactor = spec.rankShared ? 1 : tp;
    const totalBytes = totalBlocks * spec.blockDataSize * tpFactor + batchSize * loopSwaBytesPerReq * tpFactor;

    return {
        modelName: modelName, tokens: tokens, batchSize: batchSize, tp: tp, blockSize: blockSize,
        dtype: dtype, dtypeSize: dtypeSize, config: config, platform: platform,
        archLabel: spec.archLabel, rankShared: spec.rankShared, kvHeads: spec.kvHeads,
        kvHeadsPerRank: spec.kvHeadsPerRank, hdim: spec.hdim,
        mainLayerBytes: spec.mainLayerBytes, indexerBytes: spec.indexerBytes,
        indexerPrecision: spec.indexerPrecision, warnings: spec.warnings,
        loopSwaLayers: loopSwaLayers, loopSwaWindow: loopSwaWindow,
        loopSwaBytesPerReq: loopSwaBytesPerReq,
        blockDataSize: spec.blockDataSize, blockFormula: spec.blockFormula,
        blocksPerRequest: blocksPerRequest, totalBlocks: totalBlocks, tpFactor: tpFactor,
        totalBytes: totalBytes, totalGiB: totalBytes / Math.pow(1024, 3),
        totalMiB: totalBytes / Math.pow(1024, 2),
        hashBlocksPerRequest: hashBlocksPerRequest, totalHashBlocks: totalHashBlocks,
        hbmOccupancyBytes: hbmOccupancyBytes, showHybridWarning: modelArch.isHybridModel
    };
}

// ============================================================
// Calculate Maximum Tokens (Standard Models)
// ============================================================

async function calculateMaxTokens() {
    clearResults();

    const gpuMemoryInput = document.getElementById('gpu-memory-input').value.trim();
    const gpuMemoryGiB = parseFloat(gpuMemoryInput);
    const dtype = document.getElementById('dtype-select').value;

    if (!gpuMemoryInput || isNaN(gpuMemoryGiB) || gpuMemoryGiB <= 0) {
        displayError('Invalid Input', 'Please enter a valid GPU memory size.');
        return;
    }

    let config;
    let modelName;

    const calculateBtn = document.querySelector('button[onclick="calculateCurrentMaxTokens()"]');
    const originalText = calculateBtn ? calculateBtn.innerHTML : '';
    if (calculateBtn) {
        calculateBtn.innerHTML = '<span>⏳</span> <span>Calculating...</span>';
        calculateBtn.disabled = true;
    }

    try {
        const presetSelect = document.getElementById('preset-model-select');
        modelName = presetSelect.value;
        config = modelConfigs[modelName];

        const result = calculateMaxTokensForMemory(config, gpuMemoryGiB, dtype, modelName);
        displayMaxTokensResults(result);

    } catch (error) {
        console.error('Max tokens calculation error:', error);
    } finally {
        if (calculateBtn) {
            calculateBtn.innerHTML = originalText;
            calculateBtn.disabled = false;
        }
    }
}

function calculateMaxTokensForMemory(config, gpuMemoryGiB, dtype, modelName) {
    const tp = parseInt(document.getElementById('tp').value) || 1;
    const platform = getStandardPlatform();
    const blockSize = parseInt(document.getElementById('block-size').value) || platform.defaultBlockSize;
    const dtypeSizes = { 'float32': 4, 'float16': 2, 'bfloat16': 2, 'int8': 1, 'fp8': 1 };
    const dtypeSize = dtypeSizes[dtype] || 2;
    const indexerPrecisionEl = document.getElementById('indexer-precision');
    const indexerPrecision = indexerPrecisionEl ? indexerPrecisionEl.value : 'auto';
    const modelArch = detectArchitectureType(config);
    const spec = Core.computeStandardSpec(config, {
        tp: tp, blockSize: blockSize, dtypeSize: dtypeSize,
        indexerPrecision: indexerPrecision, isAscend: platform.isAscend, modelArch: modelArch
    });
    const totalMemoryBytes = gpuMemoryGiB * Math.pow(1024, 3);
    let maxBlocks = Math.floor(totalMemoryBytes / spec.blockDataSize);
    if (spec.loopSwaLayers > 0) {
        let lo = 0, hi = maxBlocks;
        while (lo < hi) {
            const mid = Math.ceil((lo + hi) / 2);
            const loopBytes = spec.loopSwaLayers * Math.min(mid * blockSize, spec.loopSwaWindow) * spec.mainLayerBytes;
            if (mid * spec.blockDataSize + loopBytes <= totalMemoryBytes) lo = mid;
            else hi = mid - 1;
        }
        maxBlocks = lo;
    }
    const maxTokens = maxBlocks * blockSize;
    const loopSwaBytesPerReq = spec.loopSwaLayers > 0
        ? spec.loopSwaLayers * Math.min(maxTokens, spec.loopSwaWindow) * spec.mainLayerBytes
        : 0;
    return {
        modelName: modelName, tp: tp, blockSize: blockSize, gpuMemoryGiB: gpuMemoryGiB,
        dtype: dtype, dtypeSize: dtypeSize, platform: platform, archLabel: spec.archLabel,
        rankShared: spec.rankShared, kvHeads: spec.kvHeads, kvHeadsPerRank: spec.kvHeadsPerRank,
        hdim: spec.hdim, indexerBytes: spec.indexerBytes, indexerPrecision: indexerPrecision,
        warnings: spec.warnings, maxBlocks: maxBlocks, maxTokens: maxTokens,
        loopSwaLayers: spec.loopSwaLayers || 0, loopSwaWindow: spec.loopSwaWindow || 0,
        loopSwaBytesPerReq: loopSwaBytesPerReq,
        blockDataSize: spec.blockDataSize, blockFormula: spec.blockFormula,
        isHybridModel: modelArch.isHybridModel, config: config
    };
}

// ============================================================
// Hybrid Models Calculation
// ============================================================
// DeepSeek V4 (sparse-attention hybrid) — calculation logic removed; to be
// reimplemented from scratch (pure model config lives in model-configs.js).

function calculateHybrid() {
    clearResults();

    const modelName = document.getElementById('preset-model-select').value;

    // Dispatch: linear-attention hybrid models have their own derivation path;
    // DeepSeek V4 (sparse-attention hybrid) has its own derivation too.
    if (modelConfigs[modelName] && modelConfigs[modelName].is_linear_hybrid) {
        calculateLinearHybrid();
        return;
    }
    if (modelConfigs[modelName] && modelConfigs[modelName].is_dsv4) {
        calculateDSv4();
        return;
    }
    if (modelConfigs[modelName] && modelConfigs[modelName].is_dsv41) {
        calculateDSv41();
        return;
    }

    displayError('Model Not Found', 'Unknown hybrid model.');
}

// ============================================================
// Linear-Attention Hybrid Models (HLA: Qwen3.6 / Kimi-K3)
// ============================================================

// Ceiling-division helper.
function cdiv(a, b) { return Math.ceil(a / b); }

// Round up x to the next multiple of alignment.
function roundUp(x, alignment) { return Math.ceil(x / alignment) * alignment; }

// GCD and LCM helpers (for alignment_tokens computation).
function gcd(a, b) { return b === 0 ? a : gcd(b, a % b); }
function lcm(a, b) { return (a * b) / gcd(a, b); }

// Count full blocks that have hash (are cached) for a SlidingWindow group.
//   need = cdiv(sw - 1, lbs)  — consecutive blocks needed for a hit
//   per_segment = alignment // lbs  — blocks per alignment segment
//   need >= per_segment → all full blocks reachable
//   need < per_segment → only the last `need` blocks of each segment are reachable
function reachableHashCount(tokens, lbs, sw, alignment) {
    const need = cdiv(sw - 1, lbs);
    const perSegment = Math.floor(alignment / lbs);
    const numFull = Math.floor(tokens / lbs);
    if (need >= perSegment) return numFull;
    return Math.floor(numFull / perSegment) * need
         + Math.max(0, numFull % perSegment - (perSegment - need));
}

// Derive vLLM block_size, page_size, block_data_size and GDN state sizes for a
// linear-attention hybrid model straight from its config. Shared by the
// dump-volume and max-tokens calculations.
// `mtp`: when true, MTP adds one extra full-attn tuple (num_tensors += 1);
//        page_size is unchanged, so block_data_size grows by one page_size.
//        fa_blocks / mamba_blocks / num_mamba_groups are unaffected (MTP reuses
//        the FA group's block ids).
function deriveLinearHybridParams(config, tp, isAscend, mtp) {
    return Core.deriveLinearHybridParams(config, tp, isAscend, mtp);
}

// One card when HBM (single-card) and UCM dump totals are identical; otherwise two cards.
function buildCacheSummaryCard(opts) {
    if (opts.hbmBytes === opts.ucmBytes) {
        return [
            '<div class="result-display" style="text-align: center; margin-bottom: 1rem;">',
            '    <div class="result-value" style="font-size: 1.8rem; font-weight: 700; color: var(--accent-success);">' + formatBytes(opts.hbmBytes) + '</div>',
            '    <div class="result-label" style="font-size: 0.8rem; color: var(--text-secondary);">' + opts.mergedLabel + '</div>',
            '    <div class="result-label" style="font-size: 0.7rem; color: var(--text-secondary);">' + opts.mergedDetail + '</div>',
            '</div>'
        ].join('');
    }
    return [
        '<div class="result-display" style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem;">',
        '    <div style="text-align: center;">',
        '        <div class="result-value" style="font-size: 1.8rem; font-weight: 700; color: var(--accent-success);">' + formatBytes(opts.hbmBytes) + '</div>',
        '        <div class="result-label" style="font-size: 0.8rem; color: var(--text-secondary);">' + opts.hbmLabel + '</div>',
        '        <div class="result-label" style="font-size: 0.7rem; color: var(--text-secondary);">' + opts.hbmDetail + '</div>',
        '    </div>',
        '    <div style="text-align: center;">',
        '        <div class="result-value" style="font-size: 1.8rem; font-weight: 700; color: var(--accent-primary);">' + formatBytes(opts.ucmBytes) + '</div>',
        '        <div class="result-label" style="font-size: 0.8rem; color: var(--text-secondary);">' + opts.ucmLabel + '</div>',
        '        <div class="result-label" style="font-size: 0.7rem; color: var(--text-secondary);">' + opts.ucmDetail + '</div>',
        '    </div>',
        '</div>'
    ].join('');
}

function calculateLinearHybrid() {
    const modelName = document.getElementById('preset-model-select').value;
    const config = modelConfigs[modelName];
    if (!config || !config.is_linear_hybrid) {
        displayError('Model Not Found', 'Linear-attention hybrid model configuration not found.');
        return;
    }

    const platform = getHybridPlatform();
    const isAscend = platform.isAscend;
    const tokens = parseInt(document.getElementById('token-input').value) || 4096;
    const batchSize = parseInt(document.getElementById('batch-size').value) || 1;
    const tp = parseInt(document.getElementById('tp').value) || 1;
    const chunkPrefill = parseInt(document.getElementById('hybrid-chunk-prefill').value) || 2048;
    const mtp = config.mtp_supported ? document.getElementById('hybrid-mtp').checked : false;

    if (tokens <= 0 || batchSize <= 0 || tp <= 0) {
        displayError('Invalid Input', 'Tokens, batch size, and TP must be positive.');
        return;
    }

    const p = deriveLinearHybridParams(config, tp, isAscend, mtp);

    // Block counts (0-hit dump scenario)
    // Only full blocks (with hash) are dumped to UCM and persist in HBM.
    // Partial block has no hash → not dumped, freed to free_deque head (immediate reuse).
    const faBlocksPerReq = Math.floor(tokens / p.blockSize);
    const faBlocks = batchSize * faBlocksPerReq;
    const actualChunk = Math.floor(chunkPrefill / p.blockSize) * p.blockSize; // align down to block_size
    const numChunks = actualChunk > 0 ? cdiv(tokens, actualChunk) : 1;
    const mambaBlocks = batchSize * numChunks * p.numMambaGroups;

    // TP factors for UCM dump (the key MLA vs GQA difference)
    //   MLA full-attn latent is rank-shared → UCM stores one copy across TP ranks (×1)
    //   GQA full-attn KV is head-sharded → UCM dumps every TP rank (×TP)
    //   Linear/mamba state is head-sharded for both → UCM dumps every TP rank (×TP)
    const faTpFactor = p.isMLA ? 1 : tp;
    const mambaTpFactor = tp;

    const totalBytes = faBlocks * p.blockDataSize * faTpFactor + mambaBlocks * p.blockDataSize * mambaTpFactor;
    const totalGiB = totalBytes / Math.pow(1024, 3);

    // HBM occupancy: full FA blocks + mamba state blocks (all have hash, no reachable mask)
    const faHashPerReq = Math.floor(tokens / p.blockSize);
    const mambaHashPerReq = numChunks * p.numMambaGroups;
    const hashBlocksPerReq = faHashPerReq + mambaHashPerReq;
    const totalHashBlocks = batchSize * hashBlocksPerReq;
    const hbmOccupancyBytes = totalHashBlocks * p.blockDataSize;

    const summaryCard = buildCacheSummaryCard({
        hbmBytes: hbmOccupancyBytes,
        ucmBytes: totalBytes,
        hbmLabel: 'KV Cache HBM Occupancy ' + (batchSize > 1 ? '(' + batchSize + ' reqs)' : '(1 req)'),
        ucmLabel: 'KV Cache UCM Dump ' + (batchSize > 1 ? '(' + batchSize + ' reqs)' : '(1 req)'),
        hbmDetail: totalHashBlocks.toLocaleString() + ' hash blocks × ' + p.blockDataSize.toLocaleString() + ' B = ' + formatBytes(hbmOccupancyBytes),
        ucmDetail: totalBytes.toLocaleString() + ' B = ' + totalGiB.toFixed(4) + ' GiB',
        mergedLabel: 'KV Cache Occupancy (HBM = UCM, ' + (batchSize > 1 ? batchSize + ' reqs' : '1 req') + ')',
        mergedDetail: totalHashBlocks.toLocaleString() + ' hash blocks × ' + p.blockDataSize.toLocaleString() + ' B = ' + formatBytes(hbmOccupancyBytes)
    });
    const bytesPerTokHbm = tokens > 0 ? (hbmOccupancyBytes / batchSize / tokens) : 0;
    const kpiStrip = buildKpiStripHtml([
        { label: getI18nText('kpi.bytesPerToken'), value: formatBytes(Math.round(bytesPerTokHbm)) },
        { label: getI18nText('kpi.blockSize'), value: p.blockSize.toLocaleString() + ' ' + getI18nText('kpi.tokensUnit') },
        { label: getI18nText('kpi.blocksPerReq'), value: hashBlocksPerReq.toLocaleString(), sub: 'FA ' + faHashPerReq + ' + Mamba ' + mambaHashPerReq }
    ]);
    const breakdownBar = buildBreakdownBarHtml([
        { label: 'FA', bytes: faBlocks * p.blockDataSize * faTpFactor, color: 'var(--accent-primary)' },
        { label: 'Mamba', bytes: mambaBlocks * p.blockDataSize * mambaTpFactor, color: '#f59e0b' }
    ]);
    const resultsContainer = document.getElementById('results-container');
    resultsContainer.innerHTML = `
        ${summaryCard}
        ${kpiStrip}
        ${breakdownBar}

        <!-- Sub-panel 1: Model Configuration -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>⚙️</span>
                <span>Model Configuration</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem; font-family: inherit;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.375rem;">
                    <div style="color: var(--text-secondary);">Model:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${modelName.split('/')[1] || modelName}</div>
                    <div style="color: var(--text-secondary);">Architecture:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.archLabel}</div>
                    <div style="color: var(--text-secondary);">Total layers:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${config.num_hidden_layers} (${p.numFull} full + ${p.numLinear} linear)${p.mtp ? ' + 1 MTP' : ''}</div>
                    <div style="color: var(--text-secondary);">KVCacheTensors:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.numTensors}${p.mtp ? ' (incl. MTP tuple)' : ''}</div>
                    <div style="color: var(--text-secondary);">Mamba groups:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.numMambaGroups}</div>
                    <div style="color: var(--text-secondary);">FA type:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.faArchLabel}</div>
                    <div style="color: var(--text-secondary);">Model dtype:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.modelDtype} (${p.modelDtypeSize} B) — FA / conv</div>
                    <div style="color: var(--text-secondary);">ssm dtype:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.ssmDtype} (${p.ssmDtypeSize} B) — mamba state</div>
                    <div style="color: var(--text-secondary);">Linear heads:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.linKeyHeads} key / ${p.linValueHeads} value × ${p.linKeyDim}/${p.linValueDim}</div>
                    <div style="color: var(--text-secondary);">Platform:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${platform.label}</div>
                </div>
            </div>
        </div>

        <!-- Sub-panel 2: KV Cache HBM Occupancy -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>💾</span>
                <span>KV Cache HBM Occupancy (single card, after prefill)</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem; margin-bottom: 0.5rem;">
                    <div style="color: var(--text-secondary);">FA hash blocks / req:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">⌊${tokens.toLocaleString()}/${p.blockSize}⌋ = ${faHashPerReq}</div>
                    <div style="color: var(--text-secondary);">Mamba hash blocks / req:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${numChunks} chunks × ${p.numMambaGroups} groups = ${mambaHashPerReq}</div>
                    <div style="color: var(--text-secondary);">Total hash blocks:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${batchSize} × ${hashBlocksPerReq} = ${totalHashBlocks.toLocaleString()}</div>
                    <div style="color: var(--text-secondary);">× block_data_size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.blockDataSize.toLocaleString()} B</div>
                </div>
                <div style="margin-top: 0.5rem; padding-top: 0.4rem; border-top: 1px dashed var(--border-color);">
                    <strong style="color: var(--accent-success);">HBM occupancy:</strong> ${totalHashBlocks.toLocaleString()} × ${p.blockDataSize.toLocaleString()} = ${hbmOccupancyBytes.toLocaleString()} B = ${formatBytes(hbmOccupancyBytes)}
                </div>
                <div style="font-size: 0.68rem; color: var(--text-secondary); margin-top: 0.3rem; line-height: 1.4;">
                    FA + mamba state blocks all have hash (no reachable mask). Single-card: block_data_size already accounts for TP.
                </div>
            </div>
        </div>

        <!-- Sub-panel 4: KV Cache UCM Dump -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>🧮</span>
                <span>KV Cache UCM Dump (across all TP ranks)</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem;">
                    <div style="color: var(--text-secondary);">Tokens / request:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${tokens.toLocaleString()}</div>
                    <div style="color: var(--text-secondary);">Batch size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${batchSize}</div>
                    <div style="color: var(--text-secondary);">vLLM block_size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.blockSize}</div>
                    <div style="color: var(--text-secondary);">FA blocks:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${batchSize} × ⌊${tokens.toLocaleString()}/${p.blockSize}⌋ = ${faBlocks.toLocaleString()}</div>
                    <div style="color: var(--text-secondary);">Chunk prefill:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${chunkPrefill} → aligned ${actualChunk} → ${numChunks} chunks</div>
                    <div style="color: var(--text-secondary);">Mamba blocks:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${batchSize} × ${numChunks} × ${p.numMambaGroups} = ${mambaBlocks.toLocaleString()}</div>
                </div>
                <div style="margin-top: 0.5rem; padding: 0.4rem; background: var(--accent-soft); border-radius: 4px; font-family: monospace; font-size: 0.68rem;">
                    FA: ${faBlocks.toLocaleString()} × ${p.blockDataSize.toLocaleString()} × ${faTpFactor} ${p.isMLA ? '(MLA rank-shared → TP0)' : '(GQA → all TP)'} = ${(faBlocks * p.blockDataSize * faTpFactor).toLocaleString()} B<br>
                    Mamba: ${mambaBlocks.toLocaleString()} × ${p.blockDataSize.toLocaleString()} × ${mambaTpFactor} (state head-sharded → all TP) = ${(mambaBlocks * p.blockDataSize * mambaTpFactor).toLocaleString()} B
                </div>
                <div style="margin-top: 0.5rem; padding-top: 0.4rem; border-top: 1px dashed var(--border-color);">
                    <strong style="color: var(--accent-primary);">Total dump:</strong> ${formatBytes(faBlocks * p.blockDataSize * faTpFactor)} + ${formatBytes(mambaBlocks * p.blockDataSize * mambaTpFactor)} = ${formatBytes(totalBytes)}
                </div>
            </div>
        </div>
    `;
    moveDetailCards();
}

// Maximum tokens for a linear-attention hybrid model on a single GPU.
// HBM peak = null_block(1) + mamba rolling window (2 × num_mamba_groups) + full-attn blocks.
//   max_tokens = (total_blocks − 1 − 2×num_mamba_groups) × block_size
function calculateLinearMaxTokens() {
    const modelName = document.getElementById('preset-model-select').value;
    const config = modelConfigs[modelName];
    if (!config || !config.is_linear_hybrid) {
        displayError('Model Not Found', 'Linear-attention hybrid model configuration not found.');
        return;
    }

    const platform = getHybridPlatform();
    const isAscend = platform.isAscend;
    const gpuMemoryGiB = parseFloat(document.getElementById('gpu-memory-input').value) || 42;
    const tp = parseInt(document.getElementById('tp').value) || 1;
    const mtp = config.mtp_supported ? document.getElementById('hybrid-mtp').checked : false;

    if (gpuMemoryGiB <= 0 || tp <= 0) {
        displayError('Invalid Input', 'GPU memory and TP must be positive.');
        return;
    }

    const p = deriveLinearHybridParams(config, tp, isAscend, mtp);

    const totalMemoryBytes = gpuMemoryGiB * Math.pow(1024, 3);
    const totalBlocks = Math.floor(totalMemoryBytes / p.blockDataSize);
    const nullBlocks = 1;                       // block_id=0 reserved by BlockPool, never freed
    const mambaPeak = 2 * p.numMambaGroups;     // rolling window: pre-copy source + running state
    const reserved = nullBlocks + mambaPeak;
    const availableFaBlocks = Math.max(0, totalBlocks - reserved);
    const maxTokens = availableFaBlocks * p.blockSize;

    const resultsContainer = document.getElementById('results-container');
    resultsContainer.innerHTML = `
        <div class="result-display" style="text-align: center; margin-bottom: 1rem;">
            <div class="result-value" style="font-size: 1.8rem; font-weight: 700; color: var(--accent-success);">${maxTokens.toLocaleString()}</div>
            <div class="result-label" style="font-size: 0.8rem; color: var(--text-secondary);">Max tokens for one request on a single GPU ${tp > 1 ? '(TP=' + tp + ')' : ''}</div>
            <div class="result-label" style="font-size: 0.7rem; color: var(--text-secondary);">= ${availableFaBlocks.toLocaleString()} full-attn blocks × ${p.blockSize} tokens/block</div>
        </div>

        <!-- Sub-panel 1: Model Configuration -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>⚙️</span>
                <span>Model Configuration</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem; font-family: inherit;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.375rem;">
                    <div style="color: var(--text-secondary);">Model:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${modelName.split('/')[1] || modelName}</div>
                    <div style="color: var(--text-secondary);">Architecture:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.archLabel}</div>
                    <div style="color: var(--text-secondary);">Mamba groups:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.numMambaGroups}</div>
                    <div style="color: var(--text-secondary);">FA type:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.faArchLabel}</div>
                    <div style="color: var(--text-secondary);">Platform:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${platform.label}</div>
                    <div style="color: var(--text-secondary);">GPU memory:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${gpuMemoryGiB} GiB</div>
                </div>
            </div>
        </div>

        <!-- Sub-panel 2: Block Data Size -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>📦</span>
                <span>Block Data Size</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem; margin-bottom: 0.5rem;">
                    <div style="color: var(--text-secondary);">vLLM block_size:</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${p.blockSize} tokens/block</div>
                    <div style="color: var(--text-secondary);">block_data_size:</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${p.blockDataSize.toLocaleString()} B = ${formatBytes(p.blockDataSize)}</div>
                </div>
                <div style="font-size: 0.68rem; color: var(--text-primary); background: var(--accent-soft); padding: 0.4rem; border-radius: 4px; font-family: monospace;">
                    block_size = ${p.blockSizeFormula}<br>
                    page_size = ${p.pageSizeFormula}<br>
                    block_data_size = ${p.blockDataSizeFormula}
                </div>
            </div>
        </div>

        <!-- Sub-panel 3: Max Tokens Calculation -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>🔢</span>
                <span>Max Tokens Calculation</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div class="formula-breakdown">
                    <div class="formula-step">
                        <span class="formula-step-label">GPU memory:</span>
                        <span class="formula-step-value">${(gpuMemoryGiB * 1024).toFixed(0)} MiB</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">÷ block_data_size:</span>
                        <span class="formula-step-value">${p.blockDataSize.toLocaleString()} B</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">= total blocks:</span>
                        <span class="formula-step-value">${totalBlocks.toLocaleString()}</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">− null block:</span>
                        <span class="formula-step-value">1 (BlockPool reserves block_id=0)</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">− mamba peak:</span>
                        <span class="formula-step-value">${p.numMambaGroups} × 2 = ${mambaPeak} (rolling window: pre-copy + running)</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">= full-attn blocks:</span>
                        <span class="formula-step-value">${availableFaBlocks.toLocaleString()}</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">× block_size:</span>
                        <span class="formula-step-value">${p.blockSize}</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">= max tokens:</span>
                        <span class="formula-step-value" style="color: var(--accent-success); font-weight: 600;">${maxTokens.toLocaleString()}</span>
                    </div>
                </div>
            </div>
        </div>
    `;
    moveDetailCards();
}

// ============================================================
// DeepSeek V4 (sparse-attention hybrid: MLA indexer + SWA + Compressor)
// ============================================================
// All formulas derived from model config (compress_ratios, head_dim,
// index_head_dim, sliding_window, dtypes) and verified against
// design_hma_fawa_connector.md Appendix A + hma_connector.py:579-602.

// Mirror of vLLM's _approximate_gcd: pick d in [lb, max(sizes)] minimizing
// total round-up padding Σ(cdiv(s,d)*d - s).
function approximateGcd(sizes, lb) {
    let bestD = lb, bestPad = Infinity;
    const hi = Math.max(...sizes);
    for (let d = lb; d <= hi; d++) {
        let pad = 0;
        for (const s of sizes) pad += cdiv(s, d) * d - s;
        if (pad < bestPad) { bestPad = pad; bestD = d; }
    }
    return bestD;
}

// Derive the three block-data-sizes for DeepSeek V4 from config.
//   bs   : cache_config.block_size (Ascend 32/64/128, CUDA 32/64/128/256)
//   mtp  : whether speculative decode adds 1 MTP layer
function deriveDSv4Params(config, bs, hardwareId, kvDtype, mtp) {
    return Core.deriveDSv4Params(config, bs, hardwareId, kvDtype, mtp);
}

function calculateDSv4() {
    const modelName = document.getElementById('preset-model-select').value;
    const config = modelConfigs[modelName];
    if (!config || !config.is_dsv4) {
        displayError('Model Not Found', 'DeepSeek V4 configuration not found.');
        return;
    }
    const platform = getHybridPlatform();
    const isAscend = platform.isAscend;
    let bs = parseInt(document.getElementById('hybrid-base-block-size').value) || (platform.isAscend ? 128 : 256);
    const draftEl = document.getElementById('dsv4-draft-mode');
    const draftMode = draftEl ? draftEl.value : 'dspark';
    const tokens = parseInt(document.getElementById('token-input').value) || 4096;
    const batchSize = parseInt(document.getElementById('batch-size').value) || 1;
    const chunkPrefill = parseInt(document.getElementById('hybrid-chunk-prefill').value) || 2048;

    const kvDtypeEl = document.getElementById('hybrid-kv-dtype');
    const kvDtype = platform.isAscend ? (kvDtypeEl ? kvDtypeEl.value : 'auto') : 'auto';
    if (isAscend && ![32, 64, 128].includes(bs)) {
        displayError('Invalid Base Block Size', 'Ascend only supports base block size 32/64/128.');
        return;
    }
    if (tokens <= 0 || batchSize <= 0) {
        displayError('Invalid Input', 'Tokens and batch size must be positive.');
        return;
    }

    let p;
    try { p = deriveDSv4Params(config, bs, platform.id, kvDtype, draftMode); } catch (e) { displayError('Unsupported Configuration', e.message); return; }

    // UCM dump (0-hit), TP-partitioned → ×1. FA is dumped every hash block in
    // both modes; WA differs:
    //   block-wise (default): WA dumped at every hash-block boundary
    //   chunk-wise:           WA dumped only at chunk-end boundaries (1 per chunk)
    const numHashBlocks = Math.floor(tokens / p.hashBlockSize);
    const totalHashBlocks = batchSize * numHashBlocks;
    // chunk aligned to hash_block_size (WA is dumped at hash-block boundaries)
    const actualChunk = Math.max(p.hashBlockSize,
        Math.floor(chunkPrefill / p.hashBlockSize) * p.hashBlockSize);
    const numChunks = cdiv(tokens, actualChunk);
    const totalChunks = batchSize * numChunks;

    const blockwiseBytes = totalHashBlocks * (p.faFile + p.waFile);
    const chunkwiseBytes = totalHashBlocks * p.faFile + totalChunks * p.waFile;

    // HBM occupancy: FA full blocks (all have hash) + WA reachable blocks (reachable mask)
    let hashBlocksPerReq = 0;
    const groupHashDetails = [];
    for (const g of p.groups) {
        const numFull = Math.floor(tokens / g.lbs);
        let hashCount;
        if (g.isFA) {
            hashCount = numFull;
        } else {
            hashCount = reachableHashCount(tokens, g.lbs, g.sw, p.alignmentTokens);
        }
        hashBlocksPerReq += hashCount;
        groupHashDetails.push({name: g.name, lbs: g.lbs, numFull, hashCount, isFA: g.isFA, sw: g.sw});
    }
    const totalHBMHashBlocks = batchSize * hashBlocksPerReq;
    const hbmOccupancyBytes = totalHBMHashBlocks * p.hbmBlockDataSize;

    const dsv4BytesPerTok = tokens > 0 ? (hbmOccupancyBytes / batchSize / tokens) : 0;
    const dsv4KpiStrip = buildKpiStripHtml([
        { label: getI18nText('kpi.bytesPerToken'), value: formatBytes(Math.round(dsv4BytesPerTok)) },
        { label: getI18nText('kpi.blockSize'), value: p.hashBlockSize.toLocaleString() + ' ' + getI18nText('kpi.tokensUnit') },
        { label: getI18nText('kpi.blocksPerReq'), value: hashBlocksPerReq.toLocaleString(), sub: 'UCM ' + numHashBlocks + ' hash blks' }
    ]);
    const dsv4Breakdown = buildBreakdownBarHtml([
        { label: 'FA', bytes: totalHashBlocks * p.faFile, color: 'var(--accent-primary)' },
        { label: 'WA (block-wise)', bytes: totalHashBlocks * p.waFile, color: '#f59e0b' }
    ]);
    const resultsContainer = document.getElementById('results-container');
    resultsContainer.innerHTML = `
        <div class="result-display" style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem;">
            <div style="text-align: center;">
                <div class="result-value" style="font-size: 1.8rem; font-weight: 700; color: var(--accent-success);">${formatBytes(hbmOccupancyBytes)}</div>
                <div class="result-label" style="font-size: 0.8rem; color: var(--text-secondary);">KV Cache HBM Occupancy ${batchSize > 1 ? `(${batchSize} reqs)` : '(1 req)'}</div>
                <div class="result-label" style="font-size: 0.7rem; color: var(--text-secondary);">${totalHBMHashBlocks.toLocaleString()} hash blocks × ${p.hbmBlockDataSize.toLocaleString()} B = ${formatBytes(hbmOccupancyBytes)}</div>
            </div>
            <div style="text-align: center;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; margin-bottom: 0.3rem;">
                    <div>
                        <div class="result-value" style="font-size: 1.4rem; font-weight: 700; color: var(--accent-primary);">${formatBytes(blockwiseBytes)}</div>
                        <div class="result-label" style="font-size: 0.65rem; color: var(--accent-primary);">block-wise WA</div>
                        <div class="result-label" style="font-size: 0.6rem; color: var(--text-secondary);">WA per hash block</div>
                    </div>
                    <div>
                        <div class="result-value" style="font-size: 1.4rem; font-weight: 700; color: var(--accent-primary);">${formatBytes(chunkwiseBytes)}</div>
                        <div class="result-label" style="font-size: 0.65rem; color: var(--accent-primary);">chunk-wise WA</div>
                        <div class="result-label" style="font-size: 0.6rem; color: var(--text-secondary);">WA per chunk-end</div>
                    </div>
                </div>
                <div class="result-label" style="font-size: 0.8rem; color: var(--text-secondary);">KV Cache UCM Dump ${batchSize > 1 ? `(${batchSize} reqs)` : '(1 req)'} (TP ×1)</div>
            </div>
        </div>
        ${dsv4KpiStrip}
        ${dsv4Breakdown}

        <!-- Sub-panel 1: Model Configuration -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header"><span>⚙️</span><span>Model Configuration</span></div>
            <div class="formula-content" style="font-size: 0.7rem; font-family: inherit;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.375rem;">
                    <div style="color: var(--text-secondary);">Model:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${modelName.split('/')[1] || modelName}</div>
                    <div style="color: var(--text-secondary);">Architecture:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">DS V4 (MLA indexer + SWA + Compressor)</div>
                    <div style="color: var(--text-secondary);">Layers (C4A/C128A/SWA-only):</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.numC4a} / ${p.numC128a} / ${p.numSwaOnly} (decoder ${p.numTotalDecoder})</div>
                    <div style="color: var(--text-secondary);">num_layer_tuples:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.numLayerTuples}${p.draftLayers > 0 ? ' + ' + p.draftLayers + (p.draftLayers === 3 ? ' DSpark' : ' MTP') : ' (draft off)'}</div>
                    <div style="color: var(--text-secondary);">Base block size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.bs}</div>
                    <div style="color: var(--text-secondary);">hash_block_size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.hashBlockSize} tokens</div>
                    <div style="color: var(--text-secondary);">head_dim / index / window:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.headDim} / ${p.indexHeadDim} / ${p.windowSize}</div>
                    <div style="color: var(--text-secondary);">Platform:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${platform.label}</div>
                    <div style="color: var(--text-secondary);">Effective KV dtype:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.kvDtype}</div>
                    <div style="color: var(--text-secondary);">Rows (main/SWA/indexer):</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.rows.main} / ${p.rows.swa} / ${p.rows.indexer} B</div>
                    ${p.pagePads ? '<div style="color: var(--text-secondary);">DSV4 page table:</div><div style="color: var(--text-primary); font-weight: 500;">[' + p.pageLayout.join(', ') + '] · pads ' + p.pagePads.map(x => x.toLocaleString()).join(' / ') + ' B</div>' : ''}
                </div>
            </div>
        </div>

        <!-- Sub-panel 2: KV Cache HBM Occupancy -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header"><span>💾</span><span>KV Cache HBM Occupancy (single card, after prefill)</span></div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.25rem; margin-bottom: 0.4rem; font-weight: 600; font-size: 0.65rem; color: var(--text-secondary);">
                    <div>Group</div><div>Full blocks</div><div>Hash blocks (cached)</div>
                </div>
                ${groupHashDetails.map(g => `
                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.25rem; font-size: 0.68rem;">
                    <div style="color: ${g.isFA ? 'var(--accent-success)' : 'var(--accent-warning)'};">${g.name}${g.isFA ? ' (FA)' : ' (WA)'}</div>
                    <div style="color: var(--text-primary);">⌊${tokens.toLocaleString()}/${g.lbs}⌋ = ${g.numFull}</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${g.hashCount}${!g.isFA && g.hashCount < g.numFull ? ` <span style="font-size: 0.6rem; color: var(--text-secondary);">(reachable: need=${cdiv(g.sw-1,g.lbs)}, per_seg=${Math.floor(p.alignmentTokens/g.lbs)})</span>` : ''}</div>
                </div>`).join('')}
                <div style="margin-top: 0.5rem; padding: 0.4rem; background: var(--accent-soft); border-radius: 4px; font-family: monospace; font-size: 0.68rem;">
                    Hash blocks / req: ${groupHashDetails.map(g => g.hashCount).join(' + ')} = ${hashBlocksPerReq}<br>
                    Total hash blocks: ${batchSize} × ${hashBlocksPerReq} = ${totalHBMHashBlocks.toLocaleString()}<br>
                    HBM occupancy: ${totalHBMHashBlocks.toLocaleString()} × ${p.hbmBlockDataSize.toLocaleString()} = ${hbmOccupancyBytes.toLocaleString()} B = ${formatBytes(hbmOccupancyBytes)}
                </div>
                <div style="font-size: 0.68rem; color: var(--text-secondary); margin-top: 0.3rem; line-height: 1.4;">
                    FA groups: all full blocks have hash. WA groups: only reachable blocks (segment tail <code>need</code> blocks) have hash; the rest are allocated but not cached (freed to free_deque head, immediate reuse). Single-card: hbm_block_data_size is per-block_id, shared across all groups.
                </div>
            </div>
        </div>

        <!-- Sub-panel 5: KV Cache UCM Dump -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header"><span>🧮</span><span>KV Cache UCM Dump (across all TP ranks)</span></div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem;">
                    <div style="color: var(--text-secondary);">Tokens / request:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${tokens.toLocaleString()}</div>
                    <div style="color: var(--text-secondary);">Batch size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${batchSize}</div>
                    <div style="color: var(--text-secondary);">hash blocks / request:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">⌊${tokens.toLocaleString()}/${p.hashBlockSize}⌋ = ${numHashBlocks}</div>
                    <div style="color: var(--text-secondary);">Total hash blocks:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${batchSize} × ${numHashBlocks} = ${totalHashBlocks.toLocaleString()}</div>
                    <div style="color: var(--text-secondary);">chunks / request:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">⌈${tokens.toLocaleString()}/${actualChunk}⌉ = ${numChunks} (chunk prefill ${chunkPrefill} → aligned ${actualChunk})</div>
                    <div style="color: var(--text-secondary);">Total chunks:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${batchSize} × ${numChunks} = ${totalChunks.toLocaleString()}</div>
                </div>
                <div style="margin-top: 0.5rem; padding: 0.4rem; background: var(--accent-soft); border-radius: 4px; font-family: monospace; font-size: 0.68rem;">
                    <strong style="color: var(--accent-primary);">block-wise (default, WA per hash block):</strong><br>
                    ${totalHashBlocks.toLocaleString()} × (${p.faFile.toLocaleString()} + ${p.waFile.toLocaleString()}) × 1 = ${blockwiseBytes.toLocaleString()} B = ${formatBytes(blockwiseBytes)}<br>
                    <strong style="color: var(--accent-primary);">chunk-wise (WA per chunk-end):</strong><br>
                    ${totalHashBlocks.toLocaleString()} × ${p.faFile.toLocaleString()} + ${totalChunks.toLocaleString()} × ${p.waFile.toLocaleString()} = ${chunkwiseBytes.toLocaleString()} B = ${formatBytes(chunkwiseBytes)}
                </div>
                <div style="font-size: 0.68rem; color: var(--text-secondary); margin-top: 0.3rem;">
                    FA dumped every hash block in both modes; WA differs (every hash block vs every chunk-end). TP-partitioned → ×1.
                </div>
            </div>
        </div>
    `;
    moveDetailCards();
}

// Maximum tokens for DeepSeek V4 on a single GPU.
// HBM holds: null(1) + FA resident blocks (whole request) + WA peak (one chunk).
//   Ascend: FA = G0(C4 MLA, tb=bs×4) + G1(C128 MLA, tb=bs×128); WA = G2/G3 SWA + G4/G5 comp
//   CUDA:   FA = G0(MLA, tb=bs);                       WA = G1/G2 SWA + G3/G4 comp
function calculateDSv4MaxTokens() {
    const modelName = document.getElementById('preset-model-select').value;
    const config = modelConfigs[modelName];
    if (!config || !config.is_dsv4) {
        displayError('Model Not Found', 'DeepSeek V4 configuration not found.');
        return;
    }
    const platform = getHybridPlatform();
    const isAscend = platform.isAscend;
    let bs = parseInt(document.getElementById('hybrid-base-block-size').value) || (platform.isAscend ? 128 : 256);
    const draftEl = document.getElementById('dsv4-draft-mode');
    const draftMode = draftEl ? draftEl.value : 'dspark';
    const gpuMemoryGiB = parseFloat(document.getElementById('gpu-memory-input').value) || 42;
    const chunkPrefill = parseInt(document.getElementById('hybrid-chunk-prefill').value) || 2048;

    const kvDtypeEl = document.getElementById('hybrid-kv-dtype');
    const kvDtype = platform.isAscend ? (kvDtypeEl ? kvDtypeEl.value : 'auto') : 'auto';
    if (isAscend && ![32, 64, 128].includes(bs)) {
        displayError('Invalid vLLM Block Size', 'Ascend only supports 32/64/128.');
        return;
    }
    if (gpuMemoryGiB <= 0) {
        displayError('Invalid Input', 'GPU memory must be positive.');
        return;
    }

    let p;
    try { p = deriveDSv4Params(config, bs, platform.id, kvDtype, draftMode); } catch (e) { displayError('Unsupported Configuration', e.message); return; }
    const totalMemoryBytes = gpuMemoryGiB * Math.pow(1024, 3);
    const hbmBlocks = Math.floor(totalMemoryBytes / p.hbmBlockDataSize);

    // chunk aligned to base block size (bs is a multiple of every group's block size)
    const actualChunk = Math.max(bs, Math.floor(chunkPrefill / bs) * bs);

    // WA peak = one chunk's worth of all window groups
    let waPeak, waBreakdown, residentTbs, faLabel;
    if (isAscend) {
        const g2g3 = 2 * cdiv(actualChunk, bs);                 // G2/G3 SWA, tb=bs
        const g4 = cdiv(actualChunk, bs / 16);                  // G4 C4 comp, tb=bs/16
        const g5 = cdiv(actualChunk, platform.isA5 ? bs / 8 : bs / 4);   // G5 C128 comp: A5 bs/8, A2/A3 bs/4
        waPeak = g2g3 + g4 + g5;
        waBreakdown = `G2/G3 SWA: 2×⌈${actualChunk}/${bs}⌉=${g2g3}, G4 C4comp: ⌈${actualChunk}/${bs / 16}⌉=${g4}, G5 C128comp: ⌈${actualChunk}/${platform.isA5 ? bs / 8 : bs / 4}⌉=${g5}`;
        residentTbs = [bs * 4, bs * 128];                      // G0, G1
        faLabel = 'G0 (C4 MLA, tb=' + (bs * 4) + ') + G1 (C128 MLA, tb=' + (bs * 128) + ')';
    } else {
        const g1g2 = 2 * cdiv(actualChunk, 64);                 // G1/G2 SWA, tb=64
        const g3 = cdiv(actualChunk, 4);                       // G3 C4 comp, tb=4
        const g4 = cdiv(actualChunk, 8);                       // G4 C128 comp, tb=8
        waPeak = g1g2 + g3 + g4;
        waBreakdown = `G1/G2 SWA: 2×⌈${actualChunk}/64⌉=${g1g2}, G3 C4comp: ⌈${actualChunk}/4⌉=${g3}, G4 C128comp: ⌈${actualChunk}/8⌉=${g4}`;
        residentTbs = [bs];                                      // G0 MLA
        faLabel = 'G0 (MLA, tb=' + bs + ')';
    }

    const nullBlock = 1;
    const R = hbmBlocks - nullBlock - waPeak;                  // blocks available for FA resident

    // Max seq with Σ ceil(seq/tb) ≤ R (binary search; bs is min token_block multiple)
    let maxTokens = 0;
    if (R >= 1) {
        const minTb = Math.min(...residentTbs);
        let lo = 0, hi = (R + 1) * minTb;                       // safe upper bound
        while (lo < hi) {
            const mid = Math.ceil((lo + hi + 1) / 2);
            const resident = residentTbs.reduce((s, tb) => s + cdiv(mid, tb), 0);
            if (resident <= R) lo = mid; else hi = mid - 1;
        }
        maxTokens = lo;
    }

    const resultsContainer = document.getElementById('results-container');
    resultsContainer.innerHTML = `
        <div class="result-display" style="text-align: center; margin-bottom: 1rem;">
            <div class="result-value" style="font-size: 1.8rem; font-weight: 700; color: var(--accent-success);">${maxTokens.toLocaleString()}</div>
            <div class="result-label" style="font-size: 0.8rem; color: var(--text-secondary);">Max tokens for one request on a single GPU</div>
            <div class="result-label" style="font-size: 0.7rem; color: var(--text-secondary);">FA resident ≤ ${R < 0 ? 0 : R} blocks (HBM ${hbmBlocks.toLocaleString()} − null 1 − WA peak ${waPeak})</div>
        </div>

        <!-- Sub-panel 1: Model Configuration -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header"><span>⚙️</span><span>Model Configuration</span></div>
            <div class="formula-content" style="font-size: 0.7rem; font-family: inherit;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.375rem;">
                    <div style="color: var(--text-secondary);">Model:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${modelName.split('/')[1] || modelName}</div>
                    <div style="color: var(--text-secondary);">vLLM block size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${bs} (${p.draftLayers === 3 ? 'DSpark 3L' : (p.draftLayers > 0 ? 'MTP ' + p.draftLayers + 'L' : 'draft off')})</div>
                    <div style="color: var(--text-secondary);">GPU memory:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${gpuMemoryGiB} GiB</div>
                    <div style="color: var(--text-secondary);">chunk prefill:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${chunkPrefill} → aligned ${actualChunk}</div>
                    <div style="color: var(--text-secondary);">Platform:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${platform.label}</div>
                </div>
            </div>
        </div>

        <!-- Sub-panel 2: HBM Block Data Size -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header"><span>💽</span><span>HBM Block Data Size (per block_id)</span></div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem;">
                    <div style="color: var(--text-secondary);">block_data_size:</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${p.hbmBlockDataSize.toLocaleString()} B = ${formatBytes(p.hbmBlockDataSize)}</div>
                    <div style="color: var(--text-secondary);">HBM blocks (pool):</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${hbmBlocks.toLocaleString()}</div>
                </div>
                <div style="font-size: 0.68rem; color: var(--text-secondary); margin-top: 0.3rem;">${platform.isAscend ? platform.label : 'CUDA'}: ${p.hbmFormula}</div>
            </div>
        </div>

        <!-- Sub-panel 3: Max Tokens Calculation -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header"><span>🔢</span><span>Max Tokens Calculation</span></div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div class="formula-breakdown">
                    <div class="formula-step"><span class="formula-step-label">HBM blocks:</span><span class="formula-step-value">${hbmBlocks.toLocaleString()}</span></div>
                    <div class="formula-step"><span class="formula-step-label">− null block:</span><span class="formula-step-value">1</span></div>
                    <div class="formula-step"><span class="formula-step-label">− WA peak (one chunk ${actualChunk}):</span><span class="formula-step-value">${waPeak.toLocaleString()}</span></div>
                    <div class="formula-step"><span class="formula-step-label">= FA resident budget R:</span><span class="formula-step-value">${R < 0 ? 0 : R}</span></div>
                </div>
                <div style="margin-top: 0.5rem; padding: 0.4rem; background: var(--accent-soft); border-radius: 4px; font-family: monospace; font-size: 0.68rem;">
                    FA resident (${faLabel}): Σ⌈seq/tb⌉ ≤ ${R < 0 ? 0 : R}<br>
                    WA peak: ${waBreakdown}
                </div>
                ${R < 0 ? `<div style="margin-top: 0.4rem; color: var(--accent-error); font-size: 0.7rem;">⚠ HBM too small — cannot fit even one chunk's WA blocks.</div>` : ''}
                <div style="margin-top: 0.5rem; padding-top: 0.4rem; border-top: 1px dashed var(--border-color);">
                    <strong style="color: var(--accent-success);">Max tokens:</strong> ${maxTokens.toLocaleString()}
                </div>
            </div>
        </div>
    `;
    moveDetailCards();
}

function calculateHybridMaxTokens() {
    clearResults();

    const modelName = document.getElementById('preset-model-select').value;

    if (modelConfigs[modelName] && modelConfigs[modelName].is_linear_hybrid) {
        calculateLinearMaxTokens();
        return;
    }
    if (modelConfigs[modelName] && modelConfigs[modelName].is_dsv4) {
        calculateDSv4MaxTokens();
        return;
    }
    if (modelConfigs[modelName] && modelConfigs[modelName].is_dsv41) {
        calculateDSv41MaxTokens();
        return;
    }

    displayError('Model Not Found', 'Unknown hybrid model.');
}

function dsv41ConfigCardHtml(modelName, config, platform, p) {
    const pageRows = p.isPagePacked ? [
        '            <div style="color: var(--text-secondary);">' + getI18nText('label.baseBlockSize') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.blockSize + '</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.poolPerBlock') + ':</div><div style="color: var(--text-primary); font-weight: 600;">' + p.poolBytesPerBlock.toLocaleString() + ' B</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.slotPages') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.sources.map(function(s) { return s.capacityBytes.toLocaleString(); }).join(' + ') + ' = ' + p.poolBytesPerBlock.toLocaleString() + ' B</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.swaStatePage') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.swaPageBytes.toLocaleString() + ' / ' + p.statePageBytes.toLocaleString() + ' B</div>'
    ].join('') : '';
    return [
        '<div class="formula-card" style="margin-bottom: 0.625rem;">',
        '    <div class="formula-header"><span>⚙️</span><span>Model Configuration</span></div>',
        '    <div class="formula-content" style="font-size: 0.7rem; font-family: inherit;">',
        '        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.375rem;">',
        '            <div style="color: var(--text-secondary);">Model:</div><div style="color: var(--text-primary); font-weight: 500;">' + getModelDisplayName(modelName) + '</div>',
        '            <div style="color: var(--text-secondary);">Architecture:</div><div style="color: var(--text-primary); font-weight: 500;">' + getI18nText('dsv41.arch') + '</div>',
        '            <div style="color: var(--text-secondary);">Platform:</div><div style="color: var(--text-primary); font-weight: 500;">' + platform.label + '</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.effectiveDtype') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.kvDtype + '</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.sourceLayers') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.kvSourceLayers.length + ' (' + p.kvSourceLayers.join(', ') + ')</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.ratio2') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.ratio2Sources + '</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.ratio1') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.ratio1Sources + '</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.headRow') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.headDim + ' / ' + p.indexHeadDim + ' / ' + p.slidingWindow + '</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.mtpRow') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + (config.num_hidden_layers || 0) + ' + ' + p.mtpLayers + '</div>',
        pageRows,
        '        </div>',
        '    </div>',
        '</div>'
    ].join('');
}

function calculateDSv41() {
    const modelName = getSelectedModelName();
    const config = modelConfigs[modelName];
    if (!config || !config.is_dsv41) {
        displayError('Model Not Found', 'DeepSeek V4.1 configuration not found.');
        return;
    }
    const platform = getHybridPlatform();
    const tokens = parseInt(document.getElementById('token-input').value) || 4096;
    const batchSize = parseInt(document.getElementById('batch-size').value) || 1;
    const tp = parseInt(document.getElementById('tp').value) || 1;
    const kvDtypeEl = document.getElementById('hybrid-kv-dtype');
    const kvDtype = platform.isAscend ? (kvDtypeEl ? kvDtypeEl.value : 'auto') : 'auto';
    const opts = { blockSize: getHybridBlockSize(platform), chunkPrefill: getHybridChunkPrefill() };
    if (tokens <= 0 || batchSize <= 0 || tp <= 0) {
        displayError('Invalid Input', 'Tokens, batch size, and TP must be positive.');
        return;
    }
    let p;
    try { p = Core.deriveDSv41Params(config, platform.id, kvDtype, tokens, opts); }
    catch (e) { displayError('Unsupported Configuration', e.message); return; }
    const perEntry = p.kvEntryBytes + p.indexerEntryBytes;
    const hbmBytes = batchSize * p.hbmOccupancyBytes;
    const ucmBytes = batchSize * p.ucmBlockwiseBytes;
    const batchLabel = batchSize > 1 ? '(' + batchSize + ' reqs)' : '(1 req)';
    const hbmDetail = p.isPagePacked
        ? batchSize + ' × ' + p.hashBlocks.toLocaleString() + ' hash blocks × ' + p.poolBytesPerBlock.toLocaleString() + ' B = ' + formatBytes(hbmBytes)
        : batchSize + ' × ' + p.entries.toLocaleString() + ' entries × ' + perEntry + ' B = ' + formatBytes(hbmBytes);
    const ucmDetail = p.isPagePacked
        ? batchSize + ' × ' + p.hashBlocks.toLocaleString() + ' hash blocks × ' + p.faBytesPerBlock.toLocaleString() + ' B = ' + formatBytes(ucmBytes)
        : hbmDetail;
    const summary = buildCacheSummaryCard({
        hbmBytes: hbmBytes,
        ucmBytes: ucmBytes,
        hbmLabel: 'KV Cache HBM Occupancy ' + batchLabel,
        ucmLabel: 'KV Cache UCM Dump ' + batchLabel + ' (TP ×1)',
        hbmDetail: hbmDetail,
        ucmDetail: ucmDetail,
        mergedLabel: getI18nText('dsv41.mergedLabel'),
        mergedDetail: hbmDetail
    });
    const kpiStrip = buildKpiStripHtml([
        { label: getI18nText('kpi.bytesPerToken'), value: p.bytesPerToken.toFixed(1) + ' B' },
        { label: getI18nText('kpi.blockSize'), value: p.blockSize.toLocaleString() + ' ' + getI18nText('kpi.tokensUnit') },
        { label: getI18nText('kpi.blocksPerReq'), value: (p.isPagePacked ? p.hashBlocks : p.entries).toLocaleString() }
    ]);
    const paddingBar = (p.isPagePacked && p.paddingBytesPerBlock > 0) ? buildBreakdownBarHtml([
        { label: getI18nText('dsv41.barLogical'), bytes: batchSize * p.hashBlocks * p.logicalBytesPerBlock, color: 'var(--accent-primary)' },
        { label: getI18nText('dsv41.barPadding'), bytes: batchSize * p.hashBlocks * p.paddingBytesPerBlock, color: '#f59e0b' }
    ]) : '';
    const resultsContainer = document.getElementById('results-container');
    if (resultsContainer) {
        resultsContainer.innerHTML = summary + kpiStrip + paddingBar + dsv41ConfigCardHtml(modelName, config, platform, p);
    }
    moveDetailCards();
}

function calculateDSv41MaxTokens() {
    const modelName = getSelectedModelName();
    const config = modelConfigs[modelName];
    if (!config || !config.is_dsv41) {
        displayError('Model Not Found', 'DeepSeek V4.1 configuration not found.');
        return;
    }
    const platform = getHybridPlatform();
    const kvDtypeEl = document.getElementById('hybrid-kv-dtype');
    const kvDtype = platform.isAscend ? (kvDtypeEl ? kvDtypeEl.value : 'auto') : 'auto';
    const gpuMemoryInput = document.getElementById('gpu-memory-input');
    const gpuMemoryGiB = gpuMemoryInput ? parseFloat(gpuMemoryInput.value) : NaN;
    if (!gpuMemoryInput || isNaN(gpuMemoryGiB) || gpuMemoryGiB <= 0) {
        displayError('Invalid Input', 'Please enter a valid GPU memory size.');
        return;
    }
    const opts = { blockSize: getHybridBlockSize(platform), chunkPrefill: getHybridChunkPrefill() };
    let probe;
    try { probe = Core.deriveDSv41Params(config, platform.id, kvDtype, 1, opts); }
    catch (e) { displayError('Unsupported Configuration', e.message); return; }
    const totalMemoryBytes = gpuMemoryGiB * Math.pow(1024, 3);
    let maxTokens, p;
    if (probe.isPagePacked) {
        const maxBlocks = Math.floor(totalMemoryBytes / probe.poolBytesPerBlock);
        maxTokens = maxBlocks * probe.blockSize;
        p = Core.deriveDSv41Params(config, platform.id, kvDtype, maxTokens, opts);
        p.maxBlocks = maxBlocks;
    } else {
        let lo = 0, hi = 4294967296;
        while (lo < hi) {
            const mid = Math.floor((lo + hi + 1) / 2);
            if (Core.deriveDSv41Params(config, platform.id, kvDtype, mid, opts).bytesPerSequence <= totalMemoryBytes) lo = mid;
            else hi = mid - 1;
        }
        maxTokens = lo;
        p = Core.deriveDSv41Params(config, platform.id, kvDtype, maxTokens, opts);
    }
    const perEntry = p.kvEntryBytes + p.indexerEntryBytes;
    const detail = p.isPagePacked
        ? '= ' + p.maxBlocks.toLocaleString() + ' blocks × ' + p.poolBytesPerBlock.toLocaleString() + ' B'
        : '= ' + p.entries.toLocaleString() + ' entries × ' + perEntry + ' B';
    const summary = [
        '<div class="result-display" style="text-align: center; margin-bottom: 1rem;">',
        '    <div class="result-value" style="font-size: 1.8rem; font-weight: 700; color: var(--accent-success);">' + maxTokens.toLocaleString() + '</div>',
        '    <div class="result-label" style="font-size: 0.8rem; color: var(--text-secondary);">' + getI18nText('dsv41.maxTokensLabel') + '</div>',
        '    <div class="result-label" style="font-size: 0.7rem; color: var(--text-secondary);">' + detail + '</div>',
        '</div>'
    ].join('');
    const calcRows = p.isPagePacked ? [
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.gpuMemory') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + gpuMemoryGiB + ' GiB</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('label.baseBlockSize') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.blockSize + ' tokens</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.poolPerBlock') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.poolBytesPerBlock.toLocaleString() + ' B</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.maxBlocks') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.maxBlocks.toLocaleString() + '</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.maxTokensLabel') + ':</div><div style="color: var(--accent-success); font-weight: 600;">' + maxTokens.toLocaleString() + '</div>'
    ].join('') : [
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.gpuMemory') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + gpuMemoryGiB + ' GiB</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.bytesPerSeq') + ':</div><div style="color: var(--text-primary); font-weight: 500;">' + p.bytesPerSequence.toLocaleString() + ' B</div>',
        '            <div style="color: var(--text-secondary);">' + getI18nText('dsv41.maxTokensLabel') + ':</div><div style="color: var(--accent-success); font-weight: 600;">' + maxTokens.toLocaleString() + '</div>'
    ].join('');
    const calcCard = [
        '<div class="formula-card" style="margin-bottom: 0.625rem;">',
        '    <div class="formula-header"><span>🔢</span><span>' + getI18nText('dsv41.maxTokensTitle') + '</span></div>',
        '    <div class="formula-content" style="font-size: 0.7rem;">',
        '        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem;">',
        calcRows,
        '        </div>',
        '    </div>',
        '</div>'
    ].join('');
    const resultsContainer = document.getElementById('results-container');
    if (resultsContainer) {
        resultsContainer.innerHTML = summary + dsv41ConfigCardHtml(modelName, config, platform, p) + calcCard;
    }
    moveDetailCards();
}

// ============================================================
// Display Functions
// ============================================================

function displayError(title, message) {
    const resultsContainer = document.getElementById('results-container');
    if (!resultsContainer) return;

    const detailsContainer = document.getElementById('calculation-details');
    if (detailsContainer) detailsContainer.classList.add('hidden');
    clearDetailSections();

    resultsContainer.innerHTML = `
        <div style="text-align: center; padding: 2rem;">
            <div style="font-size: 3rem; margin-bottom: 1rem;">❌</div>
            <h3 style="color: var(--accent-error); margin-bottom: 0.5rem; font-size: 1.2rem;">${title}</h3>
            <p style="color: var(--text-secondary); font-size: 0.9rem; line-height: 1.6;">${message}</p>
        </div>
    `;
}

function detailGridColumns(node) {
    if (!node || node.tagName !== 'DIV') return 0;
    const m = (node.getAttribute('style') || '').match(/grid-template-columns:([^;]+)/);
    if (!m) return 0;
    return m[1].trim().split(/\s+/).length;
}

function detailTableScroll(table) {
    const wrap = document.createElement('div');
    wrap.className = 'table-scroll';
    wrap.appendChild(table);
    return wrap;
}

function renderDetailTable(rows, header) {
    const table = document.createElement('table');
    table.className = 'reference-table';
    if (header && header.length) {
        const thead = document.createElement('thead');
        const tr = document.createElement('tr');
        header.forEach(function(cell) {
            const th = document.createElement('th');
            th.innerHTML = cell.innerHTML;
            tr.appendChild(th);
        });
        thead.appendChild(tr);
        table.appendChild(thead);
    }
    const tbody = document.createElement('tbody');
    rows.forEach(function(cells) {
        const tr = document.createElement('tr');
        cells.forEach(function(cell, idx) {
            const el = document.createElement(idx === 0 && !header ? 'th' : 'td');
            el.innerHTML = cell.innerHTML;
            tr.appendChild(el);
        });
        tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    return detailTableScroll(table);
}

function normalizeDetailCard(card) {
    const content = card.querySelector('.formula-content');
    if (!content) return;
    let nodes = Array.from(content.children);
    let i = 0;
    while (i < nodes.length) {
        const node = nodes[i];
        const cols = detailGridColumns(node);
        if (cols === 3) {
            const group = [node];
            let j = i + 1;
            while (j < nodes.length && detailGridColumns(nodes[j]) === 3) {
                group.push(nodes[j]);
                j++;
            }
            const headerCells = Array.from(group[0].children);
            const bodyRows = group.slice(1).map(function(g) { return Array.from(g.children); });
            const table = renderDetailTable(bodyRows, headerCells);
            content.insertBefore(table, node);
            group.forEach(function(g) { g.remove(); });
            i = j;
            continue;
        }
        if (cols === 2) {
            const cells = Array.from(node.children);
            const rows = [];
            for (let k = 0; k + 1 < cells.length; k += 2) rows.push([cells[k], cells[k + 1]]);
            const table = renderDetailTable(rows, null);
            content.insertBefore(table, node);
            node.remove();
            i++;
            continue;
        }
        if (node.classList && node.classList.contains('formula-breakdown')) {
            const steps = Array.from(node.querySelectorAll(':scope > .formula-step'));
            const rows = steps.map(function(step) {
                const label = step.querySelector('.formula-step-label');
                const value = step.querySelector('.formula-step-value');
                return [label || step, value || step];
            });
            const table = renderDetailTable(rows, null);
            content.insertBefore(table, node);
            node.remove();
            i++;
            continue;
        }
        const styleAttr = node.getAttribute ? (node.getAttribute('style') || '') : '';
        if (node.tagName === 'DIV' && styleAttr.indexOf('font-family: monospace') !== -1) {
            node.removeAttribute('style');
            node.className = 'formula-code';
        }
        i++;
    }
}

function clearDetailSections() {
    document.querySelectorAll('.formula-detail-grid').forEach(function(grid) {
        if (grid.parentNode) grid.parentNode.removeChild(grid);
    });
    detailSectionNodes.forEach(function(section) {
        if (section.parentNode) section.parentNode.removeChild(section);
    });
    detailSectionNodes = [];
    const formulaDetails = document.getElementById('formula-details');
    if (formulaDetails) formulaDetails.innerHTML = '';
}

function attachDetailSections() {
    if (!detailSectionNodes.length) return;
    const card = document.querySelector('#dynamic-formula-container .formula-card');
    if (!card) return;
    const content = card.querySelector('.formula-content');
    if (!content) return;
    let grid = content.querySelector('.formula-detail-grid');
    if (!grid) {
        grid = document.createElement('div');
        grid.className = 'formula-detail-grid';
        content.appendChild(grid);
    }
    detailSectionNodes.forEach(function(section) { grid.appendChild(section); });
}

function moveDetailCards() {
    const resultsContainer = document.getElementById('results-container');
    if (!resultsContainer) return;
    clearDetailSections();
    const cards = resultsContainer.querySelectorAll('.formula-card');
    for (let i = 1; i < cards.length; i++) {
        const card = cards[i];
        normalizeDetailCard(card);
        const header = card.querySelector('.formula-header');
        const body = card.querySelector('.formula-content');
        if (!body) { card.remove(); continue; }
        const section = document.createElement('div');
        section.className = 'formula-detail-section';
        if (header) {
            const title = document.createElement('div');
            title.className = 'formula-detail-title';
            const spans = header.querySelectorAll(':scope > span');
            if (spans.length >= 2) {
                title.textContent = spans[spans.length - 1].textContent;
            } else {
                title.textContent = header.textContent.trim();
            }
            section.appendChild(title);
        }
        while (body.firstChild) section.appendChild(body.firstChild);
        detailSectionNodes.push(section);
        card.remove();
    }
    attachDetailSections();
}

function displayResults(result) {
    const resultsContainer = document.getElementById('results-container');
    if (!resultsContainer) return;

    const config = result.config;
    const kvHeads = config.num_key_value_heads || config.num_attention_heads;
    const hiddenSize = config.hidden_size || (config.num_attention_heads && config.head_dim ? config.num_attention_heads * config.head_dim : '—');

    const batchLabel = result.batchSize > 1 ? '(' + result.batchSize + ' reqs)' : '(1 req)';
    const summaryCard = buildCacheSummaryCard({
        hbmBytes: result.hbmOccupancyBytes,
        ucmBytes: result.totalBytes,
        hbmLabel: 'KV Cache HBM Occupancy ' + batchLabel,
        ucmLabel: 'KV Cache UCM Dump ' + batchLabel,
        hbmDetail: result.totalHashBlocks.toLocaleString() + ' hash blocks × ' + result.blockDataSize.toLocaleString() + ' B = ' + formatBytes(result.hbmOccupancyBytes),
        ucmDetail: result.totalBlocks.toLocaleString() + ' blocks × ' + result.blockDataSize.toLocaleString() + ' B × ' + result.tpFactor + ' = ' + formatBytes(result.totalBytes),
        mergedLabel: 'KV Cache Occupancy (HBM = UCM, ' + (result.batchSize > 1 ? result.batchSize + ' reqs' : '1 req') + ')',
        mergedDetail: result.totalHashBlocks.toLocaleString() + ' hash blocks × ' + result.blockDataSize.toLocaleString() + ' B = ' + formatBytes(result.hbmOccupancyBytes)
    });
    const stdBytesPerTok = result.tokens > 0 ? (result.hbmOccupancyBytes / result.batchSize / result.tokens) : 0;
    const stdKpiStrip = buildKpiStripHtml([
        { label: getI18nText('kpi.bytesPerToken'), value: formatBytes(Math.round(stdBytesPerTok)) },
        { label: getI18nText('kpi.blockSize'), value: result.blockSize.toLocaleString() + ' ' + getI18nText('kpi.tokensUnit') },
        { label: getI18nText('kpi.blocksPerReq'), value: result.hashBlocksPerRequest.toLocaleString() }
    ]);
    const mainBlockBytes = (config.num_hidden_layers || 0) * result.blockSize * result.mainLayerBytes;
    const idxBlockBytes = Math.max(0, result.blockDataSize - mainBlockBytes);
    const stdBreakdown = idxBlockBytes > 0 ? buildBreakdownBarHtml([
        { label: 'Main KV', bytes: mainBlockBytes * result.totalHashBlocks, color: 'var(--accent-primary)' },
        { label: 'Indexer', bytes: idxBlockBytes * result.totalHashBlocks, color: '#8b5cf6' }
    ]) : '';
    resultsContainer.innerHTML = `
        ${summaryCard}
        ${stdKpiStrip}
        ${stdBreakdown}

        ${(result.warnings && result.warnings.length) ? `<div class="warning-box"><strong>Notice:</strong> ${result.warnings.join(' ')}</div>` : ''}
        ${result.showHybridWarning ? `
        <div style="background: rgba(245, 158, 11, 0.1); border: 1px solid var(--accent-warning); border-radius: 8px; padding: 0.75rem; margin-bottom: 1rem;">
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.25rem;">
                <span style="font-size: 1rem;">⚠️</span>
                <strong style="color: var(--accent-warning); font-size: 0.85rem;">Hybrid Model Warning</strong>
            </div>
            <div style="font-size: 0.75rem; color: var(--text-secondary); line-height: 1.4;">
                This appears to be a Hybrid model. The calculation uses a GQA-family fallback and may not be accurate. For accurate results, please use the Hybrid Models tab.
            </div>
        </div>
        ` : ''}

        <!-- Sub-panel 1: Model Configuration -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>⚙️</span>
                <span>Model Configuration</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem; font-family: inherit;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.375rem;">
                    <div style="color: var(--text-secondary);">Model:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${getModelDisplayName(result.modelName)}</div>
                    <div style="color: var(--text-secondary);">Architecture:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.archLabel}</div>
                    <div style="color: var(--text-secondary);">Platform:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.platform.label}</div>
                    ${result.kvHeadsPerRank !== null && result.kvHeadsPerRank !== undefined ? '<div style="color: var(--text-secondary);">KV heads / rank:</div><div style="color: var(--text-primary); font-weight: 500;">' + result.kvHeadsPerRank + ' (TP=' + result.tp + ')</div>' : ''}
                    ${result.indexerBytes ? '<div style="color: var(--text-secondary);">Indexer bytes / token / layer:</div><div style="color: var(--text-primary); font-weight: 500;">' + result.indexerBytes + ' B (' + result.indexerPrecision + ')</div>' : ''}
                    ${result.loopSwaBytesPerReq ? '<div style="color: var(--text-secondary);">' + getI18nText('display.loopSwa') + '</div><div style="color: var(--text-primary); font-weight: 500;">' + formatBytes(result.loopSwaBytesPerReq) + ' (' + result.loopSwaLayers + ' × min(T, ' + result.loopSwaWindow + '))</div>' : ''}
                    <div style="color: var(--text-secondary);">Layers:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${config.num_hidden_layers}</div>
                    <div style="color: var(--text-secondary);">Hidden Size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${hiddenSize}</div>
                    <div style="color: var(--text-secondary);">Attn Heads:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${config.num_attention_heads}</div>
                    <div style="color: var(--text-secondary);">KV Heads:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${kvHeads}</div>
                    <div style="color: var(--text-secondary);">Head Dim:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.hdim}</div>
                    ${config.kv_lora_rank ? '<div style="color: var(--text-secondary);">KV LoRA Rank:</div><div style="color: var(--text-primary); font-weight: 500;">' + config.kv_lora_rank + '</div>' : ''}
                    ${config.qk_rope_head_dim ? '<div style="color: var(--text-secondary);">QK RoPE Dim:</div><div style="color: var(--text-primary); font-weight: 500;">' + config.qk_rope_head_dim + '</div>' : ''}
                    ${config.index_head_dim ? '<div style="color: var(--text-secondary);">Index Head Dim:</div><div style="color: var(--text-primary); font-weight: 500;">' + config.index_head_dim + '</div>' : ''}
                    <div style="color: var(--text-secondary);">DType:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.dtype} (${result.dtypeSize} B)</div>
                </div>
            </div>
        </div>

        <!-- Sub-panel 2: KV Cache HBM Occupancy -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>💾</span>
                <span>KV Cache HBM Occupancy (single card, after prefill)</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem; margin-bottom: 0.5rem;">
                    <div style="color: var(--text-secondary);">Hash blocks / request:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">⌊${result.tokens.toLocaleString()} / ${result.blockSize}⌋ = ${result.hashBlocksPerRequest} <span style="font-size: 0.65rem; color: var(--text-secondary);">(full blocks only, partial excluded)</span></div>
                    <div style="color: var(--text-secondary);">Total hash blocks:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.batchSize} × ${result.hashBlocksPerRequest} = ${result.totalHashBlocks.toLocaleString()}</div>
                    <div style="color: var(--text-secondary);">× block_data_size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.blockDataSize.toLocaleString()} B</div>
                </div>
                <div style="margin-top: 0.5rem; padding-top: 0.4rem; border-top: 1px dashed var(--border-color);">
                    <strong style="color: var(--accent-success);">HBM occupancy:</strong> ${result.totalHashBlocks.toLocaleString()} × ${result.blockDataSize.toLocaleString()} = ${result.hbmOccupancyBytes.toLocaleString()} B = ${formatBytes(result.hbmOccupancyBytes)}
                </div>
                <div style="font-size: 0.68rem; color: var(--text-secondary); margin-top: 0.3rem; line-height: 1.4;">
                    Only blocks with hash (cached / prefix-cache-able) are counted. Blocks without hash (partial / unfilled) are freed to free_deque head and immediately reused — they don't persist. Single-card: block_data_size already accounts for TP (GQA ÷ TP, MLA rank-shared).
                </div>
            </div>
        </div>

        <!-- Sub-panel 4: KV Cache UCM Dump -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>🧮</span>
                <span>KV Cache UCM Dump (across all TP ranks)</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem;">
                    <div style="color: var(--text-secondary);">Tokens / request:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.tokens.toLocaleString()}</div>
                    <div style="color: var(--text-secondary);">Batch size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.batchSize}</div>
                    <div style="color: var(--text-secondary);">vLLM block size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.blockSize}</div>
                    <div style="color: var(--text-secondary);">Blocks / request:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">⌊${result.tokens.toLocaleString()} / ${result.blockSize}⌋ = ${result.blocksPerRequest}</div>
                    <div style="color: var(--text-secondary);">Total blocks:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.batchSize} × ${result.blocksPerRequest} = ${result.totalBlocks.toLocaleString()}</div>
                    <div style="color: var(--text-secondary);">× block_data_size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.blockDataSize.toLocaleString()} B</div>
                    <div style="color: var(--text-secondary);">× TP factor:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.tpFactor} ${result.rankShared ? '(rank-shared; UCM stores once across TP ranks)' : '(GQA; every TP rank stored)'}</div>
                </div>
                <div style="margin-top: 0.5rem; padding-top: 0.4rem; border-top: 1px dashed var(--border-color);">
                    <strong style="color: var(--accent-primary);">Total:</strong> ${result.totalBlocks.toLocaleString()} × ${result.blockDataSize.toLocaleString()} × ${result.tpFactor} = ${result.totalBytes.toLocaleString()} B = ${formatBytes(result.totalBytes)}
                </div>
            </div>
        </div>
    `;
    moveDetailCards();
}

function displayMaxTokensResults(result) {
    const resultsContainer = document.getElementById('results-container');
    if (!resultsContainer) return;

    const config = result.config;
    const kvHeads = config.num_key_value_heads || config.num_attention_heads;
    const hiddenSize = config.hidden_size || (config.num_attention_heads && config.head_dim ? config.num_attention_heads * config.head_dim : '—');

    // Show toast warning for hybrid models (same as KV Cache calculation)
    if (result.isHybridModel) {
        showToast('warning', 'Hybrid Model Warning',
            'This appears to be a Hybrid model. The max tokens calculation uses a GQA-family fallback and may not be accurate. For Hybrid models, please use the Hybrid Models tab.');
    }

    resultsContainer.innerHTML = `
        <div class="result-display" style="text-align: center; margin-bottom: 1rem;">
            <div class="result-value" style="font-size: 1.8rem; font-weight: 700; color: var(--accent-success);">${result.maxTokens.toLocaleString()}</div>
            <div class="result-label" style="font-size: 0.8rem; color: var(--text-secondary);">Max tokens for one request on a single GPU ${result.tp > 1 ? '(TP=' + result.tp + ')' : ''}</div>
            <div class="result-label" style="font-size: 0.7rem; color: var(--text-secondary);">= ${result.maxBlocks.toLocaleString()} blocks × ${result.blockSize} tokens/block</div>
        </div>

        ${(result.warnings && result.warnings.length) ? `<div class="warning-box"><strong>Notice:</strong> ${result.warnings.join(' ')}</div>` : ''}
        ${result.isHybridModel ? `
        <div style="background: rgba(245, 158, 11, 0.1); border: 1px solid var(--accent-warning); border-radius: 8px; padding: 0.75rem; margin-bottom: 1rem;">
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.25rem;">
                <span style="font-size: 1rem;">⚠️</span>
                <strong style="color: var(--accent-warning); font-size: 0.85rem;">Hybrid Model Warning</strong>
            </div>
            <div style="font-size: 0.75rem; color: var(--text-secondary); line-height: 1.4;">
                This appears to be a Hybrid model. The max tokens calculation uses a GQA-family fallback and may not be accurate. Please use the Hybrid Models tab for accurate results.
            </div>
        </div>
        ` : ''}

        <!-- Sub-panel 1: Model Configuration -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>⚙️</span>
                <span>Model Configuration</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem; font-family: inherit;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.375rem;">
                    <div style="color: var(--text-secondary);">Model:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${getModelDisplayName(result.modelName)}</div>
                    <div style="color: var(--text-secondary);">Architecture:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.archLabel}</div>
                    <div style="color: var(--text-secondary);">Platform:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.platform.label}</div>
                    ${result.kvHeadsPerRank !== null && result.kvHeadsPerRank !== undefined ? '<div style="color: var(--text-secondary);">KV heads / rank:</div><div style="color: var(--text-primary); font-weight: 500;">' + result.kvHeadsPerRank + ' (TP=' + result.tp + ')</div>' : ''}
                    ${result.indexerBytes ? '<div style="color: var(--text-secondary);">Indexer bytes / token / layer:</div><div style="color: var(--text-primary); font-weight: 500;">' + result.indexerBytes + ' B (' + result.indexerPrecision + ')</div>' : ''}
                    ${result.loopSwaBytesPerReq ? '<div style="color: var(--text-secondary);">' + getI18nText('display.loopSwa') + '</div><div style="color: var(--text-primary); font-weight: 500;">' + formatBytes(result.loopSwaBytesPerReq) + ' (' + result.loopSwaLayers + ' × min(T, ' + result.loopSwaWindow + '))</div>' : ''}
                    <div style="color: var(--text-secondary);">Layers:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${config.num_hidden_layers}</div>
                    <div style="color: var(--text-secondary);">Hidden Size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${hiddenSize}</div>
                    <div style="color: var(--text-secondary);">KV Heads:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${kvHeads}</div>
                    ${config.kv_lora_rank ? '<div style="color: var(--text-secondary);">KV LoRA Rank:</div><div style="color: var(--text-primary); font-weight: 500;">' + config.kv_lora_rank + '</div>' : ''}
                    ${config.qk_rope_head_dim ? '<div style="color: var(--text-secondary);">QK RoPE Dim:</div><div style="color: var(--text-primary); font-weight: 500;">' + config.qk_rope_head_dim + '</div>' : ''}
                    ${config.index_head_dim ? '<div style="color: var(--text-secondary);">Index Head Dim:</div><div style="color: var(--text-primary); font-weight: 500;">' + config.index_head_dim + '</div>' : ''}
                    <div style="color: var(--text-secondary);">DType:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.dtype} (${result.dtypeSize} B)</div>
                    <div style="color: var(--text-secondary);">GPU Memory:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${result.gpuMemoryGiB} GiB</div>
                </div>
            </div>
        </div>

        <!-- Sub-panel 2: Block Data Size -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>📦</span>
                <span>Block Data Size</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem; margin-bottom: 0.5rem;">
                    <div style="color: var(--text-secondary);">Value:</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${result.blockDataSize.toLocaleString()} B (= ${(result.blockDataSize / 1024).toFixed(2)} KiB)</div>
                    <div style="color: var(--text-secondary);">Rank-shared:</div>
                    <div style="color: var(--text-primary);">${result.rankShared ? 'yes (latent replicated across TP; UCM stores one copy)' : 'no (KV head-sharded; UCM stores each TP rank)'}</div>
                </div>
                <div style="font-size: 0.7rem; color: var(--text-primary); background: var(--accent-soft); padding: 0.4rem; border-radius: 4px; font-family: monospace;">
                    ${result.blockFormula}
                </div>
            </div>
        </div>

        <!-- Sub-panel 3: Max Tokens Calculation -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>🔢</span>
                <span>Max Tokens Calculation</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div class="formula-breakdown">
                    <div class="formula-step">
                        <span class="formula-step-label">GPU memory:</span>
                        <span class="formula-step-value">${(result.gpuMemoryGiB * 1024).toFixed(0)} MiB</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">÷ block_data_size:</span>
                        <span class="formula-step-value">${result.blockDataSize.toLocaleString()} B</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">= max blocks:</span>
                        <span class="formula-step-value">${result.maxBlocks.toLocaleString()}</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">× block_size:</span>
                        <span class="formula-step-value">${result.blockSize}</span>
                    </div>
                    <div class="formula-step">
                        <span class="formula-step-label">= max tokens:</span>
                        <span class="formula-step-value" style="color: var(--accent-success); font-weight: 600;">${result.maxTokens.toLocaleString()}</span>
                    </div>
                </div>
            </div>
        </div>
    `;
    moveDetailCards();
}

// ============================================================
// Toast Notification System
// ============================================================

function showToast(type, title, message) {
    const container = document.getElementById('toast-container');

    const icons = { 'error': '❌', 'success': '✅', 'warning': '⚠️' };

    const toast = document.createElement('div');
    toast.className = 'toast ' + type;
    toast.innerHTML = `
        <div class="toast-content">
            <div class="toast-icon">${icons[type] || '❌'}</div>
            <div class="toast-info">
                <div class="toast-title">${title}</div>
                <div class="toast-message">${message}</div>
            </div>
        </div>
        <button class="toast-close" onclick="closeToast(this.parentElement)">×</button>
    `;

    container.appendChild(toast);
    setTimeout(function() { toast.classList.add('show'); }, 10);

    const timeout = type === 'error' ? 8000 : 5000;
    setTimeout(function() { closeToast(toast); }, timeout);
}

function closeToast(toast) {
    if (toast) {
        toast.classList.remove('show');
        toast.classList.add('hide');
        setTimeout(function() { toast.remove(); }, 300);
    }
}

// ============================================================
// Event Listeners
// ============================================================

function initializeEventListeners() {
    const tokenInput = document.getElementById('token-input');
    if (tokenInput) {
        tokenInput.addEventListener('keydown', function(e) {
            if (e.key === 'Enter') calculateCurrentModel();
        });
        tokenInput.addEventListener('input', function() {
            syncTokenPresetChips();
            scheduleRecalculate(false, 'kv');
        });
    }
    const gpuMemInput = document.getElementById('gpu-memory-input');
    if (gpuMemInput) {
        gpuMemInput.addEventListener('keydown', function(e) {
            if (e.key === 'Enter') calculateCurrentMaxTokens();
        });
        gpuMemInput.addEventListener('input', function() {
            if (lastCalcMode === 'maxTokens') scheduleRecalculate(false, 'maxTokens');
        });
    }
    ['dtype-select', 'indexer-precision', 'hybrid-base-block-size', 'hybrid-kv-dtype', 'dsv4-draft-mode', 'hybrid-mtp'].forEach(function(id) {
        const el = document.getElementById(id);
        if (el) el.addEventListener('change', function() {
            updateModelInputsVisibility();
            updateCurrentFormulaReference();
            scheduleRecalculate(true);
        });
    });
    ['tp', 'hybrid-chunk-prefill', 'batch-size', 'block-size'].forEach(function(id) {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener('input', function() {
                updateModelInputsVisibility();
                updateCurrentFormulaReference();
                scheduleRecalculate(false);
            });
            el.addEventListener('change', function() {
                updateModelInputsVisibility();
                updateCurrentFormulaReference();
                scheduleRecalculate(true);
            });
        }
    });
}

function initializePlatformControls() {
    currentLanguage = detectInitialLanguage();
    const platformEl = document.getElementById('platform-select');
    if (platformEl) platformEl.value = 'vllm-ascend-a2';
    const bs = document.getElementById('block-size');
    if (bs) bs.value = getPlatform().defaultBlockSize;
    updatePlatformHint();
    updateModelInputsVisibility();
    applyLanguage();
    syncTokenPresetChips();
    updateResultsArchBadge(getSelectedConfig());
    setupTranslationObserver();
    setupEmbeddedIntegration();
    if (getSelectedConfig()) calculateCurrentModel();
}

function detectInitialLanguage() {
    try {
        const path = window.parent !== window ? window.parent.location.pathname : window.location.pathname;
        if (/\/zh(?:-cn)?(?:\/|$)/.test(path)) return 'zh';
        if (/\/en(?:\/|$)/.test(path)) return 'en';
        const parentLang = window.parent !== window ? window.parent.document.documentElement.lang : document.documentElement.lang;
        if (parentLang && parentLang.toLowerCase().indexOf('zh') === 0) return 'zh';
    } catch (e) {}
    return 'en';
}

function applyLanguage() {
    const lang = currentLanguage === 'zh' ? 'zh' : 'en';
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    document.title = getI18nText('toolbar.title');
    document.querySelectorAll('[data-i18n]').forEach(function(el) {
        const key = el.getAttribute('data-i18n');
        const text = getI18nText(key);
        if (text !== undefined) el.textContent = text;
    });
    document.querySelectorAll('[data-i18n-html]').forEach(function(el) {
        const key = el.getAttribute('data-i18n-html');
        const dict = (I18N && I18N.STATIC && I18N.STATIC[lang]) || {};
        if (dict[key] !== undefined) el.innerHTML = dict[key];
    });
    updatePlatformHint();
    updateModelSummary(getSelectedConfig());
    const familySelect = document.getElementById('family-select');
    const modelSelect = document.getElementById('preset-model-select');
    if (familySelect && familySelect.options.length) {
        const selectedFamily = familySelect.value;
        const selectedModel = modelSelect ? modelSelect.value : '';
        populateModelsForFamily(selectedFamily);
        if (modelSelect && selectedModel && modelConfigs[selectedModel]) modelSelect.value = selectedModel;
    }
    updateCurrentFormulaReference();
    translateDynamicContent();
    notifyParentHeight();
}

function translateTextNode(node) {
    if (!node || node.nodeType !== 3) return;
    let original = textOriginals.get(node);
    if (original === undefined) {
        original = node.nodeValue;
        textOriginals.set(node, original);
    }
    const trimmed = original.trim();
    if (!trimmed) return;
    const start = original.indexOf(trimmed);
    const leading = original.slice(0, start);
    const trailing = original.slice(start + trimmed.length);
    let translated = trimmed;
    if (currentLanguage === 'zh' && I18N) {
        if (Object.prototype.hasOwnProperty.call(I18N.DYNAMIC_ZH, trimmed)) {
            translated = I18N.DYNAMIC_ZH[trimmed];
        } else if (I18N.PATTERNS_ZH) {
            for (let i = 0; i < I18N.PATTERNS_ZH.length; i++) {
                const pattern = I18N.PATTERNS_ZH[i][0];
                if (pattern.test(trimmed)) { translated = trimmed.replace(pattern, I18N.PATTERNS_ZH[i][1]); break; }
            }
        }
    }
    const next = leading + translated + trailing;
    if (node.nodeValue !== next) node.nodeValue = next;
}

function translateDynamicContent() {
    ['results-container', 'dynamic-formula-container'].forEach(function(id) {
        const root = document.getElementById(id);
        if (!root) return;
        const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, null);
        const nodes = [];
        while (walker.nextNode()) nodes.push(walker.currentNode);
        nodes.forEach(translateTextNode);
    });
}

function setupTranslationObserver() {
    if (translationObserver) translationObserver.disconnect();
    translationObserver = new MutationObserver(function() { translateDynamicContent(); });
    ['results-container', 'dynamic-formula-container'].forEach(function(id) {
        const root = document.getElementById(id);
        if (root) translationObserver.observe(root, { childList: true, subtree: true, characterData: true });
    });
}
function syncParentTheme() {
    const root = document.documentElement;
    if (window.parent === window) {
        let dark = false;
        try { dark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches; } catch (e) {}
        root.setAttribute('data-theme', dark ? 'dark' : 'light');
        return;
    }
    try {
        const pdoc = window.parent.document;
        const phtml = pdoc.documentElement;
        const pbody = pdoc.body;
        const cs = window.parent.getComputedStyle(phtml);
        const bodyCs = pbody ? window.parent.getComputedStyle(pbody) : cs;
        const scheme = (pbody && pbody.getAttribute('data-md-color-scheme')) || phtml.getAttribute('data-md-color-scheme') || 'default';
        root.setAttribute('data-theme', scheme === 'slate' ? 'dark' : 'light');
        // Material puts the palette variables on <body data-md-color-scheme="...">.
        const varSource = bodyCs || cs;
        const primary = (varSource.getPropertyValue('--md-primary-fg-color') || cs.getPropertyValue('--md-primary-fg-color') || '#009688').trim() || '#009688';
        const accent = (varSource.getPropertyValue('--md-accent-fg-color') || varSource.getPropertyValue('--md-primary-fg-color') || primary).trim() || primary;
        const bgVar = varSource.getPropertyValue('--md-default-bg-color') || cs.getPropertyValue('--md-default-bg-color') || '';
        const bg = (bodyCs.backgroundColor && bodyCs.backgroundColor !== 'rgba(0, 0, 0, 0)' ? bodyCs.backgroundColor : (bgVar || '#ffffff')).trim();
        const fg = (bodyCs.color || varSource.getPropertyValue('--md-default-fg-color') || '#1f2937').trim();
        root.style.setProperty('--accent-primary', primary);
        root.style.setProperty('--accent-primary-hover', accent);
        root.style.setProperty('--bg-page', bg);
        root.style.setProperty('--text-primary', fg);
        root.style.color = fg;
    } catch (e) {
        root.setAttribute('data-theme', 'light');
    }
}

function notifyParentHeight() {
    if (window.parent === window) return;
    try {
        const height = Math.max(document.documentElement.scrollHeight, document.body.scrollHeight, document.body.offsetHeight);
        window.parent.postMessage({ type: 'ucm-kv-calculator-height', height: Math.ceil(height) }, '*');
    } catch (e) {}
}

function setupEmbeddedIntegration() {
    syncParentTheme();
    if (window.parent !== window) {
        try {
            const pdoc = window.parent.document;
            const observer = new MutationObserver(syncParentTheme);
            observer.observe(pdoc.documentElement, { attributes: true, attributeFilter: ['data-md-color-scheme', 'data-md-color-primary', 'class', 'style'] });
            if (pdoc.body) observer.observe(pdoc.body, { attributes: true, attributeFilter: ['class', 'style', 'data-md-color-scheme', 'data-md-color-primary'] });
        } catch (e) {}
    }
    window.addEventListener('load', notifyParentHeight);
    window.addEventListener('resize', notifyParentHeight);
    if (window.ResizeObserver) {
        try { new ResizeObserver(notifyParentHeight).observe(document.body); } catch (e) {}
    }
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(notifyParentHeight);
    setTimeout(notifyParentHeight, 100);
    setTimeout(notifyParentHeight, 500);
}
