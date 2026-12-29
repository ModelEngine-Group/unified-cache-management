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
let currentModelSource = 'preset';
let currentConfigTab = 'standard';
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

function getFormulaInfo(modelArch) {
    let archKey = 'Standard';

    if (modelArch.isMSA) {
        archKey = 'MSA';
    } else if (modelArch.isDSA) {
        archKey = 'DSA';
    } else if (modelArch.isMLA) {
        archKey = 'MLA';
    } else if (modelArch.isGQA) {
        archKey = 'GQA';
    } else {
        const kvHeads = modelArch.kv_heads || modelArch.num_key_value_heads;
        const attnHeads = modelArch.num_attention_heads;
        if (kvHeads === attnHeads) {
            archKey = 'MHA';
        } else if (kvHeads === 1) {
            archKey = 'MQA';
        } else {
            archKey = 'GQA';
        }
    }

    return formulaData[archKey] || formulaData['Standard'];
}

function generateFormulaCard(formulaInfo) {
    return `
        <div class="formula-card" style="border-left-color: ${formulaInfo.color}; margin-bottom: 1.5rem;">
            <div class="formula-header">
                <span>${formulaInfo.title}</span>
            </div>
            <div class="formula-content">
                <div class="formula-main" style="font-size: 0.85rem; margin-bottom: 0.75rem;">
                    ${formulaInfo.formula}
                </div>
                <div style="background: rgba(${hexToRgb(formulaInfo.color)}, 0.1); padding: 0.5rem; border-radius: 6px; margin-bottom: 0.75rem;">
                    <strong style="color: ${formulaInfo.color};">Key Point:</strong>
                    <span style="color: var(--text-primary); margin-left: 0.25rem;">${formulaInfo.keyPoint}</span>
                </div>
                <div style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 0.75rem;">
                    <strong>Why:</strong> ${formulaInfo.why}
                </div>
                <div class="formula-breakdown">
                    ${formulaInfo.params.map(param => `
                        <div class="formula-step">
                            <span class="formula-step-label">${param.name}:</span>
                            <span class="formula-step-value">${param.desc}</span>
                        </div>
                    `).join('')}
                </div>
                <div style="margin-top: 0.75rem; font-size: 0.8rem; color: var(--text-secondary); line-height: 1.4;">
                    <strong>Note:</strong> ${formulaInfo.note}
                </div>
                <div style="margin-top: 0.75rem; font-size: 0.8rem; color: var(--text-secondary);">
                    <strong>Models:</strong> ${formulaInfo.models}
                </div>
            </div>
        </div>
    `;
}

function hexToRgb(hex) {
    const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
    return result ? `${parseInt(result[1], 16)}, ${parseInt(result[2], 16)}, ${parseInt(result[3], 16)}` : '59, 130, 246';
}

function updateFormulaReference(config) {
    const container = document.getElementById('dynamic-formula-container');
    if (!container) return;

    if (!config) {
        container.innerHTML = `
            <div class="text-center" style="padding: 2rem;">
                <div style="font-size: 3rem; margin-bottom: 1rem;">📊</div>
                <div class="subtitle" style="color: var(--text-secondary);">' + getI18nText('empty.formula') + '</div>
            </div>
        `;
        return;
    }

    const modelArch = detectArchitectureType(config);
    modelArch.kv_heads = config.num_key_value_heads;
    modelArch.num_attention_heads = config.num_attention_heads;

    const formulaInfo = getFormulaInfo(modelArch);
    container.innerHTML = generateFormulaCard(formulaInfo);
}

// ============================================================
// Configuration Tab Switching
// ============================================================

function switchConfigTab(tab) {
    currentConfigTab = tab;

    // Update tab buttons
    document.querySelectorAll('.model-type-option').forEach(item => {
        item.classList.remove('active');
    });
    document.getElementById('config-tab-' + tab).classList.add('active');

    // Update tab content
    document.querySelectorAll('.config-tab-content').forEach(content => {
        content.classList.remove('active');
    });
    document.getElementById('config-content-' + tab).classList.add('active');

    clearResults();

    if (tab === 'standard') {
        const presetSelect = document.getElementById('preset-model-select');
        if (presetSelect && presetSelect.value && modelConfigs[presetSelect.value]) {
            updateFormulaReference(modelConfigs[presetSelect.value]);
        } else {
            updateFormulaReference(null);
        }
    } else if (tab === 'hybrid') {
        const hybridSelect = document.getElementById('preset-model-select');
        updateHybridInputsVisibility();
        updateHybridFormulaReference(hybridSelect ? hybridSelect.value : 'deepseek-ai/DeepSeek-V4-Pro');
    }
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
// Model Source Management
// ============================================================

function setModelSource(source) {
    currentModelSource = source;

    const presetOption = document.getElementById('preset-option');
    const customOption = document.getElementById('custom-option');

    presetOption.classList.remove('active');
    customOption.classList.remove('active');

    document.getElementById('preset-model-section').classList.add('hidden');
    document.getElementById('custom-model-section').classList.add('hidden');

    if (source === 'custom') {
        customOption.classList.add('active');
        document.getElementById('custom-model-section').classList.remove('hidden');
        updateFormulaReference(null);
    } else {
        presetOption.classList.add('active');
        document.getElementById('preset-model-section').classList.remove('hidden');
        populateModelDropdown();
        const presetSelect = document.getElementById('preset-model-select');
        if (presetSelect && presetSelect.value && modelConfigs[presetSelect.value]) {
            updateFormulaReference(modelConfigs[presetSelect.value]);
        }
    }
}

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
    translateDynamicContent();
    // Recalculate immediately after the user picks a model (or model family).
    if (getSelectedConfig()) calculateCurrentModel();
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
    setGroupVisible('hybrid-mtp-group', !!(config && config.mtp_supported));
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
    const config = getSelectedConfig();
    if (isHybridConfig(config)) calculateHybrid();
    else calculateKVCache();
}

function calculateCurrentMaxTokens() {
    const config = getSelectedConfig();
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
            '        <div class="formula-main">block_data_size = ' + (isGLM ? 'main_slots × main_page + num_full × small_page (two page families)' : 'num_tensors × page_size') + '<br>UCM dump = (fa_blocks × fa_tp_factor + mamba_blocks × TP) × block_data_size</div>',
            '        <div class="notice-box"><strong>Platform:</strong> ' + platform.label + '. Hybrid alignment kernel = <strong>' + kernel + '</strong> on this platform (CUDA GQA uses 16; vLLM-Ascend reports [128]).</div>',
            '        <div class="formula-code">block_size = ' + p.blockSizeFormula + '<br>page_size = ' + p.pageSizeFormula + '<br>block_data_size = ' + p.blockDataSizeFormula + '</div>',
            '        <ul class="mini-list">',
            '            <li>fa_blocks = batch × floor(seq_len / block_size); mamba_blocks = batch × num_chunks × num_mamba_groups</li>',
            '            <li>FA TP factor: ' + (isMLA ? 'MLA latent rank-shared → UCM stores once (×1)' : 'GQA KV head-sharded → every TP rank stored (×TP)') + '; Mamba state is head-sharded → ×TP</li>',
            '            <li>Chunked prefill controls state dumps: num_chunks = ceil(seq_len / (floor(chunk_prefill / block_size) × block_size))</li>',
            '            <li>Models: Qwen3.5/3.6/3.8, Qwen3-Next, Qwen4, Kimi-K3, GLM-5.3-Flash</li>',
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
        const mtpEl = document.getElementById('hybrid-mtp');
        const mtp = mtpEl ? mtpEl.checked : false;
        let p;
        try {
            p = deriveDSv4Params(config, bs, platform.id, kvDtype, mtp);
        } catch (e) {
            container.innerHTML = '<div class="warning-box"><strong>Unsupported combination:</strong> ' + e.message + '</div>';
            return;
        }
        const pageInfo = p.pagePads
            ? '<li>DSV4 page table (' + p.pageTableKey + '): layout [' + p.pageLayout.join(', ') + '], page padding ' + p.pagePads[0].toLocaleString() + ' / ' + p.pagePads[1].toLocaleString() + ' B</li>'
            : '';
        const html = [
            '<div class="formula-card">',
            '    <div class="formula-header">DeepSeek V4 (MLA + SWA + Compressor)</div>',
            '    <div class="formula-content">',
            '        <div class="formula-main">HBM per block_id ≠ UCM dump per hash block — computed separately.</div>',
            '        <div class="notice-box"><strong>Platform:</strong> ' + platform.label + ' · effective KV dtype: <strong>' + p.kvDtype + '</strong> · rows main/SWA/indexer = ' + p.rows.main + '/' + p.rows.swa + '/' + p.rows.indexer + ' B.</div>',
            '        <div class="formula-code">hash_block_size = ' + p.hashBlockSize + ' tokens<br>HBM = ' + p.hbmFormula + ' = ' + p.hbmBlockDataSize.toLocaleString() + ' B<br>FA = round_up(' + p.faFormula + ', 4096) = ' + p.faFile.toLocaleString() + ' B<br>WA = round_up(' + p.waFormula + ', 4096) = ' + p.waFile.toLocaleString() + ' B</div>',
            '        <ul class="mini-list">',
            pageInfo,
            '            <li>TP: FA and WA are partitioned across TP ranks → UCM stores each hash block once (×1).</li>',
            '            <li>DeepSeek V4 Pro: 30 C4A + 31 C128A; Flash: 21 C4A + 20 C128A + 2 SWA-only.</li>',
            '            <li>A2/A3 vs A5 use different DSV4 page tables and supported dtypes. See platform notes below.</li>',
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
                return '<tr>' +
                    '<td>' + src.id + '</td>' +
                    '<td>' + src.ratio + '</td>' +
                    '<td>' + (src.longPageBytes + src.indexPageBytes).toLocaleString() + ' B</td>' +
                    '<td>' + p.swaPageBytes.toLocaleString() + ' B</td>' +
                    '<td>' + (src.statePageBytes ? src.statePageBytes.toLocaleString() + ' B' : '—') + '</td>' +
                    '<td><strong>' + src.capacityBytes.toLocaleString() + ' B</strong></td>' +
                    '</tr>';
            }).join('');
            const html = [
                '<div class="formula-card">',
                '    <div class="formula-header">' + getI18nText('dsv41.formulaTitle') + '</div>',
                '    <div class="formula-content">',
                '        <div class="formula-main">' + getI18nText('dsv41.pageFormulaMain') + '</div>',
                '        <div class="notice-box"><strong>' + getI18nText('dsv41.platformLabel') + ':</strong> ' + platform.label + ' · ' + getI18nText('dsv41.effectiveDtype') + ': <strong>' + p.kvDtype + '</strong> · ' + getI18nText('dsv41.blockSizeLabel') + ': <strong>' + p.blockSize + '</strong> · ' + getI18nText('dsv41.rowsLabel') + ': ' + p.kvEntryBytes + '/' + (p.swaPageBytes / p.blockSize) + '/' + p.indexerEntryBytes + ' B.</div>',
                '        <div class="table-scroll"><table class="reference-table">',
                '            <thead><tr><th>' + getI18nText('dsv41.slotTable.source') + '</th><th>' + getI18nText('dsv41.slotTable.ratio') + '</th><th>' + getI18nText('dsv41.slotTable.longIndex') + '</th><th>' + getI18nText('dsv41.slotTable.swaPage') + '</th><th>' + getI18nText('dsv41.slotTable.statePage') + '</th><th>' + getI18nText('dsv41.slotTable.page') + '</th></tr></thead>',
                '            <tbody>' + slotRowsHtml + '</tbody>',
                '        </table></div>',
                '        <div class="formula-code">pool/block = ' + p.sources.map(function(s) { return s.capacityBytes.toLocaleString(); }).join(' + ') + ' = ' + p.poolBytesPerBlock.toLocaleString() + ' B<br>HBM = floor(' + p.tokens.toLocaleString() + '/' + p.blockSize + ') × ' + p.poolBytesPerBlock.toLocaleString() + ' = ' + p.hashBlocks.toLocaleString() + ' × ' + p.poolBytesPerBlock.toLocaleString() + ' = ' + p.hbmOccupancyBytes.toLocaleString() + ' B<br>' + getI18nText('dsv41.replayShort') + '</div>',
                '        <ul class="mini-list">',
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
            '        <div class="notice-box"><strong>Platform:</strong> ' + platform.label + ' · effective KV dtype: <strong>' + p.kvDtype + '</strong> · rows KV/indexer = ' + p.kvEntryBytes + ' / ' + p.indexerEntryBytes + ' B.</div>',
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
        if (currentModelSource === 'preset') {
            const presetSelect = document.getElementById('preset-model-select');
            modelName = presetSelect.value;
            if (!modelName || !modelConfigs[modelName]) {
                displayError('Model Not Found', 'The selected preset model configuration is not available.');
                hasError = true;
                throw new Error('Model not found');
            }
            config = modelConfigs[modelName];
        } else {
            const modelUrlInput = document.getElementById('model-url');
            const modelUrl = modelUrlInput.value.trim();
            if (!modelUrl) {
                displayError('Invalid URL', 'Please enter a model URL.');
                modelUrlInput.focus();
                hasError = true;
                throw new Error('Invalid model URL');
            }

            try {
                new URL(modelUrl);
            } catch (urlError) {
                displayError('Invalid URL', 'The URL format is invalid.');
                modelUrlInput.focus();
                hasError = true;
                throw new Error('Invalid URL');
            }

            try {
                config = await fetchModelConfigFromUrl(modelUrl);
                modelName = config._modelName || modelUrl;
            } catch (fetchError) {
                displayError('Fetch Failed', fetchError.message || 'Failed to fetch model configuration.');
                hasError = true;
                throw fetchError;
            }
        }

        if (!config || !config.num_attention_heads || !config.num_hidden_layers || (!config.hidden_size && !config.head_dim)) {
            displayError('Invalid Configuration', 'The model configuration is incomplete.');
            hasError = true;
            throw new Error('Incomplete model configuration');
        }

        // Check if it's a hybrid model from Custom Model input
        const modelArch = detectArchitectureType(config);
        if (modelArch.isHybridModel && currentModelSource === 'custom') {
            showToast('warning', 'Hybrid Model Warning',
                'This appears to be a Hybrid model (e.g., DeepSeek V4, Qwen Hybrid). The calculation result may not be accurate. For Hybrid models, please use the Hybrid Models tab.');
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
        indexerPrecision: indexerPrecision, modelArch: modelArch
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
        if (currentModelSource === 'preset') {
            const presetSelect = document.getElementById('preset-model-select');
            modelName = presetSelect.value;
            config = modelConfigs[modelName];
        } else {
            const modelUrl = document.getElementById('model-url').value.trim();
            config = await fetchModelConfigFromUrl(modelUrl);
            modelName = config._modelName || modelUrl;
        }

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
        indexerPrecision: indexerPrecision, modelArch: modelArch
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
    const dtypeSizes = { 'float32': 4, 'float16': 2, 'bfloat16': 2, 'int8': 1 };
    const modelDtype = config.dtype || 'bfloat16';
    const modelDtypeSize = dtypeSizes[modelDtype] || 2;
    const ssmDtype = config.mamba_ssm_dtype || modelDtype;
    const ssmDtypeSize = dtypeSizes[ssmDtype] || 4;
    const isMLA = !!config.is_mla;
    const isGLM = !!config.is_glm5next;

    // Layer partitioning (1 full-attn group + N mamba-align groups).
    // MTP adds one full-attn layer → group_size grows by 1 (for Qwen3.8 where
    // num_linear = 3×num_full, group_size = num_full + (mtp?1:0)).
    const numFull = config.num_full_attn_layers;
    const numLinear = config.num_linear_layers;
    const numFullEff = numFull + (mtp ? 1 : 0);
    const groupSize = Math.min(numFullEff, numLinear);

    // GDN state sizes (per rank; conv/ssm are head-sharded → divided by TP)
    const linKeyHeads = config.linear_num_key_heads;
    const linValueHeads = config.linear_num_value_heads;
    const linKeyDim = config.linear_key_head_dim;
    const linValueDim = config.linear_value_head_dim;
    const convKernel = config.linear_conv_kernel_dim;

    const valueHeadsPerRank = linValueHeads / tp;
    const ssmSize = valueHeadsPerRank * linValueDim * linKeyDim * ssmDtypeSize;
    const convDim = linKeyDim * linKeyHeads * 2 + linValueDim * linValueHeads; // ×2 = GDN double key
    const convDimPerRank = convDim / tp;
    const convSize = (convKernel - 1) * convDimPerRank * modelDtypeSize;
    const mambaTotal = convSize + ssmSize;

    // Full-attention per-token size:
    //   GQA: K+V = 2 × head_dim × (kv_heads/TP) × dtype (head-sharded)
    //   MLA: latent = (kv_lora_rank + qk_rope_head_dim) × 1 × dtype (num_kv_heads=1, rank-shared, NOT /TP)
    //   GLM-5.3-Flash: pure nope latent (qk_rope_head_dim = 0) → 512 × 2 = 1024 B/token
    let attnTokenPerPageToken, faArchLabel, faPerTokenFormula;
    if (isMLA) {
        const kvLora = config.kv_lora_rank;
        const qkRope = config.qk_rope_head_dim;
        attnTokenPerPageToken = (kvLora + qkRope) * 1 * modelDtypeSize;
        faArchLabel = 'MLA (latent, rank-shared)';
        faPerTokenFormula = `(${kvLora} + ${qkRope}) × 1 × ${modelDtypeSize} = ${attnTokenPerPageToken} B/token`;
    } else {
        const headDim = config.head_dim;
        // vLLM divides GQA KV heads by TP and replicates when there are
        // fewer KV heads than TP ranks (max(1, kv_heads // tp),
        // ModelConfig.get_num_kv_heads) — each rank then stores one head.
        const kvHeadsPerRank = Math.max(1, Math.floor(config.num_key_value_heads / tp));
        attnTokenPerPageToken = 2 * headDim * kvHeadsPerRank * modelDtypeSize;
        faArchLabel = 'GQA (K+V, head-sharded)';
        faPerTokenFormula = `2 × ${headDim} × max(1, ⌊${config.num_key_value_heads}/${tp}⌋) × ${modelDtypeSize} = ${attnTokenPerPageToken} B/token`;
        if (config.is_qwen4_exp) {
            const qsa = (config.num_full_attn_layers || 0) * (config.indexer_kv_heads || 1)
                * (config.indexer_head_dim || 0) * 2 / (config.indexer_compress_ratio || 4);
            attnTokenPerPageToken += qsa;
            faPerTokenFormula += ` + QSA indexer ${qsa} B/token (BF16, compressed by ${config.indexer_compress_ratio || 4})`;
        }
    }

    // Padded hybrid pages: the alignment kernel is the attention backend
    // granularity. vLLM CUDA GQA uses 16; vLLM-Ascend reports [128] for
    // attention/MLA kernels, so the derived block size can differ by platform:
    //   block_size = kernel × ⌈mamba_total / (kernel × attn_token)⌉
    //   page_size  = block_size × attn_token   (conv+ssm padded INSIDE the page)
    // The kernel is the attention type's native block granularity, not a
    // platform property (verified against vLLM 0.30 layouts):
    //   GQA hybrid (Qwen3.8-27B): CUDA 16 → 784; Ascend 128 → 896
    //   MLA hybrid (Kimi-K3):     128 → 5,760 = 128 × ⌈6,512,640 / 147,456⌉
    //   MLA hybrid (GLM-5.3):     128 → 4,352 = 128 × ⌈4,341,760 / 131,072⌉
    const KERNEL = Core.resolveLinearHybridKernel(isMLA, isAscend);
    const ratio = cdiv(mambaTotal, KERNEL * attnTokenPerPageToken);
    const blockSize = KERNEL * ratio;
    const pageSize = blockSize * attnTokenPerPageToken;
    const blockSizeFormula = `${KERNEL} × ⌈${mambaTotal.toLocaleString()} / (${KERNEL} × ${attnTokenPerPageToken})⌉ = ${KERNEL} × ${ratio} = ${blockSize}`;
    const pageSizeFormula = `${blockSize} × ${attnTokenPerPageToken} = ${pageSize.toLocaleString()} B (mamba ${mambaTotal.toLocaleString()} B padded inside)`;

    let numTensors, numMambaGroups, blockDataSize, blockDataSizeFormula, archLabel;
    if (isGLM) {
        // GLM-5.3-Flash: one block id spans TWO physical page families.
        // Main slots (MLA latent / KDA state aliasing one page each):
        //   CUDA: per-layer descriptors, mamba round-robin into cdiv(34,11)=4
        //         groups (9/9/8/8) → main slots = num_full_attn_layers (11)
        //   Ascend: per-slot descriptors, mamba run-stride into 3 groups
        //         (12/11/11) → main slots = cdiv(num_linear, 3) (12)
        // Small slots (one per MLA layer: indexer compressed K, with the
        // request-local kpool tail ring padded inside — negligible):
        //   entries/page = block_size / index_kpool (4352/4 = 1,088)
        //   CUDA fp8:  index_head_dim × 1 B + 4 B fp32 scale = 132 B/entry
        //   Ascend bf16 (unquantized): index_head_dim × 2 B = 256 B/entry
        // MTP adds a DSA layer: one more main-slot consumer on CUDA
        // (per-layer descriptors) and one more small page on both platforms.
        // Ascend main slots are driven by the mamba grouping (cdiv(34,3)=12,
        // unchanged by MTP).
        const mainSlots = isAscend ? cdiv(numLinear, 3) : numFullEff;
        const smallCount = numFullEff;
        const entries = blockSize / config.index_kpool;
        const entryBytes = isAscend
            ? config.index_head_dim * 2
            : config.index_head_dim * 1 + 4;
        const smallPage = entries * entryBytes;
        numTensors = mainSlots;
        numMambaGroups = isAscend ? 3 : cdiv(numLinear, numFullEff);
        blockDataSize = mainSlots * pageSize + smallCount * smallPage;
        blockDataSizeFormula = `${mainSlots} main × ${pageSize.toLocaleString()} + ${smallCount} small × ${smallPage.toLocaleString()} = ${blockDataSize.toLocaleString()} B`;
        archLabel = 'Linear-Attention Hybrid — GLM-5.3-Flash (MLA + KDA + indexer)';
    } else {
        numTensors = groupSize;
        numMambaGroups = cdiv(numLinear, groupSize);
        blockDataSize = numTensors * pageSize;
        blockDataSizeFormula = `${numTensors} × ${pageSize.toLocaleString()} = ${blockDataSize.toLocaleString()} B`;
        archLabel = isMLA
            ? 'Linear-Attention Hybrid — MLA-based (Kimi-K3)'
            : (config.is_qwen4_exp
                ? 'Linear-Attention Hybrid — GQA + QSA (Qwen3.8-Flash-Next / Qwen4)'
                : 'Linear-Attention Hybrid — GQA-based');
        if (mtp) archLabel += ' + MTP';
    }

    return {
        isMLA, mtp, modelDtype, modelDtypeSize, ssmDtype, ssmDtypeSize,
        numFull, numLinear, numTensors, numMambaGroups,
        linKeyHeads, linValueHeads, linKeyDim, linValueDim,
        ssmSize, convSize, mambaTotal,
        attnTokenPerPageToken, faArchLabel, faPerTokenFormula,
        blockSize, pageSize, blockDataSize, blockSizeFormula, pageSizeFormula,
        blockDataSizeFormula,
        archLabel
    };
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
    const resultsContainer = document.getElementById('results-container');
    resultsContainer.innerHTML = `
        ${summaryCard}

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

        <!-- Sub-panel 2: Block Data Size (derived vLLM block_size + page) -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header">
                <span>📦</span>
                <span>Block Data Size</span>
            </div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem; margin-bottom: 0.5rem;">
                    <div style="color: var(--text-secondary);">vLLM block_size:</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${p.blockSize} tokens/block <span style="font-weight: 400; color: var(--text-secondary);">(derived, not user-set)</span></div>
                    <div style="color: var(--text-secondary);">page_size:</div>
                    <div style="color: var(--text-primary); font-weight: 500;">${p.pageSize.toLocaleString()} B</div>
                    <div style="color: var(--text-secondary);">block_data_size:</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${p.blockDataSize.toLocaleString()} B = ${formatBytes(p.blockDataSize)}</div>
                </div>
                <div style="font-size: 0.68rem; color: var(--text-primary); background: var(--accent-soft); padding: 0.4rem; border-radius: 4px; margin-bottom: 0.3rem; font-family: monospace;">
                    block_size = ${p.blockSizeFormula}<br>
                    page_size = ${p.pageSizeFormula}<br>
                    block_data_size = ${p.blockDataSizeFormula}
                </div>
                <div style="font-size: 0.68rem; color: var(--text-secondary); line-height: 1.4;">
                    ssm_state (per rank) = ${p.ssmSize.toLocaleString()} B | conv_state (per rank) = ${p.convSize.toLocaleString()} B | mamba_total = ${p.mambaTotal.toLocaleString()} B<br>
                    FA per-token (per rank) = ${p.faPerTokenFormula}
                </div>
            </div>
        </div>

        <!-- Sub-panel 3: KV Cache HBM Occupancy -->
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
                    <div style="color: var(--text-primary); font-weight: 500;">${batchSize} × ⌈${tokens.toLocaleString()}/${p.blockSize}⌉ = ${faBlocks.toLocaleString()}</div>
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
    const mtp = document.getElementById('hybrid-mtp').checked;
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
    try { p = deriveDSv4Params(config, bs, platform.id, kvDtype, mtp); } catch (e) { displayError('Unsupported Configuration', e.message); return; }

    // UCM dump (0-hit), TP-partitioned → ×1. FA is dumped every hash block in
    // both modes; WA differs:
    //   block-wise (default): WA dumped at every hash-block boundary
    //   chunk-wise:           WA dumped only at chunk-end boundaries (1 per chunk)
    const numHashBlocks = cdiv(tokens, p.hashBlockSize);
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
                    <div style="color: var(--text-primary); font-weight: 500;">${p.numLayerTuples} (MTP ${p.mtp ? 'on' : 'off'})</div>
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

        <!-- Sub-panel 2: HBM Block Data Size (per block_id) -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header"><span>💽</span><span>HBM Block Data Size (per block_id)</span></div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem; margin-bottom: 0.5rem;">
                    <div style="color: var(--text-secondary);">Value:</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${p.hbmBlockDataSize.toLocaleString()} B = ${formatBytes(p.hbmBlockDataSize)}</div>
                </div>
                <div style="font-size: 0.68rem; color: var(--text-primary); background: var(--accent-soft); padding: 0.4rem; border-radius: 4px; margin-bottom: 0.3rem; font-family: monospace;">
                    ${isAscend ? `Ascend: ${p.hbmFormula} = ${p.hbmBlockDataSize.toLocaleString()}` : `CUDA block_stride = ${p.hbmFormula} = ${p.hbmBlockDataSize.toLocaleString()}`}
                </div>
                <div style="font-size: 0.68rem; color: var(--text-secondary); line-height: 1.4;">
                    One block_id's physical HBM footprint. HBM block count = single-card HBM ÷ this value.
                </div>
            </div>
        </div>

        <!-- Sub-panel 3: UCM Dump Block Data Size (per hash block) -->
        <div class="formula-card" style="margin-bottom: 0.625rem;">
            <div class="formula-header"><span>📦</span><span>UCM Dump Block Data Size (per hash block)</span></div>
            <div class="formula-content" style="font-size: 0.7rem;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem; margin-bottom: 0.5rem;">
                    <div style="color: var(--text-secondary);">FA file_size:</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${p.faFile.toLocaleString()} B</div>
                    <div style="color: var(--text-secondary);">WA file_size:</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${p.waFile.toLocaleString()} B</div>
                    <div style="color: var(--text-secondary);">Total per hash block:</div>
                    <div style="color: var(--text-primary); font-weight: 600;">${(p.faFile + p.waFile).toLocaleString()} B = ${formatBytes(p.faFile + p.waFile)}</div>
                </div>
                <div style="font-size: 0.68rem; color: var(--text-primary); background: var(--accent-soft); padding: 0.4rem; border-radius: 4px; margin-bottom: 0.3rem; font-family: monospace;">
                    FA = round_up(${p.faFormula}, 4096) = ${p.faFile.toLocaleString()}<br>
                    WA = round_up(${p.waFormula}, 4096) = ${p.waFile.toLocaleString()}
                </div>
                <div style="font-size: 0.68rem; color: var(--text-secondary); line-height: 1.4;">
                    hash_block_size = ${p.hashBlockSize} tokens (Ascend: bs×4; CUDA: 256 fixed). FA = MLA indexer (C4/C128), WA = SWA + Compressor tail.
                </div>
            </div>
        </div>

        <!-- Sub-panel 4: KV Cache HBM Occupancy -->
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
                    <div style="color: var(--text-primary); font-weight: 500;">⌈${tokens.toLocaleString()}/${p.hashBlockSize}⌉ = ${numHashBlocks}</div>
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
    const mtp = document.getElementById('hybrid-mtp').checked;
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
    try { p = deriveDSv4Params(config, bs, platform.id, kvDtype, mtp); } catch (e) { displayError('Unsupported Configuration', e.message); return; }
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
                    <div style="color: var(--text-primary); font-weight: 500;">${bs} (MTP ${mtp ? 'on' : 'off'})</div>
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
    const detail = p.isPagePacked
        ? batchSize + ' × ' + p.hashBlocks.toLocaleString() + ' hash blocks × ' + p.poolBytesPerBlock.toLocaleString() + ' B = ' + formatBytes(hbmBytes)
        : batchSize + ' × ' + p.entries.toLocaleString() + ' entries × ' + perEntry + ' B = ' + formatBytes(hbmBytes);
    const summary = buildCacheSummaryCard({
        hbmBytes: hbmBytes,
        ucmBytes: ucmBytes,
        hbmLabel: 'KV Cache HBM Occupancy ' + batchLabel,
        ucmLabel: 'KV Cache UCM Dump ' + batchLabel,
        hbmDetail: detail,
        ucmDetail: detail,
        mergedLabel: getI18nText('dsv41.mergedLabel'),
        mergedDetail: detail
    });
    const resultsContainer = document.getElementById('results-container');
    if (resultsContainer) {
        resultsContainer.innerHTML = summary + dsv41ConfigCardHtml(modelName, config, platform, p);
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
// Fetch Model Configuration from URL
// ============================================================

async function fetchModelConfigFromUrl(url) {
    try {
        let normalizedUrl = url.trim().replace(/\/+$/, '');
        normalizedUrl = normalizedUrl.replace(/\/(files|tree\/main|blob\/main|raw\/main|commits|issues|discussions).*$/, '');

        const urlObj = new URL(normalizedUrl);
        let modelIdentifier;
        let platform = '';

        if (urlObj.hostname.includes('huggingface.co')) {
            platform = 'huggingface';
            const pathParts = urlObj.pathname.split('/').filter(part => part && part !== 'models');
            const modelPathParts = pathParts.filter(part =>
                !['tree', 'blob', 'raw', 'commit', 'discussions', 'issues', 'pull'].includes(part)
            );
            if (modelPathParts.length >= 2) {
                modelIdentifier = modelPathParts.slice(0, 2).join('/');
            }
        } else if (urlObj.hostname.includes('modelscope.cn')) {
            platform = 'modelscope';
            const pathParts = urlObj.pathname.split('/').filter(part => part);
            if (pathParts.length >= 3 && pathParts[0] === 'models') {
                modelIdentifier = pathParts.slice(1, 3).join('/');
            }
        }

        if (!modelIdentifier) {
            throw new Error('Could not extract model identifier from URL.');
        }

        console.log('Fetching config for ' + platform + ' model: ' + modelIdentifier);

        let configData = null;

        // Try direct fetch
        try {
            if (platform === 'huggingface') {
                const apiUrl = 'https://huggingface.co/' + modelIdentifier + '/raw/main/config.json';
                const response = await fetch(apiUrl);
                if (response.ok) {
                    configData = await response.json();
                }
            } else if (platform === 'modelscope') {
                const endpoints = [
                    'https://modelscope.cn/api/v1/models/' + modelIdentifier + '/repo?Revision=master&FilePath=config.json',
                    'https://modelscope.cn/' + modelIdentifier + '/raw/master/config.json'
                ];
                for (const apiUrl of endpoints) {
                    try {
                        const response = await fetch(apiUrl);
                        if (response.ok) {
                            const contentType = response.headers.get('content-type');
                            if (contentType && contentType.includes('application/json')) {
                                const data = await response.json();
                                let rawContent = data.Data || data.data || data;
                                if (rawContent && rawContent.Content) {
                                    try {
                                        const decodedContent = atob(rawContent.Content);
                                        configData = JSON.parse(decodedContent);
                                    } catch (e) {
                                        configData = JSON.parse(rawContent.Content);
                                    }
                                } else if (typeof rawContent === 'object') {
                                    configData = rawContent;
                                }
                            } else {
                                const textData = await response.text();
                                configData = JSON.parse(textData);
                            }
                            if (configData && configData.hidden_size) break;
                        }
                    } catch (e) {
                        continue;
                    }
                }
            }
        } catch (e) {
            console.log('Direct fetch failed:', e);
        }

        // Check local configs
        if (!configData && modelConfigs[modelIdentifier]) {
            return modelConfigs[modelIdentifier];
        }

        if (!configData) {
            throw new Error('Unable to fetch model configuration. Please check the URL.');
        }

        const sourceConfig = configData.text_config || configData;

        // Preserve all fields including hybrid model indicators
        const transformedConfig = {
            hidden_size: sourceConfig.hidden_size,
            num_attention_heads: sourceConfig.num_attention_heads,
            num_hidden_layers: sourceConfig.num_hidden_layers,
            num_key_value_heads: sourceConfig.num_key_value_heads,
            kv_lora_rank: sourceConfig.kv_lora_rank,
            qk_rope_head_dim: sourceConfig.qk_rope_head_dim,
            head_dim: sourceConfig.head_dim,
            index_head_dim: sourceConfig.index_head_dim,
            compress_ratios: sourceConfig.compress_ratios || configData.compress_ratios,
            // Hybrid model indicators
            hybrid_layer_pattern: sourceConfig.hybrid_layer_pattern || configData.hybrid_layer_pattern,
            sliding_window: sourceConfig.sliding_window || configData.sliding_window,
            sliding_window_size: sourceConfig.sliding_window_size || configData.sliding_window_size,
            swa_num_key_value_heads: sourceConfig.swa_num_key_value_heads || configData.swa_num_key_value_heads,
            swa_num_attention_heads: sourceConfig.swa_num_attention_heads || configData.swa_num_attention_heads,
            swa_head_dim: sourceConfig.swa_head_dim || configData.swa_head_dim,
            add_swa_attention_sink_bias: sourceConfig.add_swa_attention_sink_bias || configData.add_swa_attention_sink_bias,
            layer_types: sourceConfig.layer_types,
            linear_attention: sourceConfig.linear_attention,
            linear_num_key_heads: sourceConfig.linear_num_key_heads,
            linear_key_head_dim: sourceConfig.linear_key_head_dim,
            global_head_dim: sourceConfig.global_head_dim,
            num_global_key_value_heads: sourceConfig.num_global_key_value_heads,
            window_attention: sourceConfig.window_attention || configData.window_attention,
            attention_window: sourceConfig.attention_window || configData.attention_window,
            mixed_attention: sourceConfig.mixed_attention || configData.mixed_attention,
            sparse_attention: sourceConfig.sparse_attention || configData.sparse_attention,
            full_attention_layers: sourceConfig.full_attention_layers || configData.full_attention_layers,
            sliding_attention_layers: sourceConfig.sliding_attention_layers || configData.sliding_attention_layers,
            linear_attention_layers: sourceConfig.linear_attention_layers || configData.linear_attention_layers,
            _modelName: modelIdentifier
        };

        Object.keys(transformedConfig).forEach(key => {
            if (key !== '_modelName' && transformedConfig[key] === undefined) {
                delete transformedConfig[key];
            }
        });

        return transformedConfig;

    } catch (error) {
        console.error('Error fetching model config:', error);
        throw error;
    }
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
        i++;
    }
}

function clearDetailSections() {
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
    detailSectionNodes.forEach(function(section) { content.appendChild(section); });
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
            title.innerHTML = header.innerHTML;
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
    resultsContainer.innerHTML = `
        ${summaryCard}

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
                <div style="font-size: 0.7rem; color: var(--text-primary); background: var(--accent-soft); padding: 0.4rem; border-radius: 4px; margin-bottom: 0.4rem; font-family: monospace;">
                    ${result.blockFormula}
                </div>
                <div style="font-size: 0.7rem; color: var(--text-secondary); line-height: 1.4;">
                    Single-TP-rank, one block's physical bytes in HBM. For standard models this equals the UCM dump file's block-data-size (vLLM allocates N blocks → UCM dumps N blocks).
                </div>
            </div>
        </div>

        <!-- Sub-panel 3: KV Cache HBM Occupancy -->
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
    }
    ['hybrid-base-block-size', 'hybrid-kv-dtype', 'hybrid-mtp', 'tp', 'hybrid-chunk-prefill', 'batch-size'].forEach(function(id) {
        const el = document.getElementById(id);
        if (el) el.addEventListener('change', function() { updateModelInputsVisibility(); updateCurrentFormulaReference(); });
    });
    const blockSizeEl = document.getElementById('block-size');
    if (blockSizeEl) blockSizeEl.addEventListener('change', function() { updateCurrentFormulaReference(); });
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
    setupTranslationObserver();
    setupEmbeddedIntegration();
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
