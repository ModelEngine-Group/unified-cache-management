const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const DOCS_ROOT = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(DOCS_ROOT, '..', '..');
const CORE = require(path.join(DOCS_ROOT, 'docs/assets/kv-calc-core.js'));

function loadModels() {
    const source = fs.readFileSync(path.join(DOCS_ROOT, 'docs/assets/model-configs.js'), 'utf8');
    const sandbox = { console: console };
    vm.runInNewContext(source + '\n;globalThis.__models = getEmbeddedModelConfigs();', sandbox);
    return sandbox.__models;
}
const models = loadModels();

test('static calculator assets stay in sync between docs/source and docs-site', () => {
    for (const name of ['calculator.js', 'kv-calc-core.js', 'kv-calc-i18n.js', 'kv_cache_calculator.html', 'styles.css', 'model-configs.js']) {
        const a = fs.readFileSync(path.join(REPO_ROOT, 'docs/source/_static', name), 'utf8');
        const b = fs.readFileSync(path.join(DOCS_ROOT, 'docs/assets', name), 'utf8');
        assert.equal(a, b, name + ' differs between docs/source/_static and docs/docs-site/docs/assets');
    }
});

test('platform profiles expose defaults and A5 capabilities', () => {
    assert.equal(CORE.getPlatform('vllm').defaultBlockSize, 64);
    assert.equal(CORE.getPlatform('vllm').isAscend, false);
    const a2 = CORE.getPlatform('vllm-ascend-a2');
    const a5 = CORE.getPlatform('vllm-ascend-a5');
    assert.equal(a2.isAscend, true);
    assert.equal(a2.isA5, false);
    assert.equal(a2.defaultBlockSize, 128);
    assert.equal(a5.isAscend, true);
    assert.equal(a5.isA5, true);
    assert.equal(a5.defaultBlockSize, 128);
});

test('GQA KV heads are split by TP with a floor of one head per rank', () => {
    const qwen = models['Qwen/Qwen3-32B'];
    const tp1 = CORE.computeStandardSpec(qwen, { tp: 1, blockSize: 64, dtypeSize: 2 });
    const tp4 = CORE.computeStandardSpec(qwen, { tp: 4, blockSize: 64, dtypeSize: 2 });
    const tp16 = CORE.computeStandardSpec(qwen, { tp: 16, blockSize: 64, dtypeSize: 2 });
    assert.equal(tp1.kvHeadsPerRank, 8);
    assert.equal(tp4.kvHeadsPerRank, 2);
    assert.equal(tp16.kvHeadsPerRank, 1);
    assert.equal(tp1.blockDataSize, 16777216);
    assert.equal(tp4.blockDataSize, 4194304);
    assert.equal(tp16.blockDataSize, 2097152);
    assert.equal(tp1.warnings.length, 0);
    assert.equal(tp16.warnings.length, 1);
    assert.match(tp16.warnings[0], /replicated/);
});

test('MLA / DSA are rank-shared and not divided by TP', () => {
    const dsv3 = models['deepseek-ai/DeepSeek-V3'];
    const tp1 = CORE.computeStandardSpec(dsv3, { tp: 1, blockSize: 64, dtypeSize: 2 });
    const tp8 = CORE.computeStandardSpec(dsv3, { tp: 8, blockSize: 64, dtypeSize: 2 });
    assert.equal(tp1.rankShared, true);
    assert.equal(tp8.blockDataSize, tp1.blockDataSize);
    assert.equal(tp1.blockDataSize, 61 * 64 * 576 * 2);

    const dsv32 = models['deepseek-ai/DeepSeek-V3.2'];
    const auto = CORE.computeStandardSpec(dsv32, { tp: 8, blockSize: 64, dtypeSize: 2, indexerPrecision: 'auto' });
    const ascendAuto = CORE.computeStandardSpec(dsv32, { tp: 8, blockSize: 64, dtypeSize: 2, indexerPrecision: 'auto', isAscend: true });
    const bf16 = CORE.computeStandardSpec(dsv32, { tp: 8, blockSize: 64, dtypeSize: 2, indexerPrecision: 'bf16' });
    const int8Scale = CORE.computeStandardSpec(dsv32, { tp: 8, blockSize: 64, dtypeSize: 2, indexerPrecision: 'int8_scale' });
    const c4 = CORE.computeStandardSpec(dsv32, { tp: 8, blockSize: 64, dtypeSize: 2, indexerPrecision: 'c4' });
    const fp8 = CORE.computeStandardSpec(dsv32, { tp: 8, blockSize: 64, dtypeSize: 2, indexerPrecision: 'fp8' });
    assert.equal(auto.indexerBytes, 132);
    assert.equal(ascendAuto.indexerBytes, 256);
    assert.equal(bf16.indexerBytes, 256);
    assert.equal(int8Scale.indexerBytes, 130);
    assert.equal(c4.indexerBytes, 68);
    assert.equal(fp8.indexerBytes, 128);
    assert.equal(auto.blockDataSize, 5012736);
    assert.equal(ascendAuto.blockDataSize, 5496832);
    assert.equal(bf16.blockDataSize, 5496832);
    assert.equal(fp8.blockDataSize, 4997120);
});

test('DeepSeek V4 A2/A3 vs A5 page tables and row widths', () => {
    const cfg = models['deepseek-ai/DeepSeek-V4-Flash'];
    const cuda = CORE.deriveDSv4Params(cfg, 128, 'vllm', 'auto', false);
    assert.deepEqual(cuda.rows, { main: 584, swa: 584, indexer: 132 });
    assert.equal(cuda.kvDtype, 'fp8_ds_mla');
    assert.equal(cuda.hashBlockSize, 256);
    assert.equal(cuda.hbmBlockDataSize, 870912);
    assert.equal(cuda.faFile, 987136);
    assert.equal(cuda.waFile, 4075520);

    const a2 = CORE.deriveDSv4Params(cfg, 128, 'vllm-ascend-a2', 'auto', false);
    assert.deepEqual(a2.rows, { main: 1024, swa: 1024, indexer: 130 });
    assert.deepEqual(a2.pageLayout, [128, 128, 8, 32]);
    assert.deepEqual(a2.pagePads, [16640, 131072]);
    assert.equal(a2.numLayerTuples, 22);
    assert.equal(a2.hashBlockSize, 512);
    assert.equal(a2.hbmBlockDataSize, 3249664);
    assert.equal(a2.faFile, 3186688);
    assert.equal(a2.waFile, 6496256);
    assert.equal(a2.alignmentTokens, 16384);

    const a2int8 = CORE.deriveDSv4Params(cfg, 128, 'vllm-ascend-a2', 'int8', false);
    assert.deepEqual(a2int8.rows, { main: 512, swa: 512, indexer: 130 });
    assert.equal(a2int8.hbmBlockDataSize, 1807872);

    const a5 = CORE.deriveDSv4Params(cfg, 128, 'vllm-ascend-a5', 'auto', false);
    assert.deepEqual(a5.rows, { main: 1024, swa: 1024, indexer: 132 });
    assert.deepEqual(a5.pageLayout, [128, 128, 8, 16]);
    assert.deepEqual(a5.pagePads, [16896, 131072]);
    assert.equal(a5.hbmBlockDataSize, 3255296);
    assert.equal(a5.faFile, 3190784);
    assert.equal(a5.waFile, 6496256);

    const a5fp8 = CORE.deriveDSv4Params(cfg, 128, 'vllm-ascend-a5', 'fp8', false);
    assert.deepEqual(a5fp8.rows, { main: 608, swa: 608, indexer: 132 });
    assert.deepEqual(a5fp8.pagePads, [16896, 77824]);
    assert.equal(a5fp8.hbmBlockDataSize, 2083840);
    assert.equal(a5fp8.faFile, 2039808);
    assert.equal(a5fp8.waFile, 4206592);

    const a5mtp = CORE.deriveDSv4Params(cfg, 128, 'vllm-ascend-a5', 'fp8', true);
    // vllm-ascend deepseek_v4/cache_config.py: each draft layer takes a full trailing tuple slot.
    assert.equal(a5mtp.draftLayers, 1);
    assert.equal(a5mtp.hbmBlockDataSize - a5fp8.hbmBlockDataSize, 128 * (608 + 132));
    const a5dspark = CORE.deriveDSv4Params(cfg, 128, 'vllm-ascend-a5', 'fp8', 'dspark');
    assert.equal(a5dspark.draftLayers, 3);
    assert.equal(a5dspark.numTotalLayers, a5fp8.numTotalLayers + 3);
    assert.equal(a5dspark.hbmBlockDataSize - a5fp8.hbmBlockDataSize, 3 * 128 * (608 + 132));
});

test('DeepSeek V4 rejects unsupported platform/dtype/block combinations', () => {
    const cfg = models['deepseek-ai/DeepSeek-V4-Flash'];
    assert.throws(() => CORE.deriveDSv4Params(cfg, 128, 'vllm-ascend-a2', 'fp8', false), /A2\/A3 does not support fp8/);
    assert.throws(() => CORE.deriveDSv4Params(cfg, 128, 'vllm-ascend-a5', 'int8', false), /int8 is an A2\/A3 path/);
    assert.throws(() => CORE.deriveDSv4Params(cfg, 256, 'vllm-ascend-a5', 'auto', false), /requires block size 32\/64\/128/);
});

test('hybrid alignment kernel differs between vLLM CUDA and vLLM-Ascend', () => {
    assert.equal(CORE.resolveLinearHybridKernel(false, false), 16);
    assert.equal(CORE.resolveLinearHybridKernel(false, true), 128);
    assert.equal(CORE.resolveLinearHybridKernel(true, false), 128);
    assert.equal(CORE.resolveLinearHybridKernel(true, true), 128);
});

test('calculator HTML is unified, bilingual and exposes family/model controls', () => {
    const html = fs.readFileSync(path.join(DOCS_ROOT, 'docs/assets/kv_cache_calculator.html'), 'utf8');
    assert.match(html, /id="platform-select"/);
    assert.match(html, /id="hybrid-kv-dtype"/);
    assert.match(html, /id="indexer-precision"/);
    assert.match(html, /id="family-select"/);
    assert.doesNotMatch(html, /lang-switch|lang-zh|lang-en/);
    assert.doesNotMatch(html, /config-tab-/);
    assert.doesNotMatch(html, /id="model-url"/);
    assert.ok(html.indexOf('kv-calc-core.js') < html.indexOf('calculator.js'));
    assert.ok(html.indexOf('kv-calc-i18n.js') < html.indexOf('calculator.js'));
    assert.match(html, /id="tp-group"/);
    assert.doesNotMatch(html, /id="model-summary"/);
    assert.doesNotMatch(html, /id="platform-hint"/);
    assert.doesNotMatch(html, /platform-reference/);
    assert.doesNotMatch(html, /hint\.hybridDtype/);
    assert.doesNotMatch(html, /calc-toolbar-title/);
    assert.match(html, /<option value="vllm-ascend-a2"[^>]*selected/);
});

test('bilingual dictionary covers every data-i18n key in the calculator HTML', () => {
    const i18n = require(path.join(DOCS_ROOT, 'docs/assets/kv-calc-i18n.js'));
    const html = fs.readFileSync(path.join(DOCS_ROOT, 'docs/assets/kv_cache_calculator.html'), 'utf8');
    const keys = new Set();
    for (const match of html.matchAll(/data-i18n(?:-html)?="([^"]+)"/g)) keys.add(match[1]);
    assert.ok(keys.size > 20);
    for (const key of keys) {
        assert.equal(typeof i18n.STATIC.en[key], 'string', 'missing English translation for ' + key);
        assert.equal(typeof i18n.STATIC.zh[key], 'string', 'missing Chinese translation for ' + key);
    }
    assert.equal(i18n.STATIC.zh['label.modelFamily'], '模型系列');
    assert.equal(i18n.STATIC.en['label.modelFamily'], 'Model family');
    assert.equal(i18n.STATIC.zh['label.gpuMemory'], '单卡可用于 KV Cache 的显存（GiB）');
    assert.equal(typeof i18n.STATIC.en['dsv41.replayNote'], 'string');
    assert.equal(typeof i18n.STATIC.zh['dsv41.replayNote'], 'string');
    assert.ok(i18n.DYNAMIC_ZH['Model Configuration']);
});

test('model catalog covers user-guide model families and new models', () => {
    const expected = [
        'deepseek-ai/DeepSeek-V3.1-Terminus', 'deepseek-ai/DeepSeek-V3.2',
        'deepseek-ai/DeepSeek-V4-Flash', 'deepseek-ai/DeepSeek-V4-Flash-0731', 'deepseek-ai/DeepSeek-V4-Pro', 'deepseek-ai/DeepSeek-V4-Pro-0813',
        'deepseek-ai/DeepSeek-V4.1-Flash', 'deepseek-ai/DeepSeek-V4.1-Flash-1017', 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
        'Qwen/Qwen3-32B', 'Qwen/Qwen3-235B-A22B', 'Qwen/Qwen3-Next-80B-A3B-Instruct', 'Qwen/Qwen3-Next-80B-A3B-Thinking',
        'Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-27B', 'Qwen/Qwen3.5-397B-A17B', 'Qwen/Qwen3.6-27B', 'Qwen/Qwen3.6-35B-A3B',
        'Qwen/Qwen3.8-2.4T-A95B', 'Qwen/Qwen3.8-27B', 'Qwen/Qwen3.8-Flash-Next', 'Qwen/Qwen4-35B-A3B',
        'Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-14B-Instruct', 'Qwen/Qwen2.5-Coder-32B-Instruct',
        'zai-org/GLM-4.7', 'zai-org/GLM-5', 'zai-org/GLM-5.1', 'zai-org/GLM-5.2', 'zai-org/GLM-5.3', 'zai-org/GLM-5.3-Flash',
        'moonshot/Kimi-K2-Thinking', 'moonshot/Kimi-K2.5', 'moonshot/Kimi-K2.6', 'moonshot/Kimi-K3',
        'minimax/MiniMax-M2.5', 'minimax/MiniMax-M2.7', 'minimax/MiniMax-M3', 'MiniMaxAI/MiniMax-M3.1-Flash'
    ];
    for (const name of expected) assert.ok(models[name], 'missing model ' + name);
    const families = new Set(Object.values(models).map((cfg) => cfg.family));
    for (const family of ['DeepSeek', 'Qwen', 'GLM', 'Kimi', 'Llama', 'MiniMax']) {
        assert.ok(families.has(family), 'missing family ' + family);
    }
    assert.equal(Object.keys(models).length, 66);
    assert.deepEqual(Object.keys(models['deepseek-ai/DeepSeek-V4-Pro-0813']).sort(), Object.keys(models['deepseek-ai/DeepSeek-V4-Pro']).sort());
    assert.equal(models['deepseek-ai/DeepSeek-V4-Pro-0813'].num_hidden_layers, 61);
    assert.equal(models['deepseek-ai/DeepSeek-V4-Pro-0813'].compress_ratios.length, 62);
    assert.equal(models['deepseek-ai/DeepSeek-V4-Flash-0731'].num_hidden_layers, 43);
    assert.equal(models['deepseek-ai/DeepSeek-V4-Flash-0731'].compress_ratios.length, 44);
});

test('DeepSeek V4.1 shared cache entries and Ascend page-pool sizing', () => {
    const cfg = models['deepseek-ai/DeepSeek-V4.1-Flash'];
    const opts = { blockSize: 128, chunkPrefill: 2048 };
    const a5 = CORE.deriveDSv41Params(cfg, 'vllm-ascend-a5', 'auto', 1024, opts);
    assert.equal(a5.ratio2Sources, 3);
    assert.equal(a5.ratio1Sources, 1);
    assert.deepEqual(Array.from(a5.kvSourceLayers), [2, 8, 14, 20]);
    assert.equal(a5.entries, 3 * 512 + 1024);
    assert.equal(a5.kvEntryBytes, 320);
    assert.equal(a5.indexerEntryBytes, 68);
    // A5 layer 20 includes k_cache_folded (+8,704 B/block): 3*24,832 + 58,368 = 132,864 B/block.
    assert.equal(a5.logicalBytesPerBlock, 132864);
    assert.equal(a5.paddingBytesPerBlock, 329984);
    assert.equal(a5.logicalBytesPerSequence, 8 * 132864);
    assert.equal(a5.isPagePacked, true);
    assert.equal(a5.blockSize, 128);
    assert.equal(a5.poolBytesPerBlock, 462848);
    assert.equal(a5.faBytesPerBlock, 462848);
    assert.equal(a5.waBytesPerBlock, 0);
    assert.equal(a5.swaReplay, true);
    assert.equal(a5.tailBlocks, 1);
    assert.equal(a5.swaLayers, 40);
    assert.equal(a5.hashBlocks, 8);
    assert.equal(a5.hbmOccupancyBytes, 8 * 462848);
    assert.equal(a5.hbmOccupancyBytes, 3702784);
    assert.equal(a5.ucmBlockwiseBytes, a5.hbmOccupancyBytes);
    assert.equal(a5.ucmChunkwiseBytes, a5.hbmOccupancyBytes);
    assert.equal(a5.kvDtype, 'fp4_packed');

    const a5fp8 = CORE.deriveDSv41Params(cfg, 'vllm-ascend-a5', 'fp8', 1024, opts);
    assert.equal(a5fp8.kvDtype, 'fp8_packed');
    assert.equal(a5fp8.kvEntryBytes, 320);
    assert.equal(a5fp8.poolBytesPerBlock, 462848);
    assert.equal(a5fp8.hbmOccupancyBytes, a5.hbmOccupancyBytes);

    const cuda = CORE.deriveDSv41Params(cfg, 'vllm', 'auto', 1024, opts);
    assert.equal(cuda.isPagePacked, false);
    assert.equal(cuda.kvEntryBytes, 288);
    assert.equal(cuda.indexerEntryBytes, 68);
    assert.equal(cuda.bytesPerSequence, 911360);

    const a2 = CORE.deriveDSv41Params(cfg, 'vllm-ascend-a2', 'auto', 1024, opts);
    assert.equal(a2.kvEntryBytes, 1024);
    assert.equal(a2.indexerEntryBytes, 130);
    assert.equal(a2.logicalBytesPerSequence, 2560 * 1154);
    assert.equal(a2.poolBytesPerBlock, 540928);
    assert.equal(a2.hbmOccupancyBytes, 8 * 540928);
    assert.equal(a2.hbmOccupancyBytes, 4327424);

    const a2int8 = CORE.deriveDSv41Params(cfg, 'vllm-ascend-a2', 'int8', 1024, opts);
    assert.equal(a2int8.kvDtype, 'int8_swa_bf16');
    assert.equal(a2int8.kvEntryBytes, 544);
    // INT8_LONG_KV_SLOTS = 2 in vllm-ascend cache_config.py: 2 * 131,072 = 262,144 B/block.
    assert.equal(a2int8.sources.length, 2);
    assert.equal(a2int8.poolBytesPerBlock, 262144);
    assert.equal(a2int8.hbmOccupancyBytes, 8 * 262144);
});

test('DeepSeek V4.1 1M-token Ascend HBM and UCM sizes match the shared page layout', () => {
    const cfg = models['deepseek-ai/DeepSeek-V4.1-Flash'];
    const opts = { blockSize: 128, chunkPrefill: 2048 };

    // 1,048,576 tokens = 8,192 full 128-token blocks: A5 3.53 GiB, A3 4.13 GiB.
    const a5 = CORE.deriveDSv41Params(cfg, 'vllm-ascend-a5', 'auto', 1048576, opts);
    assert.equal(a5.hashBlocks, 8192);
    assert.equal(a5.hbmOccupancyBytes, 3791650816);
    assert.equal((a5.hbmOccupancyBytes / Math.pow(1024, 3)).toFixed(3), '3.531');
    const a3 = CORE.deriveDSv41Params(cfg, 'vllm-ascend-a2', 'auto', 1048576, opts);
    assert.equal(a3.hbmOccupancyBytes, 4431282176);
    assert.equal((a3.hbmOccupancyBytes / Math.pow(1024, 3)).toFixed(3), '4.127');

    // 1,024,000 tokens = 8,000 full blocks; 2,048-token chunk prefill = 500 chunks.
    const a5m = CORE.deriveDSv41Params(cfg, 'vllm-ascend-a5', 'auto', 1024000, opts);
    assert.equal(a5m.hashBlocks, 8000);
    assert.equal(a5m.hbmOccupancyBytes, 3702784000);
    assert.equal((a5m.hbmOccupancyBytes / Math.pow(1024, 3)).toFixed(3), '3.448');
    assert.equal(a5m.numChunks, 500);
    // SWA replay: WA is not persisted, so UCM dump equals HBM (FA pages only).
    assert.equal(a5m.ucmBlockwiseBytes, a5m.hbmOccupancyBytes);
    assert.equal(a5m.ucmChunkwiseBytes, a5m.hbmOccupancyBytes);
    assert.equal(a5m.ucmBlockwiseBytes, 3702784000);
    const a3m = CORE.deriveDSv41Params(cfg, 'vllm-ascend-a2', 'auto', 1024000, opts);
    assert.equal(a3m.hbmOccupancyBytes, 4327424000);
    // A2/A3 BF16 poolBytesPerBlock=540928 is not 4 KiB-aligned; io_direct pads FA record to 544768 B.
    assert.equal(a3m.faBytesPerBlock, 544768);
    assert.equal(a3m.ucmBlockwiseBytes, 8000 * 544768);
    assert.equal(a3m.ucmChunkwiseBytes, 8000 * 544768);

    // Chunk prefill does not change V4.1 KV cache sizes when WA is replayed.
    for (const hw of ['vllm-ascend-a2', 'vllm-ascend-a5']) {
        const c1 = CORE.deriveDSv41Params(cfg, hw, 'auto', 1024000, { blockSize: 128, chunkPrefill: 256 });
        const c2 = CORE.deriveDSv41Params(cfg, hw, 'auto', 1024000, { blockSize: 128, chunkPrefill: 8192 });
        assert.equal(c1.hbmOccupancyBytes, c2.hbmOccupancyBytes);
        assert.equal(c1.ucmBlockwiseBytes, c2.ucmBlockwiseBytes);
        assert.equal(c1.ucmChunkwiseBytes, c2.ucmChunkwiseBytes);
    }

    // Smaller blocks keep 32-row compressor state pages, so per-token cost grows.
    assert.equal(CORE.deriveDSv41Params(cfg, 'vllm-ascend-a5', 'auto', 1024, { blockSize: 64, chunkPrefill: 2048 }).poolBytesPerBlock, 428032);
    assert.equal(CORE.deriveDSv41Params(cfg, 'vllm-ascend-a2', 'auto', 1024, { blockSize: 64, chunkPrefill: 2048 }).poolBytesPerBlock, 467072);
    assert.equal(CORE.deriveDSv41Params(cfg, 'vllm-ascend-a2', 'auto', 1024, { blockSize: 128, chunkPrefill: 2048 }).poolBytesPerBlock, 540928);
});

test('DeepSeek V4.1 rejects unsupported platform and dtype combinations', () => {
    const cfg = models['deepseek-ai/DeepSeek-V4.1-Flash'];
    assert.throws(() => CORE.deriveDSv41Params(cfg, 'vllm-ascend-a2', 'fp8', 1024), /does not support fp8/);
    assert.throws(() => CORE.deriveDSv41Params(cfg, 'vllm-ascend-a5', 'int8', 1024), /int8 is an A2\/A3 path/);
});

test('DSA shared indexer counts only full-attention indexer layers', () => {
    const glm53 = models['zai-org/GLM-5.3'];
    const s53 = CORE.computeStandardSpec(glm53, { tp: 1, blockSize: 64, dtypeSize: 2, indexerPrecision: 'auto' });
    assert.equal(s53.indexerLayers, 21);
    assert.equal(s53.blockDataSize, 78 * 64 * 576 * 2 + 21 * 64 * 132);
    assert.equal(s53.blockDataSize, 5928192);
    assert.equal(s53.rankShared, true);
});

test('GLM-5.4 loop SWA metadata and MiniMax M3 MSA block sizes', () => {
    const glm54 = Object.assign({}, models['zai-org/GLM-5.3'], { loop_swa_layers: 28, loop_swa_window: 128 });
    const s54 = CORE.computeStandardSpec(glm54, { tp: 1, blockSize: 64, dtypeSize: 2, indexerPrecision: 'auto' });
    assert.equal(s54.loopSwaLayers, 28);
    assert.equal(s54.loopSwaWindow, 128);
    assert.equal(s54.blockDataSize, 5928192);
    assert.equal(s54.blockDataSize + s54.loopSwaLayers * s54.loopSwaWindow * s54.mainLayerBytes,
        5928192 + 28 * 128 * 1152);

    const m3 = models['minimax/MiniMax-M3'];
    const s3 = CORE.computeStandardSpec(m3, { tp: 1, blockSize: 64, dtypeSize: 2, indexerPrecision: 'auto' });
    assert.equal(s3.archLabel, 'MSA (Sparse Attention)');
    assert.equal(s3.indexerLayers, 57);
    assert.equal(s3.indexerBytes, 256);
    assert.equal(s3.blockDataSize, 60 * 64 * 2 * 4 * 128 * 2 + 57 * 64 * 256);
    assert.equal(s3.blockDataSize, 8798208);

    const m3tp8 = CORE.computeStandardSpec(m3, { tp: 8, blockSize: 64, dtypeSize: 2, indexerPrecision: 'auto' });
    assert.equal(m3tp8.kvHeadsPerRank, 1);
    assert.equal(m3tp8.warnings.length, 1);
    assert.equal(m3tp8.blockDataSize, 60 * 64 * 2 * 1 * 128 * 2 + 57 * 64 * 256);

    // MiniMax-M3.1-Flash has a 4D indexer with per-rank index_n_heads axis.
    const m31 = models['MiniMaxAI/MiniMax-M3.1-Flash'];
    const m31tp1 = CORE.computeStandardSpec(m31, { tp: 1, blockSize: 64, dtypeSize: 2, indexerPrecision: 'auto' });
    const m31tp4 = CORE.computeStandardSpec(m31, { tp: 4, blockSize: 64, dtypeSize: 2, indexerPrecision: 'auto' });
    assert.equal(m31tp1.indexerBytes, 4 * 256);
    assert.equal(m31tp4.indexerBytes, 1 * 256);
    assert.equal(m31tp1.blockDataSize, 60 * 64 * 2 * 4 * 128 * 2 + 60 * 64 * 1024);
    assert.equal(m31tp4.blockDataSize, 60 * 64 * 2 * 1 * 128 * 2 + 60 * 64 * 256);
});

test('Qwen4 QSA compressed key lives in independent slots (does not shrink block_size) and MTP adds conv state row', () => {
    const qwen4 = models['Qwen/Qwen3.8-Flash-Next'];
    const pNoMtp = CORE.deriveLinearHybridParams(qwen4, 1, false, false);
    const pMtp = CORE.deriveLinearHybridParams(qwen4, 1, false, true);
    // Main GQA per-layer = 2 * 256 * 2 * 2 = 2048 B (QSA compressed key is a separate slot).
    assert.equal(pNoMtp.attnTokenPerPageToken, 2048);
    const expectedQsaPage = (pNoMtp.blockSize / 4) * 1 * 128 * 2;
    assert.equal(pNoMtp.blockDataSize, pNoMtp.numTensors * pNoMtp.pageSize + qwen4.num_full_attn_layers * expectedQsaPage);
    assert.equal(pMtp.convSize > pNoMtp.convSize, true);
    assert.equal(pMtp.numTensors, 13);
    assert.equal(pNoMtp.numTensors, 12);
});

test('Ascend C8 packed formats match vllm-ascend formulas across DSA, GLM-5.3-Flash, Kimi-K3, MiniMax-M3, and Qwen4', () => {
    // DSA (GLM-5.2 / GLM-5.3 / DeepSeek-V3.2): 512 + 64*2 + 16 = 656 B/token on Ascend C8.
    const glm53 = models['zai-org/GLM-5.3'];
    const glm53C8 = CORE.computeStandardSpec(glm53, { tp: 1, blockSize: 128, dtypeSize: 1, indexerPrecision: 'int8_scale', isAscend: true });
    assert.equal(glm53C8.mainLayerBytes, 656);
    assert.equal(glm53C8.indexerBytes, 130);

    // GLM-5.3-Flash (pure NoPE, qk_rope=0): 512 + 0 + 16 = 528 B/token on Ascend C8.
    const glm53f = models['zai-org/GLM-5.3-Flash'];
    const glm53fC8 = CORE.deriveLinearHybridParams(glm53f, 1, true, false, { kvDtype: 'c8', isA5: false });
    assert.equal(glm53fC8.attnTokenPerPageToken, 528);

    // Kimi-K3 (MLA + KDA, qk_rope=64): 512 + 64*2 + 16 = 656 B/token on Ascend C8.
    const kimi = models['moonshot/Kimi-K3'];
    const kimiC8 = CORE.deriveLinearHybridParams(kimi, 1, true, false, { kvDtype: 'c8', isA5: false });
    assert.equal(kimiC8.attnTokenPerPageToken, 656);

    // MiniMax-M3 Ascend INT8 C8: 2*128 + 4 FP32 K scale = 260 B/head.
    const m3 = models['minimax/MiniMax-M3'];
    const m3C8 = CORE.computeStandardSpec(m3, { tp: 1, blockSize: 128, dtypeSize: 1, indexerPrecision: 'auto', isAscend: true });
    assert.equal(m3C8.mainLayerBytes, 4 * 260);

    // Qwen4 QSA Ascend C8: A2/A3 INT8 (2*256 + 4 = 516 B/head), A5 MXFP8 (2*(256+8) = 528 B/head).
    const qwen4 = models['Qwen/Qwen3.8-Flash-Next'];
    const q4A2 = CORE.deriveLinearHybridParams(qwen4, 1, true, false, { kvDtype: 'c8', isA5: false });
    const q4A5 = CORE.deriveLinearHybridParams(qwen4, 1, true, false, { kvDtype: 'c8', isA5: true });
    assert.equal(q4A2.attnTokenPerPageToken, 2 * 516);
    assert.equal(q4A5.attnTokenPerPageToken, 2 * 528);
});

test('V4.1 and MSA interface keys are translated', () => {
    const i18n = require(path.join(DOCS_ROOT, 'docs/assets/kv-calc-i18n.js'));
    assert.equal(i18n.STATIC.en['modelType.msa'], 'MSA');
    assert.equal(i18n.STATIC.zh['modelType.msa'], 'MSA');
    for (const key of ['dsv41.hbm', 'dsv41.ucm', 'dsv41.entriesTitle', 'dsv41.excluded', 'dsv41.maxTokensLabel']) {
        assert.equal(typeof i18n.STATIC.en[key], 'string', key);
        assert.equal(typeof i18n.STATIC.zh[key], 'string', key);
    }
    const calc = fs.readFileSync(path.join(DOCS_ROOT, 'docs/assets/calculator.js'), 'utf8');
    assert.match(calc, /config\.is_dsv41/);
    assert.match(calc, /function onModelSelect\(\) \{[\s\S]*?calculateCurrentModel\(\);[\s\S]*?\}/);
    assert.match(calc, /function tpAffectsKvCache/);
    assert.match(calc, /function buildCacheSummaryCard/);
    assert.match(calc, /function buildKpiStripHtml/);
    assert.match(calc, /function scheduleRecalculate/);
    assert.match(calc, /function setTokenPreset/);
    assert.doesNotMatch(calc, /option\.textContent = getModelShortName\(name\) \+ ' · '/);
    assert.match(calc, /option\.textContent = getModelShortName\(name\);/);
    assert.match(calc, /platformEl\.value = 'vllm-ascend-a2'/);
    assert.match(calc, /\.reverse\(\)/);
    assert.match(calc, /setGroupVisible\('tp-group'/);
    assert.equal(typeof i18n.STATIC.en['modelSummary.tpIndependent'], 'string');
    assert.equal(i18n.STATIC.en['dsv41.mergedLabel'], 'KV Cache Occupancy (HBM = UCM, TP ×1)');
    assert.ok(i18n.PATTERNS_ZH.some(([re, out]) => re.test('KV Cache Occupancy (HBM = UCM, 2 reqs)') && out.includes('$1')));
    assert.equal(typeof i18n.STATIC.zh['modelSummary.tpIndependent'], 'string');
});
