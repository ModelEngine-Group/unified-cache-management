(function (root, factory) {
    if (typeof module === 'object' && module.exports) { module.exports = factory(); }
    else { root.KVCalcCore = factory(); }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
    'use strict';

    const PLATFORMS = {
        'vllm': { id: 'vllm', label: 'vLLM (CUDA / ROCm / CPU)', short: 'vLLM', isAscend: false, isA5: false, defaultBlockSize: 64, blockHint: 'vLLM main default is 64; the selected attention backend may adjust it.' },
        'vllm-ascend-a2': { id: 'vllm-ascend-a2', label: 'vLLM-Ascend · Atlas A2/A3', short: 'Ascend A2/A3', isAscend: true, isA5: false, defaultBlockSize: 128, blockHint: 'Ascend normally uses 128-token blocks; DSV4/V4.1 and packed C8/MXFP models have dedicated tables.' },
        'vllm-ascend-a5': { id: 'vllm-ascend-a5', label: 'vLLM-Ascend · Ascend 950 (A5)', short: 'Ascend A5 (950)', isAscend: true, isA5: true, defaultBlockSize: 128, blockHint: 'Ascend 950 (A5) has packed FP4/FP8 cache formats and its own DSV4 page tables.' }
    };

    function getPlatform(id) { return PLATFORMS[id] || PLATFORMS['vllm']; }

    function formatBytes(bytes) {
        if (bytes >= Math.pow(1024, 3)) return (bytes / Math.pow(1024, 3)).toFixed(4) + ' GiB';
        if (bytes >= Math.pow(1024, 2)) return (bytes / Math.pow(1024, 2)).toFixed(2) + ' MiB';
        if (bytes >= 1024) return (bytes / 1024).toFixed(2) + ' KiB';
        return bytes + ' B';
    }
    function cdiv(a, b) { return Math.ceil(a / b); }
    function roundUp(x, alignment) { return Math.ceil(x / alignment) * alignment; }
    function gcd(a, b) { return b === 0 ? a : gcd(b, a % b); }
    function lcm(a, b) { return (a * b) / gcd(a, b); }

    function reachableHashCount(tokens, lbs, sw, alignment) {
        const need = cdiv(sw - 1, lbs);
        const perSegment = Math.floor(alignment / lbs);
        const numFull = Math.floor(tokens / lbs);
        if (need >= perSegment) return numFull;
        return Math.floor(numFull / perSegment) * need
            + Math.max(0, numFull % perSegment - (perSegment - need));
    }

    function approximateGcd(sizes, lowerBound) {
        let bestD = lowerBound, bestPad = Infinity;
        const hi = Math.max.apply(null, sizes);
        for (let d = lowerBound; d <= hi; d++) {
            let pad = 0;
            for (const s of sizes) pad += cdiv(s, d) * d - s;
            if (pad < bestPad || (pad === bestPad && d > bestD)) { bestPad = pad; bestD = d; }
        }
        return bestD;
    }

    function classifyStandardArchitecture(config) {
        const isDSA = !!(config.kv_lora_rank && config.qk_rope_head_dim && config.index_head_dim && !config.compress_ratios);
        const isMLA = !!(config.kv_lora_rank && config.qk_rope_head_dim && !config.index_head_dim && !config.compress_ratios);
        return { isDSA: isDSA, isMLA: isMLA, isGQA: !!config.head_dim && !isDSA && !isMLA };
    }

    function indexerRowBytes(indexHeadDim, precision, autoBf16) {
        const dim = Number(indexHeadDim) || 0;
        if (precision === 'bf16') return dim * 2;
        if (precision === 'fp8') return dim;
        if (precision === 'int8_scale') return dim + 2;
        if (precision === 'fp8_scale') return dim + Math.floor(dim / 128) * 4;
        if (precision === 'c4') return Math.floor(dim / 2) + Math.floor(dim / 32);
        if (autoBf16) return dim * 2;
        // vLLM CUDA DeepSeek V3.2: uint8/fp8 payload plus one fp32 scale per 128 dims.
        return dim + Math.floor(dim / 128) * 4;
    }

    function computeStandardSpec(config, params) {
        params = params || {};
        const tp = Number(params.tp) || 1;
        const blockSize = Number(params.blockSize) || 64;
        const dtypeSize = Number(params.dtypeSize) || 2;
        const indexerPrecision = params.indexerPrecision || 'auto';
        const isAscend = !!params.isAscend;
        const arch = params.modelArch || classifyStandardArchitecture(config);
        const numLayers = Number(config.num_hidden_layers) || 0;
        const kvHeads = Number(config.num_key_value_heads || config.num_attention_heads) || 1;
        const numAttnHeads = Number(config.num_attention_heads) || 1;
        const hdim = Number(config.head_dim) || (Number(config.hidden_size) || 0) / numAttnHeads;
        const warnings = [];
        let rankShared = false;
        let blockDataSize = 0;
        let blockFormula = '';
        let kvHeadsPerRank = null;
        let indexerBytes = 0;
        let mainLayerBytes = 0;
        let indexerLayers = 0;
        let archLabel = '';
        const loopSwaLayers = Number(config.loop_swa_layers) || 0;
        const loopSwaWindow = Number(config.loop_swa_window) || 128;

        if (arch.isDSA) {
            rankShared = true;
            const kvLora = Number(config.kv_lora_rank) || 0;
            const rope = Number(config.qk_rope_head_dim) || 0;
            const indexHeadDim = Number(config.index_head_dim) || 0;
            const isAscendC8 = isAscend && dtypeSize === 1 && kvLora > 0 && kvLora % 128 === 0;
            if (isAscendC8) {
                // vllm-ascend get_sfa_qsfa_packed_head_dim: int8/fp8 nope + BF16 rope + fp32 scale per 128 nope dims (656 B for 512+64).
                const scaleBytes = Math.floor(kvLora / 128) * 4;
                mainLayerBytes = kvLora + rope * 2 + scaleBytes;
            } else {
                mainLayerBytes = (kvLora + rope) * dtypeSize;
            }
            indexerLayers = Number(config.indexer_full_layers) || numLayers;
            // vLLM-Ascend defaults to unquantized BF16 indexer (scale_dim=0);
            // vLLM CUDA DeepSeek V3.2 defaults to uint8 + fp32 scale (132 B).
            indexerBytes = indexerRowBytes(indexHeadDim, indexerPrecision, isAscend);
            blockDataSize = numLayers * blockSize * mainLayerBytes + indexerLayers * blockSize * indexerBytes;
            const mainExpr = isAscendC8
                ? '(' + String(kvLora) + ' + ' + String(rope) + '×2 + ' + String(Math.floor(kvLora / 128) * 4) + ' [Ascend C8])'
                : '((' + String(kvLora) + ' + ' + String(rope) + ') × ' + String(dtypeSize) + ')';
            blockFormula = String(numLayers) + ' × ' + String(blockSize) + ' × ' + mainExpr + ' + ' + String(indexerLayers) + ' × ' + String(blockSize) + ' × ' + String(indexerBytes) + ' = ' + blockDataSize.toLocaleString() + ' B';
            archLabel = isAscendC8 ? 'DSA (Ascend C8 Packed + Indexer)' : 'DSA (MLA + Lightning Indexer)';
        } else if (arch.isMLA) {
            rankShared = true;
            const kvLora = Number(config.kv_lora_rank) || 0;
            const rope = Number(config.qk_rope_head_dim) || 0;
            mainLayerBytes = (kvLora + rope) * dtypeSize;
            blockDataSize = numLayers * blockSize * mainLayerBytes;
            blockFormula = String(numLayers) + ' × ' + String(blockSize) + ' × (' + String(kvLora) + ' + ' + String(rope) + ') × ' + String(dtypeSize) + ' = ' + blockDataSize.toLocaleString() + ' B';
            archLabel = 'MLA (Multi-head Latent Attention)';
        } else if (config.sparse_attention) {
            rankShared = false;
            kvHeadsPerRank = Math.max(1, Math.floor(kvHeads / tp));
            if (tp > kvHeads) {
                warnings.push('TP=' + String(tp) + ' exceeds total KV heads=' + String(kvHeads) + ': every rank keeps at least one KV head, so the KV heads are replicated across TP ranks.');
            }
            const indexHeadDim = Number(config.index_head_dim) || 0;
            indexerLayers = Number(config.sparse_attention_layers) || 0;
            const indexNHeads = Number(config.index_n_heads) || 1;
            const indexHeadsPerRank = config.index_head_sharded
                ? Math.max(1, Math.floor(indexNHeads / tp))
                : 1;
            indexerBytes = indexerLayers > 0
                ? indexHeadsPerRank * indexerRowBytes(indexHeadDim, indexerPrecision, true)
                : 0;
            const isAscendM3C8 = isAscend && dtypeSize === 1;
            mainLayerBytes = isAscendM3C8
                ? kvHeadsPerRank * (2 * hdim + 4) // AscendMiniMaxM3Int8CacheSpec: INT8 K/V + 1 FP32 K scale per head
                : 2 * kvHeadsPerRank * hdim * dtypeSize;
            blockDataSize = numLayers * blockSize * mainLayerBytes + indexerLayers * blockSize * indexerBytes;
            const msaMainExpr = isAscendM3C8
                ? String(numLayers) + ' × ' + String(blockSize) + ' × max(1, floor(' + String(kvHeads) + '/' + String(tp) + ')=' + String(kvHeadsPerRank) + ') × (2×' + String(hdim) + '+4 [C8])'
                : '2 × ' + String(numLayers) + ' × ' + String(blockSize) + ' × max(1, floor(' + String(kvHeads) + '/' + String(tp) + ')=' + String(kvHeadsPerRank) + ') × ' + String(hdim) + ' × ' + String(dtypeSize);
            blockFormula = msaMainExpr + (indexerLayers > 0 ? ' + ' + String(indexerLayers) + ' × ' + String(blockSize) + ' × ' + (config.index_head_sharded ? 'max(1, floor(' + String(indexNHeads) + '/' + String(tp) + ')=' + String(indexHeadsPerRank) + ') × ' + String(indexerRowBytes(indexHeadDim, indexerPrecision, true)) : String(indexerBytes)) : '') + ' = ' + blockDataSize.toLocaleString() + ' B';
            archLabel = isAscendM3C8 ? 'MSA (Ascend C8 + Sparse Indexer)' : 'MSA (Sparse Attention)';
        } else {
            rankShared = false;
            kvHeadsPerRank = Math.max(1, Math.floor(kvHeads / tp));
            if (tp > kvHeads) {
                warnings.push('TP=' + String(tp) + ' exceeds total KV heads=' + String(kvHeads) + ': every rank keeps at least one KV head, so the KV heads are replicated across TP ranks.');
            }
            mainLayerBytes = 2 * kvHeadsPerRank * hdim * dtypeSize;
            blockDataSize = numLayers * blockSize * mainLayerBytes;
            blockFormula = '2 × ' + String(numLayers) + ' × ' + String(blockSize) + ' × max(1, floor(' + String(kvHeads) + '/' + String(tp) + ')=' + String(kvHeadsPerRank) + ') × ' + String(hdim) + ' × ' + String(dtypeSize) + ' = ' + blockDataSize.toLocaleString() + ' B';
            if (kvHeads === numAttnHeads) archLabel = 'MHA (Multi-Head Attention)';
            else if (kvHeads === 1) archLabel = 'MQA (Multi-Query Attention)';
            else archLabel = 'GQA (Grouped-Query Attention)';
            if (arch.isHybridModel) archLabel = 'Hybrid (standard-tab GQA fallback; use Hybrid tab)';
        }

        return {
            archLabel: archLabel, rankShared: rankShared, blockDataSize: blockDataSize, blockFormula: blockFormula,
            kvHeads: kvHeads, kvHeadsPerRank: kvHeadsPerRank, hdim: hdim,
            mainLayerBytes: mainLayerBytes, indexerBytes: indexerBytes, indexerLayers: indexerLayers,
            indexerPrecision: indexerPrecision, loopSwaLayers: loopSwaLayers, loopSwaWindow: loopSwaWindow,
            dtypeSize: dtypeSize, blockSize: blockSize, warnings: warnings
        };
    }
    function resolveLinearHybridKernel(isMLA, isAscend) {
        // Current vLLM main uses MultipleOf(16)/preferred>=64 for GQA; vLLM-Ascend's
        // attention/MLA kernels declare [128], so the hybrid alignment kernel grows to 128.
        return isMLA ? 128 : (isAscend ? 128 : 16);
    }

    const DSV4_PAGE_TABLES = {
        a2: {
            32: [[32, 32, 2, 8], [4160, 32768]],
            64: [[64, 64, 4, 16], [8320, 65536]],
            128: [[128, 128, 8, 32], [16640, 131072]]
        },
        a5_fp8: {
            32: [[32, 32, 2, 4], [4224, 19456]],
            64: [[64, 64, 4, 8], [8448, 38912]],
            128: [[128, 128, 8, 16], [16896, 77824]]
        },
        a5_bf16: {
            32: [[32, 32, 2, 4], [4224, 32768]],
            64: [[64, 64, 4, 8], [8448, 65536]],
            128: [[128, 128, 8, 16], [16896, 131072]]
        }
    };

    function resolveDSv4DraftLayers(draftSpec) {
        if (draftSpec === 'dspark') return 3;
        if (draftSpec === 'mtp' || draftSpec === true) return 1;
        if (draftSpec === 'off' || draftSpec === false || draftSpec === null || draftSpec === undefined) return 0;
        const n = Number(draftSpec);
        return Number.isFinite(n) && n > 0 ? Math.floor(n) : 0;
    }

    function deriveDSv4Params(config, bs, hardwareId, kvDtype, mtp) {
        const platform = getPlatform(hardwareId);
        const isAscend = platform.isAscend;
        const isA5 = platform.isA5;
        const requestedDtype = kvDtype || 'auto';
        const draftLayers = resolveDSv4DraftLayers(mtp);
        const dtypeSizes = { 'float32': 4, 'float16': 2, 'bfloat16': 2, 'int8': 1 };
        const modelDtype = config.dtype || 'bfloat16';
        const modelDt = dtypeSizes[modelDtype] || 2;
        const ssmDt = 4;
        const headDim = Number(config.head_dim) || 512;
        const indexHeadDim = Number(config.index_head_dim) || 128;
        const windowSize = Number(config.sliding_window) || 128;
        const ratios = config.compress_ratios || [];
        const decoderRatios = ratios.slice(0, -1);
        let numC4a = 0, numC128a = 0, numSwaOnly = 0;
        for (const r of decoderRatios) {
            if (r === 4) numC4a++; else if (r === 128) numC128a++; else numSwaOnly++;
        }
        const numTotalDecoder = decoderRatios.length;
        const numTotalLayers = numTotalDecoder + draftLayers;

        let effectiveDtype, mlaRow, swaRow, indexRow;
        if (!isAscend) {
            // Preserve the CUDA fp8_ds_mla formula used by the existing calculator.
            effectiveDtype = 'fp8_ds_mla';
            mlaRow = 584; swaRow = 584; indexRow = 132;
        } else if (requestedDtype === 'fp8') {
            if (!isA5) throw new Error('vLLM-Ascend A2/A3 does not support fp8 KV for DeepSeek V4; choose auto or int8.');
            effectiveDtype = 'fp8';
            mlaRow = headDim + 96; swaRow = headDim + 96; indexRow = indexHeadDim + 4;
        } else if (requestedDtype === 'int8') {
            if (isA5) throw new Error('Ascend 950 (A5) DeepSeek V4 supports auto/BF16 or fp8; int8 is an A2/A3 path.');
            effectiveDtype = 'int8';
            mlaRow = headDim; swaRow = headDim; indexRow = indexHeadDim + 2;
        } else {
            effectiveDtype = 'bfloat16';
            mlaRow = headDim * modelDt; swaRow = headDim * modelDt;
            indexRow = indexHeadDim + (isA5 ? 4 : 2);
        }

        let pageSpec = null;
        let pageTableKey = null;
        if (isAscend) {
            pageTableKey = isA5 ? (effectiveDtype === 'fp8' ? 'a5_fp8' : 'a5_bf16') : 'a2';
            const table = DSV4_PAGE_TABLES[pageTableKey];
            pageSpec = table && table[bs];
            if (!pageSpec) throw new Error(`Ascend DeepSeek V4 requires block size 32/64/128; got ${bs}.`);
        }

        const bucketBase = Math.min(numC4a, numC128a) || 1;
        const buckets = [numC4a, numC128a, numTotalDecoder, numC4a, numC128a];
        const numLayerTuples = approximateGcd(buckets, bucketBase);
        const hashBlockSize = isAscend ? bs * 4 : 256;

        let hbmBlockDataSize, hbmFormula;
        if (!isAscend) {
            const fp8Alignment = 576;
            const g0Mla = numC4a * roundUp(bs / 4 * mlaRow, fp8Alignment)
                + numC128a * roundUp(bs / 128 * mlaRow, fp8Alignment)
                + numC4a * roundUp(bs / 4 * indexRow, fp8Alignment);
            const swaSubgroups = cdiv(numTotalDecoder, numLayerTuples);
            const swaSub1 = cdiv(numTotalDecoder, swaSubgroups);
            const g1Swa = swaSub1 * roundUp(64 * mlaRow, fp8Alignment);
            const c4AttnCompPerHash = 4 * (4 * headDim) * ssmDt;
            const c4IdxCompPerHash = 4 * headDim * ssmDt;
            const c128CompPerHash = 8 * (2 * headDim) * ssmDt;
            const g3C4comp = numC4a * roundUp(c4AttnCompPerHash, fp8Alignment)
                + numC4a * roundUp(c4IdxCompPerHash, fp8Alignment);
            const g4C128comp = numC128a * roundUp(c128CompPerHash, fp8Alignment);
            hbmBlockDataSize = Math.max(g0Mla, g1Swa, g3C4comp, g4C128comp);
            hbmFormula = `max(G0_MLA=${g0Mla.toLocaleString()}, G1_SWA=${g1Swa.toLocaleString()}, G3_C4comp=${g3C4comp.toLocaleString()}, G4_C128comp=${g4C128comp.toLocaleString()})`;
        } else {
            // vllm-ascend deepseek_v4/cache_config.py: each draft layer (DSpark=3,
            // legacy MTP=1) occupies a full trailing tuple slot.
            const tupleBytes = bs * (mlaRow + indexRow);
            const totalTuples = numLayerTuples + draftLayers;
            const draftTag = draftLayers === 3 ? 'DSpark' : 'MTP';
            hbmBlockDataSize = totalTuples * tupleBytes;
            hbmFormula = `${totalTuples} × ${bs} × (${mlaRow} + ${indexRow})` + (draftLayers > 0 ? ` (incl. +${draftLayers} ${draftTag})` : '');
        }

        const c4StateDim = 4 * headDim;
        const c4CompPerHash = 4 * c4StateDim * ssmDt + 4 * headDim * ssmDt;
        let faRaw, waRaw, faFormula, waFormula, swaPerHash, c128PerBsToken;
        if (!isAscend) {
            const swaPage = 64 * mlaRow;
            const c4IndexerPage = 64 * indexRow;
            const c128MlaPerLayer = 2 * mlaRow;
            faRaw = (swaPage + c4IndexerPage) * numC4a + c128MlaPerLayer * numC128a;
            waRaw = swaPage * 2 * numTotalLayers + c4CompPerHash * numC4a;
            faFormula = `(${swaPage}+${c4IndexerPage})×${numC4a} + ${c128MlaPerLayer}×${numC128a}`;
            waFormula = `${swaPage * 2}×${numTotalLayers} + ${c4CompPerHash}×${numC4a}`;
            swaPerHash = swaPage;
            c128PerBsToken = 0;
        } else {
            c128PerBsToken = mlaRow * 4 / 128;
            swaPerHash = windowSize * swaRow;
            faRaw = bs * ((mlaRow + indexRow) * numC4a + c128PerBsToken * numC128a);
            waRaw = swaPerHash * numTotalLayers + c4CompPerHash * numC4a;
            faFormula = `${bs} × ((${mlaRow} + ${indexRow})×${numC4a} + ${c128PerBsToken}×${numC128a})`;
            waFormula = `${swaPerHash}×${numTotalLayers} + ${c4CompPerHash}×${numC4a}`;
        }
        const faFile = roundUp(faRaw, 4096);
        const waFile = roundUp(waRaw, 4096);

        const c4StateLbs = bs / 16;
        const c128StateLbs = isAscend ? (isA5 ? bs / 8 : bs / 4) : 8;
        const groups = isAscend ? [
            { name: 'G0 C4 MLA', lbs: bs * 4, isFA: true, sw: null },
            { name: 'G1 C128 MLA', lbs: bs * 128, isFA: true, sw: null },
            { name: 'G2 SWA', lbs: bs, isFA: false, sw: windowSize },
            { name: 'G3 SWA+MTP', lbs: bs, isFA: false, sw: windowSize },
            { name: 'G4 C4 comp', lbs: c4StateLbs, isFA: false, sw: 8 },
            { name: 'G5 C128 comp', lbs: c128StateLbs, isFA: false, sw: 128 }
        ] : [
            { name: 'G0 MLA', lbs: bs, isFA: true, sw: null },
            { name: 'G1 SWA', lbs: 64, isFA: false, sw: windowSize },
            { name: 'G2 SWA+MTP', lbs: 64, isFA: false, sw: windowSize },
            { name: 'G3 C4 comp', lbs: 4, isFA: false, sw: 8 },
            { name: 'G4 C128 comp', lbs: 8, isFA: false, sw: 128 }
        ];
        const alignmentTokens = groups.map(g => g.lbs).reduce((a, b) => lcm(a, b));

        return {
            bs: bs, isAscend: isAscend, isA5: isA5, platformId: platform.id, platformLabel: platform.label,
            kvDtype: effectiveDtype, requestedKvDtype: requestedDtype, mtp: draftLayers > 0, draftLayers: draftLayers, modelDtype: modelDtype,
            hashBlockSize: hashBlockSize, headDim: headDim, indexHeadDim: indexHeadDim, windowSize: windowSize,
            numC4a: numC4a, numC128a: numC128a, numSwaOnly: numSwaOnly, numTotalDecoder: numTotalDecoder,
            numTotalLayers: numTotalLayers, numLayerTuples: numLayerTuples,
            rows: { main: mlaRow, swa: swaRow, indexer: indexRow },
            mlaPerToken: mlaRow, indexerPerTokenAscend: indexRow, swaPerHash: swaPerHash,
            c128PerBsToken: c128PerBsToken, c4CompPerHash: c4CompPerHash,
            hbmBlockDataSize: hbmBlockDataSize, hbmFormula: hbmFormula,
            faFile: faFile, waFile: waFile, faFormula: faFormula, waFormula: waFormula,
            pageSpec: pageSpec, pagePads: pageSpec ? pageSpec[1] : null, pageLayout: pageSpec ? pageSpec[0] : null,
            pageTableKey: pageTableKey, alignmentTokens: alignmentTokens, groups: groups
        };
    }

    function deriveDSv41Params(config, hardwareId, kvDtype, tokens, options) {
        const platform = getPlatform(hardwareId);
        const isAscend = platform.isAscend;
        const isA5 = platform.isA5;
        const requested = kvDtype || 'auto';
        const opts = (typeof options === 'number') ? { blockSize: options } : (options || {});
        const blockSize = Number(opts.blockSize) || (isAscend ? 128 : 64);
        const chunkPrefill = Number(opts.chunkPrefill) || 2048;
        const headDim = Number(config.head_dim) || 512;
        const indexHeadDim = Number(config.index_head_dim) || 128;
        const slidingWindow = Number(config.sliding_window) || 128;
        const numLayers = Number(config.num_hidden_layers) || 0;
        const ratios = config.compress_ratios || [];
        const ids = (config.kv_source_layer_ids || []).filter(function(id) { return id >= 0 && id < numLayers; });
        let ratio2Sources = 0, ratio1Sources = 0;
        ids.forEach(function(id) {
            const r = Number(ratios[id]);
            if (r === 2) ratio2Sources++;
            else if (r === 1) ratio1Sources++;
        });
        const t = Math.max(0, Number(tokens) || 0);
        const entries = ratio2Sources * Math.floor(t / 2) + ratio1Sources * t;

        let effectiveDtype, kvEntryBytes, indexerEntryBytes;
        if (!isAscend) {
            effectiveDtype = 'fp4_packed'; kvEntryBytes = 288; indexerEntryBytes = 68;
        } else if (isA5) {
            if (requested === 'int8') throw new Error('Ascend 950 (A5) DeepSeek V4.1 uses packed caches; int8 is an A2/A3 path.');
            effectiveDtype = requested === 'fp8' ? 'fp8_packed' : 'fp4_packed';
            kvEntryBytes = 320; indexerEntryBytes = 68;
        } else if (requested === 'fp8') {
            throw new Error('vLLM-Ascend A2/A3 does not support fp8 KV for DeepSeek V4.1; choose auto or int8.');
        } else if (requested === 'int8') {
            effectiveDtype = 'int8_swa_bf16';
            kvEntryBytes = 544; indexerEntryBytes = 130;
        } else {
            effectiveDtype = 'bfloat16';
            kvEntryBytes = 1024; indexerEntryBytes = 130;
        }
        const logicalBytesPerSequence = entries * (kvEntryBytes + indexerEntryBytes);
        const result = {
            platformId: platform.id, platformLabel: platform.label, isAscend: isAscend, isA5: isA5,
            kvDtype: effectiveDtype, requestedKvDtype: requested, tokens: t,
            entries: entries, kvSourceLayers: ids, ratio2Sources: ratio2Sources, ratio1Sources: ratio1Sources,
            kvEntryBytes: kvEntryBytes, indexerEntryBytes: indexerEntryBytes,
            blockSize: blockSize, logicalBytesPerSequence: logicalBytesPerSequence,
            bytesPerSequence: logicalBytesPerSequence,
            bytesPerToken: t > 0 ? logicalBytesPerSequence / t : (ratio2Sources / 2 + ratio1Sources) * (kvEntryBytes + indexerEntryBytes),
            excludedSwa: true, mtpLayers: Number(config.num_nextn_predict_layers) || 0,
            headDim: headDim, indexHeadDim: indexHeadDim, slidingWindow: slidingWindow,
            isPagePacked: false, hbmOccupancyBytes: logicalBytesPerSequence,
            ucmBlockwiseBytes: logicalBytesPerSequence, ucmChunkwiseBytes: logicalBytesPerSequence
        };
        if (!isAscend) return result;

        // Ascend V4.1 packs all persistent caches into one shared physical pool:
        // - BF16 (A2/A3) and A5 packed: one page slot per KV source, with SWA
        //   and compressor-state pages aliased into the same slot. A5 also
        //   creates a folded indexer view (k_cache_folded) on the ratio-1
        //   candidate-source layer (layer 20).
        // - int8_swa_bf16 (A2/A3): greedy bin-packs all 4 (long_kv, indexer)
        //   pairs into INT8_LONG_KV_SLOTS = 2 slots aliased with SWA/State.
        const swaRow = isA5 ? 544 : 1024; // A5 MXFP8 SWA; A2/A3 BF16 (also for int8_swa_bf16)
        const statePageBytes = 32 * (2 * headDim) * 4; // STATE_RING_ROWS=32, FP32 [kv, score]
        const swaPageBytes = blockSize * swaRow;
        const rawSources = ids.map(function(id) {
            const ratio = Number(ratios[id]) || 1;
            const states = Math.floor(blockSize / ratio);
            const longPageBytes = states * kvEntryBytes;
            const indexPageBytes = states * indexerEntryBytes;
            const foldedIndexPageBytes = (isA5 && ratio === 1) ? (blockSize * indexerEntryBytes) : 0;
            const logicalPageBytes = longPageBytes + indexPageBytes + foldedIndexPageBytes;
            let capacity = Math.max(logicalPageBytes, swaPageBytes);
            if (ratio > 1) capacity = Math.max(capacity, statePageBytes);
            return {
                id: id, label: String(id), ratio: ratio, ratioLabel: String(ratio), states: states,
                longPageBytes: longPageBytes, indexPageBytes: indexPageBytes,
                foldedIndexPageBytes: foldedIndexPageBytes,
                logicalPageBytes: logicalPageBytes,
                statePageBytes: ratio > 1 ? statePageBytes : 0,
                capacityBytes: capacity,
                paddingBytes: Math.max(0, capacity - logicalPageBytes)
            };
        });
        let sources = rawSources;
        if (effectiveDtype === 'int8_swa_bf16') {
            const numSlots = 2; // INT8_LONG_KV_SLOTS = 2 in vllm-ascend cache_config.py
            const bins = [];
            for (let b = 0; b < numSlots; b++) {
                bins.push({ ids: [], ratios: [], longPageBytes: 0, indexPageBytes: 0, foldedIndexPageBytes: 0, logicalPageBytes: 0 });
            }
            const sorted = rawSources.slice().sort(function(a, b) {
                if (b.logicalPageBytes !== a.logicalPageBytes) return b.logicalPageBytes - a.logicalPageBytes;
                return a.id - b.id;
            });
            sorted.forEach(function(src) {
                let targetIdx = 0;
                for (let b = 1; b < bins.length; b++) {
                    if (bins[b].logicalPageBytes < bins[targetIdx].logicalPageBytes) targetIdx = b;
                }
                const bin = bins[targetIdx];
                bin.ids.push(src.id);
                bin.ratios.push(src.ratio);
                bin.longPageBytes += src.longPageBytes;
                bin.indexPageBytes += src.indexPageBytes;
                bin.foldedIndexPageBytes += src.foldedIndexPageBytes;
                bin.logicalPageBytes += src.logicalPageBytes;
            });
            sources = bins.filter(function(bin) { return bin.ids.length > 0; }).map(function(bin, idx) {
                const hasRing = idx < ratio2Sources;
                const slotStateBytes = hasRing ? statePageBytes : 0;
                const capacity = Math.max(bin.logicalPageBytes, swaPageBytes, slotStateBytes);
                return {
                    id: bin.ids[0],
                    label: 'L' + bin.ids.join(' + L'),
                    ratio: bin.ratios[0],
                    ratioLabel: bin.ratios.join('/'),
                    states: 0,
                    longPageBytes: bin.longPageBytes,
                    indexPageBytes: bin.indexPageBytes,
                    foldedIndexPageBytes: bin.foldedIndexPageBytes,
                    logicalPageBytes: bin.logicalPageBytes,
                    statePageBytes: slotStateBytes,
                    capacityBytes: capacity,
                    paddingBytes: Math.max(0, capacity - bin.logicalPageBytes)
                };
            });
        }
        let poolBytesPerBlock = 0;
        let logicalBytesPerBlock = 0;
        sources.forEach(function(src) {
            poolBytesPerBlock += src.capacityBytes;
            logicalBytesPerBlock += src.logicalPageBytes;
        });
        const paddingBytesPerBlock = Math.max(0, poolBytesPerBlock - logicalBytesPerBlock);
        const tailBlocks = numLayers > 0 ? Math.max(Math.ceil(slidingWindow / blockSize), 1) : 0;
        // DeepSeek V4.1 Flash supports SWA replay: WA is rebuilt from the
        // compressed cache on load instead of being persisted, so UCM stores
        // only the FA page. io_direct pads each UCM FA record to 4096 B.
        const faBytesPerBlock = roundUp(poolBytesPerBlock, 4096);
        const hashBlocks = Math.floor(t / blockSize);
        const actualChunk = Math.max(blockSize, Math.floor(chunkPrefill / blockSize) * blockSize);
        const numChunks = t > 0 ? cdiv(t, actualChunk) : 0;
        result.isPagePacked = true;
        result.hashBlocks = hashBlocks;
        result.numChunks = numChunks;
        result.chunkPrefill = chunkPrefill;
        result.alignedChunk = actualChunk;
        result.poolBytesPerBlock = poolBytesPerBlock;
        result.logicalBytesPerBlock = logicalBytesPerBlock;
        result.paddingBytesPerBlock = paddingBytesPerBlock;
        result.paddingRatio = logicalBytesPerBlock > 0 ? poolBytesPerBlock / logicalBytesPerBlock : 1;
        result.faBytesPerBlock = faBytesPerBlock;
        result.swaReplay = true;
        result.waBytesPerBlock = 0;
        result.swaPageBytes = swaPageBytes;
        result.statePageBytes = statePageBytes;
        result.tailBlocks = tailBlocks;
        result.swaLayers = numLayers;
        result.sources = sources;
        result.rawSources = rawSources;
        result.logicalBytesPerSequence = hashBlocks * logicalBytesPerBlock;
        result.hbmOccupancyBytes = hashBlocks * poolBytesPerBlock;
        result.ucmBlockwiseBytes = hashBlocks * faBytesPerBlock;
        result.ucmChunkwiseBytes = hashBlocks * faBytesPerBlock;
        result.bytesPerSequence = result.hbmOccupancyBytes;
        result.bytesPerToken = t > 0 ? result.hbmOccupancyBytes / t : 0;
        return result;
    }

    function deriveLinearHybridParams(config, tp, isAscend, mtp, options) {
        const opts = options || {};
        const kvDtype = opts.kvDtype || 'auto';
        const isA5 = !!opts.isA5;
        const useAscendC8 = !!(isAscend && kvDtype === 'c8');
        const dtypeSizes = { 'float32': 4, 'float16': 2, 'bfloat16': 2, 'int8': 1 };
        const modelDtype = config.dtype || 'bfloat16';
        const modelDtypeSize = dtypeSizes[modelDtype] || 2;
        const ssmDtype = config.mamba_ssm_dtype || modelDtype;
        const ssmDtypeSize = dtypeSizes[ssmDtype] || 4;
        const isMLA = !!config.is_mla;
        const isGLM = !!config.is_glm5next;
        const safeTp = Math.max(1, Number(tp) || 1);

        const numFull = config.num_full_attn_layers;
        const numLinear = config.num_linear_layers;
        const numFullEff = numFull + (mtp ? 1 : 0);
        const groupSize = Math.min(numFullEff, numLinear);

        const linKeyHeads = config.linear_num_key_heads;
        const linValueHeads = config.linear_num_value_heads;
        const linKeyDim = config.linear_key_head_dim;
        const linValueDim = config.linear_value_head_dim;
        const convKernel = config.linear_conv_kernel_dim;
        const numSpec = mtp ? 1 : 0;

        const valueHeadsPerRank = linValueHeads / safeTp;
        const ssmSize = Math.floor(valueHeadsPerRank * linValueDim * linKeyDim * ssmDtypeSize);
        const convDim = linKeyDim * linKeyHeads * 2 + linValueDim * linValueHeads;
        const convDimPerRank = convDim / safeTp;
        const convSize = Math.floor((convKernel - 1 + numSpec) * convDimPerRank * modelDtypeSize);
        const mambaTotal = convSize + ssmSize;

        let attnTokenPerPageToken, faArchLabel, faPerTokenFormula;
        if (isMLA) {
            const kvLora = config.kv_lora_rank;
            const qkRope = config.qk_rope_head_dim;
            if (useAscendC8 && kvLora > 0 && kvLora % 128 === 0) {
                // vllm-ascend get_sfa_qsfa_packed_head_dim: 528 B (GLM-5.3-Flash, rope=0) or 656 B (Kimi-K3, rope=64).
                const scaleBytes = Math.floor(kvLora / 128) * 4;
                attnTokenPerPageToken = kvLora + qkRope * 2 + scaleBytes;
                faArchLabel = 'MLA (Ascend C8 packed, rank-shared)';
                faPerTokenFormula = kvLora + ' + ' + qkRope + '×2 + ' + scaleBytes + ' [C8] = ' + attnTokenPerPageToken + ' B/token';
            } else {
                attnTokenPerPageToken = (kvLora + qkRope) * 1 * modelDtypeSize;
                faArchLabel = 'MLA (latent, rank-shared)';
                faPerTokenFormula = '(' + kvLora + ' + ' + qkRope + ') × 1 × ' + modelDtypeSize + ' = ' + attnTokenPerPageToken + ' B/token';
            }
        } else {
            const headDim = config.head_dim;
            const kvHeadsPerRank = Math.max(1, Math.floor(config.num_key_value_heads / safeTp));
            if (useAscendC8 && config.is_qwen4_exp) {
                if (isA5) {
                    // QSAMXFP8Spec (A5): 2 * kv_heads * (head_dim + head_dim / 32)
                    const slotPerHead = headDim + Math.floor(headDim / 32);
                    attnTokenPerPageToken = 2 * kvHeadsPerRank * slotPerHead;
                    faArchLabel = 'GQA (Ascend A5 MXFP8 C8, head-sharded)';
                    faPerTokenFormula = '2 × max(1, ⌊' + config.num_key_value_heads + '/' + safeTp + '⌋) × (' + headDim + '+' + Math.floor(headDim / 32) + ') [MXFP8 C8] = ' + attnTokenPerPageToken + ' B/token';
                } else {
                    // QSAInt8C8Spec (A2/A3): kv_heads * (2 * head_dim + 4 FP32 K scale)
                    attnTokenPerPageToken = kvHeadsPerRank * (2 * headDim + 4);
                    faArchLabel = 'GQA (Ascend A2/A3 INT8 C8, head-sharded)';
                    faPerTokenFormula = 'max(1, ⌊' + config.num_key_value_heads + '/' + safeTp + '⌋) × (2×' + headDim + '+4 [INT8 C8]) = ' + attnTokenPerPageToken + ' B/token';
                }
            } else {
                attnTokenPerPageToken = 2 * headDim * kvHeadsPerRank * modelDtypeSize;
                faArchLabel = 'GQA (K+V, head-sharded)';
                faPerTokenFormula = '2 × ' + headDim + ' × max(1, ⌊' + config.num_key_value_heads + '/' + safeTp + '⌋) × ' + modelDtypeSize + ' = ' + attnTokenPerPageToken + ' B/token';
            }
        }

        const KERNEL = resolveLinearHybridKernel(isMLA, isAscend);
        const ratio = cdiv(mambaTotal, KERNEL * attnTokenPerPageToken);
        const blockSize = KERNEL * ratio;
        const pageSize = blockSize * attnTokenPerPageToken;
        const blockSizeFormula = KERNEL + ' × ⌈' + mambaTotal.toLocaleString() + ' / (' + KERNEL + ' × ' + attnTokenPerPageToken + ')⌉ = ' + KERNEL + ' × ' + ratio + ' = ' + blockSize;
        const pageSizeFormula = blockSize + ' × ' + attnTokenPerPageToken + ' = ' + pageSize.toLocaleString() + ' B (mamba ' + mambaTotal.toLocaleString() + ' B padded inside)';

        let numTensors, numMambaGroups, blockDataSize, blockDataSizeFormula, archLabel;
        if (isGLM) {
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
            blockDataSizeFormula = mainSlots + ' main × ' + pageSize.toLocaleString() + ' + ' + smallCount + ' small × ' + smallPage.toLocaleString() + ' = ' + blockDataSize.toLocaleString() + ' B';
            archLabel = 'Linear-Attention Hybrid — GLM-5.3-Flash (MLA + KDA + indexer)';
        } else if (config.is_qwen4_exp) {
            // vllm-ascend qwen4_exp/cache_config.py: QSA_MAIN aligns with GDN;
            // QSA_COMPRESSED lives in independent per-FA-layer slots.
            numTensors = groupSize;
            numMambaGroups = cdiv(numLinear, groupSize);
            const compressRatio = config.indexer_compress_ratio || 4;
            const qsaPage = (blockSize / compressRatio) * (config.indexer_kv_heads || 1) * (config.indexer_head_dim || 0) * 2;
            blockDataSize = numTensors * pageSize + numFull * qsaPage;
            blockDataSizeFormula = numTensors + ' main × ' + pageSize.toLocaleString() + ' + ' + numFull + ' QSA × ' + qsaPage.toLocaleString() + ' = ' + blockDataSize.toLocaleString() + ' B';
            archLabel = 'Linear-Attention Hybrid — GQA + QSA (Qwen3.8-Flash-Next / Qwen4)';
            if (mtp) archLabel += ' + MTP';
        } else {
            numTensors = groupSize;
            numMambaGroups = cdiv(numLinear, groupSize);
            blockDataSize = numTensors * pageSize;
            blockDataSizeFormula = numTensors + ' × ' + pageSize.toLocaleString() + ' = ' + blockDataSize.toLocaleString() + ' B';
            archLabel = isMLA
                ? 'Linear-Attention Hybrid — MLA-based (Kimi-K3)'
                : (config.is_qwen4_exp
                    ? 'Linear-Attention Hybrid — GQA + QSA (Qwen3.8-Flash-Next / Qwen4)'
                    : 'Linear-Attention Hybrid — GQA-based');
            if (mtp) archLabel += ' + MTP';
        }

        return {
            isMLA: isMLA, mtp: !!mtp, useAscendC8: useAscendC8, modelDtype: modelDtype, modelDtypeSize: modelDtypeSize,
            ssmDtype: ssmDtype, ssmDtypeSize: ssmDtypeSize,
            numFull: numFull, numLinear: numLinear, numTensors: numTensors, numMambaGroups: numMambaGroups,
            linKeyHeads: linKeyHeads, linValueHeads: linValueHeads, linKeyDim: linKeyDim, linValueDim: linValueDim,
            ssmSize: ssmSize, convSize: convSize, mambaTotal: mambaTotal,
            attnTokenPerPageToken: attnTokenPerPageToken, faArchLabel: faArchLabel, faPerTokenFormula: faPerTokenFormula,
            blockSize: blockSize, pageSize: pageSize, blockDataSize: blockDataSize,
            blockSizeFormula: blockSizeFormula, pageSizeFormula: pageSizeFormula,
            blockDataSizeFormula: blockDataSizeFormula,
            archLabel: archLabel
        };
    }

    return {
        PLATFORMS: PLATFORMS,
        getPlatform: getPlatform,
        formatBytes: formatBytes,
        cdiv: cdiv,
        roundUp: roundUp,
        gcd: gcd,
        lcm: lcm,
        reachableHashCount: reachableHashCount,
        approximateGcd: approximateGcd,
        classifyStandardArchitecture: classifyStandardArchitecture,
        indexerRowBytes: indexerRowBytes,
        computeStandardSpec: computeStandardSpec,
        resolveLinearHybridKernel: resolveLinearHybridKernel,
        deriveLinearHybridParams: deriveLinearHybridParams,
        DSV4_PAGE_TABLES: DSV4_PAGE_TABLES,
        deriveDSv4Params: deriveDSv4Params,
        deriveDSv41Params: deriveDSv41Params
    };
});