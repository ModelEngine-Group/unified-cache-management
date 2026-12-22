/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#pragma once

#include <memory>
#include <string>
#include <utility>
#include "proxy_interface.h"
#include "proxy_pipeline.h"
#include "status/status.h"
#include "type/dict.h"

namespace UC::Proxy {

/**
 * @brief Assembles the configured Store pipeline and exposes its two
 *        planes.
 *
 * Callers touch the pipeline head only, through the returned views;
 * the layers below are the head Store's own concern.
 */
class Assembler {
public:
    /**
     * @brief Creates the configured pipeline.
     *
     * @param config Connector configuration: "store_pipeline" names the
     *               layers ("'|'-separated, head first", e.g.
     *               "Cache|Posix"); every other key is handed, as part
     *               of one and the same merged dict, to every layer's
     *               Setup -- each Store picks the keys it knows and
     *               ignores the rest.
     * @param runtime Process facts (llm_role, worker_number,
     *                worker_index, device_id, block_size, unique_id,
     *                ...); they are merged over the configuration and
     *                win on a key collision.
     * @return The assembler; a non-Ok status carries the failing layer
     *         and its reason.
     */
    static Expected<std::unique_ptr<Assembler>> Create(const Dict& config, const Dict& runtime = {})
    {
        std::string spec;
        config.Get("store_pipeline", spec, Dict::NonEmpty);
        if (Status st = config.Result(); st.Failure()) { return st; }

        Dict merged = config;
        merged.Merge(runtime);

        auto pipeline = Pipeline::Create(spec, merged);
        if (!pipeline) { return pipeline.Error(); }

        std::unique_ptr<Assembler> assembler{new Assembler()};
        assembler->pipeline_ = std::move(pipeline.Value());
        assembler->scheduler_ = std::make_unique<ProxyScheduler>(assembler->pipeline_->Head());
        assembler->worker_ = std::make_unique<ProxyWorker>(assembler->pipeline_->Head());
        return assembler;
    }

    /** The metadata-plane view of the pipeline head. */
    Scheduler* GetScheduler() { return scheduler_.get(); }

    /** The data-plane view of the pipeline head. */
    Worker* GetWorker() { return worker_.get(); }

private:
    Assembler() = default;

    // Declared first so it dies last: the views hold the head Store raw
    // pointer and must go before the pipeline.
    std::unique_ptr<Pipeline> pipeline_;
    std::unique_ptr<ProxyScheduler> scheduler_;
    std::unique_ptr<ProxyWorker> worker_;
};

}  // namespace UC::Proxy
