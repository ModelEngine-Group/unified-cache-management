// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT

#define KVCLIENT_AIV_DEVICE
#include "acl/acl_rt.h"
#include "kernel_operator.h"
#include "sender.h"

namespace kvclient {
namespace {

__aicore__ inline void SyncCache()
{
    AscendC::GlobalTensor<uint8_t> all;
    AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(all);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
}

}  // namespace

__aicore__ inline void AivSender::Run(__gm__ AivRing* rings, std::size_t count,
                                      const DeviceResources& resources)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, sizeof(RingPosition));
    auto wide = scratch.Get<uint64_t>();
    auto word = scratch.Get<uint32_t>();
    aiv_roce::InDieIo io{wide, word, 0};
    // Successive launches need not occupy the same physical core.
    SyncCache();
    aiv_roce::RunCore(rings, static_cast<uint32_t>(count), resources.qpTable, io);
    SyncCache();
}

extern "C" __global__ __aicore__ void KvclientAivSend(GM_ADDR base, uint64_t table,
                                                      uint32_t workers)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t core = static_cast<uint32_t>(AscendC::GetBlockIdx());
    auto* rings = reinterpret_cast<__gm__ AivRing*>(base);
    AivSender sender;
    const DeviceResources resources{table, workers, static_cast<uint32_t>(AscendC::GetBlockNum())};
    sender.Run(rings + core * workers, workers, resources);
}

bool aiv_roce::Launch(void* stream, AivRing* rings, const DeviceResources& resources) noexcept
{
    KvclientAivSend<<<resources.cores, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(rings), resources.qpTable, resources.workersPerCore);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS;
}
}  // namespace kvclient
