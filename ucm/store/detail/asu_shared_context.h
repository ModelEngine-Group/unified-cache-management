// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#pragma once

#include <cstddef>

#if defined(_WIN32)
#define UCM_ASU_SHARED_EXPORT __declspec(dllexport)
#else
#define UCM_ASU_SHARED_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {
UCM_ASU_SHARED_EXPORT void* UcmAsuSharedCreateContext();
UCM_ASU_SHARED_EXPORT bool UcmAsuSharedCloseContext(void* context, char* error, std::size_t capacity);
UCM_ASU_SHARED_EXPORT void UcmAsuSharedDestroyContext(void* context);
}
