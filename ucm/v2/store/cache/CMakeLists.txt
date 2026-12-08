# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

ucm_add_store(cache cache_store.h ::UC::Store::CacheStore)
target_link_libraries(ucm_store_cache PRIVATE ucm_transfer_memory)
