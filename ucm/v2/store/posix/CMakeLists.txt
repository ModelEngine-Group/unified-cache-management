# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

ucm_add_store(posix posix_store.h ::UC::Store::PosixStore)
target_link_libraries(ucm_store_posix PRIVATE ucm_transfer_file)
