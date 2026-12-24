/**
 * MIT License
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
// nanosleep needs the POSIX declarations when the stub is built with -std=c11.
#define _POSIX_C_SOURCE 200809L

#include "nids_stub.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define STUB_MAX_REGIONS 32
#define STUB_MAX_TASKS 64
#define STUB_CONFIG_TEXT_MAX 512

typedef struct StubRegion {
    uint64_t addr;
    uint64_t size;
    uint32_t type;
} StubRegion;

typedef struct StubTask {
    uint64_t task_id;
    uint32_t count;
    int used;
} StubTask;

static StubRegion g_regions[STUB_MAX_REGIONS];
static uint32_t g_region_count;
static StubTask g_tasks[STUB_MAX_TASKS];
static NidsStubCall g_calls[NIDS_STUB_MAX_CALLS];
static uint32_t g_call_count;

static int32_t g_init_error;
static int32_t g_register_error;
static int32_t g_submit_error;
static int32_t g_wait_error;
static int32_t g_exists_error;
static int32_t g_delete_error;
static uint64_t g_backfill_delta;
static int32_t g_buffer_too_small_once;
static uint8_t g_entry_status;
static uint8_t g_check_completed = 1;
static int32_t g_check_error;
static uint32_t g_check_calls;
// Blocks nids_kv_exist until released, so tests can hold a control call in flight.
static int32_t g_exist_gate;
static uint32_t g_exist_entered;
// Blocks put_batch/get_batch inside the library, so a Wait can time out while the
// submission call is in flight (the window where a task would otherwise be orphaned).
static volatile int32_t g_submit_gate;
static uint32_t g_submit_entered;
static uint32_t g_wait_calls;
static uint32_t g_abi_version = NID_KV_ABI_VERSION;

static uint32_t g_init_calls;
static uint32_t g_destroy_calls;
static uint32_t g_register_calls;
static int32_t g_last_device_id = -1000;
static char g_main_config[STUB_CONFIG_TEXT_MAX];
static char g_endpoint_config[STUB_CONFIG_TEXT_MAX];
static char g_agent_config[STUB_CONFIG_TEXT_MAX];

static uint8_t g_exists_map[NIDS_STUB_MAX_ENTRIES];
static uint32_t g_exists_len;
static uint8_t g_deleted_map[NIDS_STUB_MAX_ENTRIES];
static uint32_t g_deleted_len;

static void copy_text(char* target, size_t capacity, const char* source)
{
    if (source == NULL) {
        target[0] = '\0';
        return;
    }
    (void)snprintf(target, capacity, "%s", source);
}

static void clear_tasks(void)
{
    uint32_t index;
    for (index = 0; index < STUB_MAX_TASKS; ++index) { g_tasks[index].used = 0; }
}

static int find_task(uint64_t task_id)
{
    uint32_t index;
    for (index = 0; index < STUB_MAX_TASKS; ++index) {
        if (g_tasks[index].used != 0 && g_tasks[index].task_id == task_id) { return (int)index; }
    }
    return -1;
}

static int reserve_task(uint64_t task_id, uint32_t count)
{
    uint32_t index;
    for (index = 0; index < STUB_MAX_TASKS; ++index) {
        if (g_tasks[index].used == 0) {
            g_tasks[index].used = 1;
            g_tasks[index].task_id = task_id;
            g_tasks[index].count = count;
            return 0;
        }
    }
    return -1;
}

static int32_t record_call(int32_t op, uint64_t task_id, uint32_t kvnsid, const uint64_t* handles,
                           const NidsKvBlockKey* keys, const uint64_t* mr_offsets,
                           const uint64_t* storage_offsets, const uint64_t* block_lengths,
                           uint32_t count)
{
    NidsStubCall* call;
    uint32_t index;
    if (count > NIDS_STUB_MAX_ENTRIES) { return NIDS_KV_ERR_INVALID_PARAM; }
    if (g_call_count >= NIDS_STUB_MAX_CALLS) { return NIDS_KV_ERR_INTERNAL; }
    call = &g_calls[g_call_count];
    memset(call, 0, sizeof(*call));
    call->op = op;
    call->task_id = task_id;
    call->kvnsid = kvnsid;
    call->count = count;
    for (index = 0; index < count; ++index) {
        if (handles != NULL) { call->handles[index] = handles[index]; }
        if (keys != NULL) {
            call->keys_low[index] = keys[index].key_low;
            call->keys_high[index] = keys[index].key_high;
        }
        if (mr_offsets != NULL) { call->mr_offsets[index] = mr_offsets[index]; }
        if (storage_offsets != NULL) { call->storage_offsets[index] = storage_offsets[index]; }
        if (block_lengths != NULL) { call->block_lengths[index] = block_lengths[index]; }
    }
    g_call_count++;
    return NIDS_KV_SUCCESS;
}

void nids_stub_reset(void)
{
    g_init_error = 0;
    g_register_error = 0;
    g_submit_error = 0;
    g_wait_error = 0;
    g_exists_error = 0;
    g_delete_error = 0;
    g_backfill_delta = 0;
    g_buffer_too_small_once = 0;
    g_entry_status = 0;
    g_check_completed = 1;
    g_check_error = 0;
    g_check_calls = 0;
    g_exist_gate = 0;
    g_exist_entered = 0;
    g_submit_gate = 0;
    g_submit_entered = 0;
    g_wait_calls = 0;
    g_abi_version = NID_KV_ABI_VERSION;
    g_init_calls = 0;
    g_destroy_calls = 0;
    g_register_calls = 0;
    g_last_device_id = -1000;
    g_main_config[0] = '\0';
    g_endpoint_config[0] = '\0';
    g_agent_config[0] = '\0';
    g_exists_len = 0;
    g_deleted_len = 0;
    g_call_count = 0;
    memset(g_exists_map, 0, sizeof(g_exists_map));
    memset(g_deleted_map, 0, sizeof(g_deleted_map));
    memset(g_calls, 0, sizeof(g_calls));
    clear_tasks();
}

void nids_stub_reset_regions(void) { g_region_count = 0; }

void nids_stub_set_init_error(int32_t code) { g_init_error = code; }
void nids_stub_set_register_error(int32_t code) { g_register_error = code; }
void nids_stub_set_submit_error(int32_t code) { g_submit_error = code; }
void nids_stub_set_wait_error(int32_t code) { g_wait_error = code; }
void nids_stub_set_exists_error(int32_t code) { g_exists_error = code; }
void nids_stub_set_delete_error(int32_t code) { g_delete_error = code; }
void nids_stub_set_register_backfill(uint64_t delta) { g_backfill_delta = delta; }
void nids_stub_set_buffer_too_small_once(int32_t enabled) { g_buffer_too_small_once = enabled; }
void nids_stub_set_entry_status(uint8_t status) { g_entry_status = status; }
void nids_stub_set_check_completed(uint8_t completed) { g_check_completed = completed; }
void nids_stub_set_check_error(int32_t code) { g_check_error = code; }
void nids_stub_set_exist_gate(int32_t gate) { g_exist_gate = gate; }
uint32_t nids_stub_exist_entered(void) { return g_exist_entered; }
void nids_stub_set_submit_gate(int32_t gate) { g_submit_gate = gate; }
uint32_t nids_stub_submit_entered(void) { return g_submit_entered; }
uint32_t nids_stub_wait_calls(void) { return g_wait_calls; }
void nids_stub_set_abi_version(uint32_t version) { g_abi_version = version; }

void nids_stub_set_exists_bitmap(const uint8_t* values, uint32_t count)
{
    if (values == NULL || count > NIDS_STUB_MAX_ENTRIES) {
        g_exists_len = 0;
        return;
    }
    memcpy(g_exists_map, values, count);
    g_exists_len = count;
}

void nids_stub_set_deleted_bitmap(const uint8_t* values, uint32_t count)
{
    if (values == NULL || count > NIDS_STUB_MAX_ENTRIES) {
        g_deleted_len = 0;
        return;
    }
    memcpy(g_deleted_map, values, count);
    g_deleted_len = count;
}

uint32_t nids_stub_abi_version(void) { return g_abi_version; }
uint32_t nids_stub_init_calls(void) { return g_init_calls; }
uint32_t nids_stub_destroy_calls(void) { return g_destroy_calls; }
uint32_t nids_stub_register_calls(void) { return g_register_calls; }
int32_t nids_stub_last_init_device_id(void) { return g_last_device_id; }
const char* nids_stub_last_main_config(void) { return g_main_config; }
const char* nids_stub_last_endpoint_config(void) { return g_endpoint_config; }
const char* nids_stub_last_agent_config(void) { return g_agent_config; }
uint32_t nids_stub_region_count(void) { return g_region_count; }

uint64_t nids_stub_region_addr(uint32_t index)
{
    if (index >= g_region_count) { return 0; }
    return g_regions[index].addr;
}

uint64_t nids_stub_region_size(uint32_t index)
{
    if (index >= g_region_count) { return 0; }
    return g_regions[index].size;
}

uint32_t nids_stub_region_type(uint32_t index)
{
    if (index >= g_region_count) { return 0; }
    return g_regions[index].type;
}

uint32_t nids_stub_call_count(void) { return g_call_count; }
uint32_t nids_stub_check_calls(void) { return g_check_calls; }

const NidsStubCall* nids_stub_call(uint32_t index)
{
    if (index >= g_call_count) { return NULL; }
    return &g_calls[index];
}

uint32_t nids_stub_pending_tasks(void)
{
    uint32_t index;
    uint32_t pending = 0;
    for (index = 0; index < STUB_MAX_TASKS; ++index) {
        if (g_tasks[index].used != 0) { ++pending; }
    }
    return pending;
}

/* ---- NIDS KV C ABI ---- */

uint32_t nids_kv_abi_version(void) { return g_abi_version; }

const char* nids_kv_error_string(int32_t err)
{
    switch (err) {
        case NIDS_KV_SUCCESS: return "success";
        case NIDS_KV_ERR_INVALID_PARAM: return "invalid parameter";
        case NIDS_KV_ERR_NOT_INITIALIZED: return "not initialized";
        case NIDS_KV_ERR_STRIPE_FULL: return "stripe full";
        case NIDS_KV_ERR_MEMCPY_FAILED: return "memcpy failed";
        case NIDS_KV_ERR_INTERNAL: return "internal error";
        case NIDS_KV_ERR_TASK_NOT_FOUND: return "task not found";
        case NIDS_KV_ERR_WAIT_TIMEOUT: return "wait timeout";
        case NIDS_KV_ERR_FLOW_CONTROL_TIMEOUT: return "flow control timeout";
        case NIDS_KV_ERR_PARTIAL_FAILURE: return "partial failure";
        case NIDS_KV_ERR_RETRY_EXHAUSTED: return "retry exhausted";
        case NIDS_KV_ERR_TASK_IN_USE: return "task in use";
        case NIDS_KV_ERR_FLOW_CONTROL_LIMIT_EXCEEDED: return "flow control limit exceeded";
        case NIDS_KV_ERR_BUFFER_TOO_SMALL: return "buffer too small";
        default: return "unknown error";
    }
}

int32_t nids_kv_init(const NidsKvInitConfig* config)
{
    if (config == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }
    if (config->struct_size != (uint32_t)sizeof(NidsKvInitConfig)) {
        return NIDS_KV_ERR_INVALID_PARAM;
    }
    if (config->version != NID_KV_ABI_VERSION) { return NIDS_KV_ERR_INVALID_PARAM; }
    if (config->main_config_path == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }

    g_last_device_id = config->device_id;
    copy_text(g_main_config, sizeof(g_main_config), config->main_config_path);
    copy_text(g_endpoint_config, sizeof(g_endpoint_config), config->endpoint_config_path);
    copy_text(g_agent_config, sizeof(g_agent_config), config->agent_config_path);
    if (g_init_error != 0) { return g_init_error; }
    ++g_init_calls;
    return NIDS_KV_SUCCESS;
}

int32_t nids_kv_register_regions(const NidsKvRegion* regions, uint32_t count,
                                 NidsKvRegisteredRegion* out, uint32_t out_capacity,
                                 uint32_t* out_count)
{
    uint32_t index;
    ++g_register_calls;
    if (out_count == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }
    if (count == 0) {
        *out_count = 0;
        return NIDS_KV_SUCCESS;
    }
    if (regions == NULL || out == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }
    if (out_capacity < count) {
        *out_count = count;
        return NIDS_KV_ERR_BUFFER_TOO_SMALL;
    }
    if (g_register_error != 0) { return g_register_error; }
    if (g_region_count + count > STUB_MAX_REGIONS) { return NIDS_KV_ERR_INTERNAL; }

    for (index = 0; index < count; ++index) {
        StubRegion* region;
        if (regions[index].memory_type != NID_KV_MEM_DEVICE) { return NIDS_KV_ERR_INVALID_PARAM; }
        region = &g_regions[g_region_count + index];
        region->addr = regions[index].addr;
        region->size = regions[index].size;
        region->type = regions[index].memory_type;
        out[index].handle = (uint64_t)(g_region_count + index) + 1u;
        out[index].registered_addr = regions[index].addr + g_backfill_delta;
        out[index].size = regions[index].size;
        out[index].token_id = 0;
        out[index].reserved = 0;
    }
    g_region_count += count;
    *out_count = count;
    return NIDS_KV_SUCCESS;
}

int32_t nids_kv_put_batch(uint64_t task_id, uint32_t kvnsid, const uint64_t* handles,
                          const NidsKvBlockKey* keys, const uint64_t* mr_offsets,
                          const uint64_t* storage_offsets, const uint64_t* block_lengths,
                          uint32_t count)
{
    int32_t status;
    if (handles == NULL || keys == NULL || mr_offsets == NULL || storage_offsets == NULL ||
        block_lengths == NULL) {
        return NIDS_KV_ERR_INVALID_PARAM;
    }
    if (g_submit_error != 0) { return g_submit_error; }
    status = record_call(0, task_id, kvnsid, handles, keys, mr_offsets, storage_offsets,
                         block_lengths, count);
    if (status != NIDS_KV_SUCCESS) { return status; }
    ++g_submit_entered;
    while (g_submit_gate != 0) {
        const struct timespec pause = {0, 1000000L};
        nanosleep(&pause, NULL);
    }
    if (reserve_task(task_id, count) != 0) { return NIDS_KV_ERR_INTERNAL; }
    return NIDS_KV_SUCCESS;
}

int32_t nids_kv_get_batch(uint64_t task_id, uint32_t kvnsid, const uint64_t* handles,
                          const NidsKvBlockKey* keys, const uint64_t* mr_offsets,
                          const uint64_t* storage_offsets, const uint64_t* block_lengths,
                          uint32_t count)
{
    int32_t status;
    if (handles == NULL || keys == NULL || mr_offsets == NULL || storage_offsets == NULL ||
        block_lengths == NULL) {
        return NIDS_KV_ERR_INVALID_PARAM;
    }
    if (g_submit_error != 0) { return g_submit_error; }
    status = record_call(1, task_id, kvnsid, handles, keys, mr_offsets, storage_offsets,
                         block_lengths, count);
    if (status != NIDS_KV_SUCCESS) { return status; }
    ++g_submit_entered;
    while (g_submit_gate != 0) {
        const struct timespec pause = {0, 1000000L};
        nanosleep(&pause, NULL);
    }
    if (reserve_task(task_id, count) != 0) { return NIDS_KV_ERR_INTERNAL; }
    return NIDS_KV_SUCCESS;
}

/* Strong-consistency get: identical to nids_kv_get_batch except it records op=5 so
 * tests can assert the client selected the integrity ABI. Shares the same failure
 * injection surface (submit_error, submit_gate, entry_status). */
#ifndef NIDS_STUB_WITHOUT_INTEGRITY
int32_t nids_kv_get_batch_integrity(uint64_t task_id, uint32_t kvnsid, const uint64_t* handles,
                                    const NidsKvBlockKey* keys, const uint64_t* mr_offsets,
                                    const uint64_t* storage_offsets, const uint64_t* block_lengths,
                                    uint32_t count)
{
    int32_t status;
    if (handles == NULL || keys == NULL || mr_offsets == NULL || storage_offsets == NULL ||
        block_lengths == NULL) {
        return NIDS_KV_ERR_INVALID_PARAM;
    }
    if (g_submit_error != 0) { return g_submit_error; }
    status = record_call(5, task_id, kvnsid, handles, keys, mr_offsets, storage_offsets,
                         block_lengths, count);
    if (status != NIDS_KV_SUCCESS) { return status; }
    ++g_submit_entered;
    while (g_submit_gate != 0) {
        const struct timespec pause = {0, 1000000L};
        nanosleep(&pause, NULL);
    }
    if (reserve_task(task_id, count) != 0) { return NIDS_KV_ERR_INTERNAL; }
    return NIDS_KV_SUCCESS;
}
#endif /* NIDS_STUB_WITHOUT_INTEGRITY */

/* Non-blocking, non-consuming probe. Unknown task ids count as completed. */
#ifndef NIDS_STUB_WITHOUT_CHECK
int32_t nids_kv_check(uint64_t task_id, uint8_t* out_completed)
{
    if (out_completed == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }
    ++g_check_calls;
    if (g_check_error != 0) { return g_check_error; }
    *out_completed = find_task(task_id) < 0 ? 1 : g_check_completed;
    return NIDS_KV_SUCCESS;
}
#endif /* NIDS_STUB_WITHOUT_CHECK */

int32_t nids_kv_wait(uint64_t task_id, uint32_t wait_mode, uint8_t* out_entry_status,
                     uint32_t inout_capacity, uint32_t* out_entry_count)
{
    int index;
    uint32_t position;
    uint32_t count;
    (void)wait_mode;
    if (out_entry_count == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }
    ++g_wait_calls;
    index = find_task(task_id);
    if (index < 0) { return NIDS_KV_ERR_TASK_NOT_FOUND; }
    count = g_tasks[index].count;
    if (g_wait_error != 0) {
        g_tasks[index].used = 0;
        return g_wait_error;
    }
    if (g_buffer_too_small_once != 0) {
        g_buffer_too_small_once = 0;
        *out_entry_count = count + 1;
        return NIDS_KV_ERR_BUFFER_TOO_SMALL;
    }
    if (inout_capacity < count) {
        *out_entry_count = count;
        return NIDS_KV_ERR_BUFFER_TOO_SMALL;
    }
    if (out_entry_status == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }
    for (position = 0; position < count; ++position) {
        out_entry_status[position] = g_entry_status;
    }
    *out_entry_count = count;
    g_tasks[index].used = 0;
    return NIDS_KV_SUCCESS;
}

int32_t nids_kv_exist(uint32_t kvnsid, const NidsKvBlockKey* keys, uint32_t count,
                      uint8_t* out_exists)
{
    uint32_t index;
    if (keys == NULL || out_exists == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }
    if (g_exists_error != 0) { return g_exists_error; }

    /* Optional gate: hold the call here so a test can prove other work proceeds. */
    ++g_exist_entered;
    while (g_exist_gate != 0) {
        const struct timespec pause = {0, 1000000L};
        nanosleep(&pause, NULL);
    }

    if (record_call(2, 0, kvnsid, NULL, keys, NULL, NULL, NULL, count) != NIDS_KV_SUCCESS) {
        return NIDS_KV_ERR_INTERNAL;
    }
    for (index = 0; index < count; ++index) {
        out_exists[index] = index < g_exists_len ? g_exists_map[index] : 1;
    }
    return NIDS_KV_SUCCESS;
}

int32_t nids_kv_exist_prefix(uint32_t kvnsid, const NidsKvBlockKey* keys, uint32_t count,
                             uint64_t* out_exists)
{
    uint32_t prefix = 0;
    if (keys == NULL || out_exists == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }
    if (g_exists_error != 0) { return g_exists_error; }

    /* Same gate as exist: prefix is also a synchronous control call. */
    ++g_exist_entered;
    while (g_exist_gate != 0) {
        const struct timespec pause = {0, 1000000L};
        nanosleep(&pause, NULL);
    }

    if (record_call(4, 0, kvnsid, NULL, keys, NULL, NULL, NULL, count) != NIDS_KV_SUCCESS) {
        return NIDS_KV_ERR_INTERNAL;
    }
    while (prefix < count) {
        const uint8_t value = prefix < g_exists_len ? g_exists_map[prefix] : 1;
        if (value == 0) { break; }
        ++prefix;
    }
    *out_exists = prefix;
    return NIDS_KV_SUCCESS;
}

int32_t nids_kv_delete(uint32_t kvnsid, const NidsKvBlockKey* keys, uint32_t count,
                       uint8_t* out_deleted, uint32_t* out_deleted_count)
{
    uint32_t index;
    uint32_t deleted = 0;
    if (keys == NULL || out_deleted == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }
    if (g_delete_error != 0) { return g_delete_error; }
    if (record_call(3, 0, kvnsid, NULL, keys, NULL, NULL, NULL, count) != NIDS_KV_SUCCESS) {
        return NIDS_KV_ERR_INTERNAL;
    }
    for (index = 0; index < count; ++index) {
        const uint8_t value = index < g_deleted_len ? g_deleted_map[index] : 1;
        out_deleted[index] = value;
        if (value != 0) { ++deleted; }
    }
    if (out_deleted_count != NULL) { *out_deleted_count = deleted; }
    return NIDS_KV_SUCCESS;
}

int32_t nids_kv_get_cache_addrs(uint64_t* out_addrs, uint32_t capacity, uint32_t* out_count)
{
    uint32_t index;
    if (out_count == NULL) { return NIDS_KV_ERR_INVALID_PARAM; }
    if (capacity < g_region_count) {
        *out_count = g_region_count;
        return NIDS_KV_ERR_BUFFER_TOO_SMALL;
    }
    if (out_addrs == NULL && g_region_count != 0) { return NIDS_KV_ERR_INVALID_PARAM; }
    for (index = 0; index < g_region_count; ++index) { out_addrs[index] = g_regions[index].addr; }
    *out_count = g_region_count;
    return NIDS_KV_SUCCESS;
}

int32_t nids_kv_destroy(void)
{
    ++g_destroy_calls;
    clear_tasks();
    return NIDS_KV_SUCCESS;
}

uint32_t nids_kv_qp_count(void) { return 4; }
