#ifndef NIDS_STUB_H
#define NIDS_STUB_H

/**
 * Test double for librdma.so. The stub implements the NIDS KV C ABI in memory
 * and adds a control surface so tests can inject failures and assert the exact
 * arguments the client produced. It is a separate shared library so the client
 * resolves it through the same dlopen path used in production.
 */

#include <stdint.h>
#include "nids_kv_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NIDS_STUB_MAX_CALLS 64
#define NIDS_STUB_MAX_ENTRIES 512

/* One recorded put/get/exist/delete call. */
typedef struct NidsStubCall {
    int32_t op; /* 0 = put, 1 = get, 2 = exist, 3 = delete, 4 = exist_prefix, 5 = get_integrity */
    uint64_t task_id;
    uint32_t kvnsid;
    uint32_t count;
    uint64_t handles[NIDS_STUB_MAX_ENTRIES];
    uint64_t keys_low[NIDS_STUB_MAX_ENTRIES];
    uint64_t keys_high[NIDS_STUB_MAX_ENTRIES];
    uint64_t mr_offsets[NIDS_STUB_MAX_ENTRIES];
    uint64_t storage_offsets[NIDS_STUB_MAX_ENTRIES];
    uint64_t block_lengths[NIDS_STUB_MAX_ENTRIES];
} NidsStubCall;

/* Clears every counter, injection and recorded call. Registrations are kept. */
void nids_stub_reset(void);
/* Clears registrations as well; use when a test needs fresh mr ids. */
void nids_stub_reset_regions(void);

void nids_stub_set_init_error(int32_t code);
void nids_stub_set_register_error(int32_t code);
void nids_stub_set_submit_error(int32_t code);
void nids_stub_set_wait_error(int32_t code);
void nids_stub_set_exists_error(int32_t code);
void nids_stub_set_delete_error(int32_t code);
/* Rewrites registered_addr by delta to emulate a forbidden address backfill. */
void nids_stub_set_register_backfill(uint64_t delta);
/* Returns BUFFER_TOO_SMALL once, reporting the required entry count. */
void nids_stub_set_buffer_too_small_once(int32_t enabled);
void nids_stub_set_entry_status(uint8_t status);
/* Value reported by nids_kv_check for known tasks (default 1). */
void nids_stub_set_check_completed(uint8_t completed);
void nids_stub_set_check_error(int32_t code);
/* When gate != 0, nids_kv_exist blocks until it is cleared; entered counts calls. */
void nids_stub_set_exist_gate(int32_t gate);
uint32_t nids_stub_exist_entered(void);
/* When gate != 0, put_batch/get_batch block inside the library after recording. */
void nids_stub_set_submit_gate(int32_t gate);
uint32_t nids_stub_submit_entered(void);
uint32_t nids_stub_wait_calls(void);
void nids_stub_set_abi_version(uint32_t version);
void nids_stub_set_exists_bitmap(const uint8_t* values, uint32_t count);
void nids_stub_set_deleted_bitmap(const uint8_t* values, uint32_t count);
/* nids_kv_exist_prefix shares the exist control surface: it reports the leading
 * run of ones of the exists bitmap as the hit count, and honors the same error
 * injection and gate. */

uint32_t nids_stub_abi_version(void);
uint32_t nids_stub_init_calls(void);
uint32_t nids_stub_destroy_calls(void);
uint32_t nids_stub_register_calls(void);
int32_t nids_stub_last_init_device_id(void);
const char* nids_stub_last_main_config(void);
const char* nids_stub_last_endpoint_config(void);
const char* nids_stub_last_agent_config(void);
uint32_t nids_stub_region_count(void);
uint64_t nids_stub_region_addr(uint32_t index);
uint64_t nids_stub_region_size(uint32_t index);
uint32_t nids_stub_region_type(uint32_t index);
uint32_t nids_stub_call_count(void);
const NidsStubCall* nids_stub_call(uint32_t index);
uint32_t nids_stub_check_calls(void);
/* Number of tasks still submitted but not waited. */
uint32_t nids_stub_pending_tasks(void);

#ifdef __cplusplus
}
#endif

#endif /* NIDS_STUB_H */
