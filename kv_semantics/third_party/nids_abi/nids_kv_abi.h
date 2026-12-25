#ifndef NIDS_KV_ABI_H
#define NIDS_KV_ABI_H

/**
 * Stable POD-only C ABI exported by librdma.so for external consumers that load
 * the library with dlopen/dlsym (for example unified-cache-management's
 * KvClientNidsImpl).
 * 
 * Lifecycle:
 *  nids_kv_init()                  -> initialize device/flag buffers and connections
 *  nids_kv_register_regions()      -> register cache MRs only (may be called more 
 *                                     than once; regions are appended)
 *  nids_kv_put_batch()/get_batch() -> submit IO, returns a task id
 *  nids_kv_get_batch_integrity()   -> strong-consistency read, validates value blocks
 *  nids_kv_check()                 -> non-blocking completion probe (non-consuming)
 *  nids_kv_wait()                  -> blocking wait for one task
 *  nids_kv_exist()/delete()        -> synchronous control operations
 *  nids_kv_destroy()               -> release resources and shutdown
 * 
 * All functions return 0 on success or a negative NIDS_KV_ERR_* value. The
 * numeric values are indental to the C++ AIV_* codes, so nids_kv_error_string
 * can decode both SDK and server errors.
 */

#include <stdint.h>

#include "rdma_export.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NID_KV_ABI_VERSION 1u

#define NIDS_KV_SUCCESS 0
#define NIDS_KV_ERR_INVALID_PARAM (-1)
#define NIDS_KV_ERR_NOT_INITIALIZED (-2)
#define NIDS_KV_ERR_STRIPE_FULL (-3)
#define NIDS_KV_ERR_MEMCPY_FAILED (-4)
#define NIDS_KV_ERR_INTERNAL (-5)
#define NIDS_KV_ERR_TASK_NOT_FOUND (-6)
#define NIDS_KV_ERR_WAIT_TIMEOUT (-7)
#define NIDS_KV_ERR_FLOW_CONTROL_TIMEOUT (-8)
#define NIDS_KV_ERR_PARTIAL_FAILURE (-9)
#define NIDS_KV_ERR_RETRY_EXHAUSTED (-10)
#define NIDS_KV_ERR_TASK_IN_USE (-11)
#define NIDS_KV_ERR_FLOW_CONTROL_LIMIT_EXCEEDED (-12)
#define NIDS_KV_ERR_BUFFER_TOO_SMALL (-13)

#define NID_KV_WAIT_BLOCK 0u
#define NID_KV_WAIT_NONBLOCK 1u

/* kv::MemoryType::DEVICE. Only HBM regions are accepted by this API */
#define NID_KV_MEM_DEVICE 2u

typedef struct NidsKvInitConfig {
    uint32_t struct_size;               /* sizeof(NidsKvInitConfig) */
    uint32_t version;                   /* NID_KV_ABI_VERSION */
    const char* main_config_path;       /* path to the main config file, required */
    const char* endpoint_config_path;   /* path to the endpoint config file, NULL -> derive from main path */
    const char* agent_config_path;      /* path to the agent config file, NULL -> agent disabled */
    int32_t device_id;                  /* -1 -> aclrtGetDevice; >=0 -> aclrtSetDevice */
    uint32_t reserved[4];
} NidsKvInitConfig;

typedef struct NidsKvRegion {
    uint64_t addr;
    uint64_t size;
    uint32_t memory_type;               /* NID_KV_MEM_DEVICE */
    uint32_t device_id;
    int32_t numa_node;
    uint32_t reserved;
} NidsKvRegion;

typedef struct NidsKvRegisteredRegion {
    uint64_t handle;                    /* mr_id + 1, never 0 */
    uint64_t registered_addr;           /* must equal the input addr; backfill is rejected */
    uint64_t size;                      
    uint32_t token_id;                  /* reserved, currently 0 */
    uint32_t reserved;
} NidsKvRegisteredRegion;

typedef struct NidsKvBlockKey {
    uint64_t key_low;
    uint64_t key_high;
} NidsKvBlockKey;

RDMA_API uint32_t nids_kv_abi_version(void);
RDMA_API const char* nids_kv_error_string(int32_t err);

/* Initializes device/flag buffers, connections, and routing. Does NOT register
 * cache MRs; call nids_kv_register_regions afterwards. */
RDMA_API int32_t nids_kv_init(const NidsKvInitConfig* config);

/* Registers cache MRs only. May be called multiple timesl new regions are
 * appended after existing mr ids. The caller's addr is used as is: the library
 * never reallocates HBM and rejects any RA address backfill. On failure the
 * regions registered by this call are rolled back and the context stays usable.
 * On success the out_count == count and out[i].handle is the handle to pass to
 * put/get. */
RDMA_API int32_t nids_kv_register_regions(const NidsKvRegion* regions, uint32_t count,
                                            NidsKvRegisteredRegion* out,
                                            uint32_t out_capacity, uint32_t* out_count);

RDMA_API int32_t nids_kv_put_batch(uint64_t task_id, uint32_t kvnsid,
                                    const uint64_t* handles,
                                    const NidsKvBlockKey* keys,
                                    const uint64_t* mr_offsets,
                                    const uint64_t* storage_offsets,
                                    const uint64_t* block_lengths,
                                    uint32_t count);

RDMA_API int32_t nids_kv_get_batch(uint64_t task_id, uint32_t kvnsid,
                                    const uint64_t* handles,
                                    const NidsKvBlockKey* keys,
                                    const uint64_t* mr_offsets,
                                    const uint64_t* storage_offsets,
                                    const uint64_t* block_lengths,
                                    uint32_t count);

/* Strong-consistency read: same signature as nids_kv_get_batch, sets
 * IntegrityCheck=1 (DW11[30]) and validates the returned value blocks. */
RDMA_API int32_t nids_kv_get_batch_integrity(uint64_t task_id, uint32_t kvnsid,
                                              const uint64_t* handles,
                                              const NidsKvBlockKey* keys,
                                              const uint64_t* mr_offsets,
                                              const uint64_t* storage_offsets,
                                              const uint64_t* block_lengths,
                                              uint32_t count);

/* Blocking wait. wait_mode is NIDS_KV_WAIT_BLOCK or NIDS_KV_WAIT_NONBLOCK.
 * out_entry_status receives one 4 bit protocol status per submitted entry
 * (0 success, 1 retry advised, 2 no retry advised, 3 key not found, 4 data not
 * exist, 5 value block not integrity). If inout_capacity is too small,
 * out_entry_count is set to the required size and NIDS_KV_ERR_BUFFER_TOO_SMALL
 * is returned */
RDMA_API int32_t nids_kv_wait(uint64_t task_id, uint32_t wait_mode,
                                uint8_t* out_entry_status, uint32_t inout_capacity,
                                uint32_t* out_entry_count);

/* Non-blocking completion probe. Does not consume the task: stripe, flow-control
 * budget and task state are retained. *out_completed is 1 when complete, 0
 * otherwise. An unknown task id is reported as completed (1), After completion
 * the caller must still call nids_kv_wait to retrieve entry status and release
 * the task. */
RDMA_API int32_t nids_kv_check(uint64_t task_id, uint8_t* out_completed);

RDMA_API int32_t nids_kv_exist(uint32_t kvnsid, const NidsKvBlockKey* keys,
                                uint32_t count, uint8_t* out_exists);
RDMA_API int32_t nids_kv_exist_prefix(uint32_t kvnsid, const NidsKvBlockKey* keys,
                                uint32_t count, uint64_t* out_exists);
RDMA_API int32_t nids_kv_delete(uint32_t kvnsid, const NidsKvBlockKey* keys,
                                uint32_t count, uint8_t* out_deleted,
                                uint32_t* out_deleted_count);

/* Returns the actual registered cache addresses, slot aligned with mr ids. */
RDMA_API int32_t nids_kv_get_cache_addrs(uint64_t* out_addrs, uint32_t capacity,
                                            uint32_t* out_count);

RDMA_API int32_t nids_kv_destroy(void);
RDMA_API uint32_t nids_kv_qp_count(void);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // NIDS_KV_ABI_H