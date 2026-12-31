# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# MIT License
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
#
# Keep non-KV definitions in sync with examples/metrics/metrics_configs.yaml.
# BEGIN/END GENERATED KV blocks come from kv_semantics/metrics/config/kv_metrics.yaml.
# Update that source, then run:
# python kv_semantics/metrics/tools/generate_kv_metrics.py --sync-ucm
#

from copy import deepcopy
from typing import Any

# fmt: off
_STORE_COUNTER_METRICS = [
    ("asu_lookup_requests_total", "AsuStore Lookup, prefix lookup and reverse lookup calls"),
    ("asu_lookup_errors_total", "Failed AsuStore lookup calls; excludes timeout fallback to misses"),
    ("asu_lookup_query_blocks_total", "Blocks queried by normally returned Lookup calls, including timeout fallback"),
    ("asu_lookup_hit_blocks_total", "Hit blocks returned by Lookup; timeout fallback contributes zero hits"),
    ("asu_lookup_prefix_query_blocks_total", "Blocks queried by normally returned prefix lookup calls, including timeout fallback"),
    ("asu_lookup_prefix_hit_blocks_total", "Contiguous prefix hit blocks, computed as returned index + 1; timeout fallback contributes zero hits"),
    ("asu_lookup_timeout_fallback_total", "AsuStore lookup calls returning cache misses after query timeout"),
    ("asu_load_requests_total", "AsuStore Load calls, including validation and submission failures"),
    ("asu_load_submit_errors_total", "Failed AsuStore Load submissions, including buffer validation failures"),
    ("asu_load_submitted_bytes_total", "Payload bytes accepted by AsuStore Load; not successfully completed bytes"),
    ("asu_dump_requests_total", "AsuStore Dump calls, including validation and submission failures"),
    ("asu_dump_submit_errors_total", "Failed AsuStore Dump submissions, including buffer validation failures"),
    ("asu_dump_submitted_bytes_total", "Payload bytes accepted by AsuStore Dump; not successfully completed bytes"),
    ("asu_wait_requests_total", "AsuStore Wait calls; repeated waits are counted separately"),
    ("asu_wait_errors_total", "AsuStore Wait calls returning errors, including timeouts and task failures"),
    ("asu_wait_timeouts_total", "AsuStore Wait calls returning timeout; a subset of wait errors"),
    # BEGIN GENERATED KV counter
    ("kv_client_query_requests_total", "Total KV client query submissions", {"prometheus_name": "kv:kv_client_query_requests_total"}),
    ("kv_client_query_entries_total", "Total keys submitted to KV client query", {"prometheus_name": "kv:kv_client_query_entries_total"}),
    ("kv_client_query_errors_total", "Total failed KV client query submissions", {"prometheus_name": "kv:kv_client_query_errors_total"}),
    ("kv_client_load_requests_total", "Total KV client load API calls across single and batch protocols", {"prometheus_name": "kv:kv_client_load_requests_total"}),
    ("kv_client_load_entries_total", "Total entries in KV client load API calls across single and batch protocols", {"prometheus_name": "kv:kv_client_load_entries_total"}),
    ("kv_client_load_errors_total", "Total failed KV client load API submissions, excluding asynchronous execution failures", {"prometheus_name": "kv:kv_client_load_errors_total"}),
    ("kv_client_store_requests_total", "Total KV client store API calls across single and batch protocols", {"prometheus_name": "kv:kv_client_store_requests_total"}),
    ("kv_client_store_entries_total", "Total entries in KV client store API calls across single and batch protocols", {"prometheus_name": "kv:kv_client_store_entries_total"}),
    ("kv_client_store_errors_total", "Total failed KV client store API submissions, excluding asynchronous execution failures", {"prometheus_name": "kv:kv_client_store_errors_total"}),
    ("kv_client_delete_requests_total", "Total KV client delete submissions", {"prometheus_name": "kv:kv_client_delete_requests_total"}),
    ("kv_client_delete_entries_total", "Total keys submitted to KV client delete", {"prometheus_name": "kv:kv_client_delete_entries_total"}),
    ("kv_client_delete_errors_total", "Total failed KV client delete submissions", {"prometheus_name": "kv:kv_client_delete_errors_total"}),
    ("kv_client_wait_requests_total", "Total KV client wait calls", {"prometheus_name": "kv:kv_client_wait_requests_total"}),
    ("kv_client_wait_errors_total", "Total failed KV client wait calls", {"prometheus_name": "kv:kv_client_wait_errors_total"}),
    ("kv_transport_task_completion_timeouts_total", "Total KV transport task completion timeouts", {"prometheus_name": "kv:kv_transport_task_completion_timeouts_total"}),
    ("kv_transport_task_io_timeouts_total", "Total KV transport sub-batch IO timeouts", {"prometheus_name": "kv:kv_transport_task_io_timeouts_total"}),
    ("kv_transport_task_connection_errors_total", "Total KV transport connection errors", {"prometheus_name": "kv:kv_transport_task_connection_errors_total"}),
    # END GENERATED KV counter
    (
        "cache_lookup_hit_blocks_total",
        "Number of lookup hits served by the Cache stage (no descent to backend)",
    ),
    (
        "cache_lookup_miss_blocks_total",
        "Number of lookup misses at the Cache stage (had to query the backend)",
    ),
    (
        "cache_load_shards_total",
        "Total shards whose Cache buffer state was inspected during load",
    ),
    (
        "cache_load_wait_shards_total",
        "Shards whose Cache buffer was not ready when acquired and required waiting",
    ),
    (
        "cache_load_backend_shards_total",
        (
            "Shards that descended to the backend on load (true cache miss at the "
            "buffer-allocation stage; aka backend-load count)"
        ),
    ),
    (
        "cache_load_success_shards_total",
        "Shards successfully loaded from an already-ready Cache buffer to device",
    ),
    (
        "cache_posix_load_success_shards_total",
        "Shards successfully loaded to device after waiting for Posix to fill Cache",
    ),
    (
        "cache_load_failed_shards_total",
        "Cache load shards that did not complete device delivery",
    ),
    (
        "cache_dump_shards_total",
        "Total shard descriptors processed by Cache dump, including failed tasks",
    ),
    (
        "cache_dump_backend_shards_total",
        (
            "Shards actually pushed to backend on dump (excludes !handle.Owner() skips "
            "in shared-buffer scenario)"
        ),
    ),
    (
        "cache_load_queue_full_total",
        "Number of Cache load submissions rejected because the waiting queue was full",
    ),
    (
        "cache_load_waiting_enqueue_total",
        "Load tasks accepted into the Cache load waiting queue",
    ),
    (
        "cache_load_waiting_dequeue_total",
        "Load tasks popped from the Cache load waiting queue for dispatch",
    ),
    (
        "cache_load_waiting_bytes_total",
        (
            "Bytes of Cache load tasks accepted into the waiting queue (shard size × "
            "shards), counted at submission. Compare its rate with cache_load_bytes_total "
            "to see offered load versus completed load."
        ),
    ),
    (
        "cache_load_running_enqueue_total",
        "Load shards pushed into the Cache load running queue",
    ),
    (
        "cache_load_running_dequeue_total",
        "Load shards popped from the Cache load running queue for H2D transfer",
    ),
    (
        "cache_dump_queue_full_total",
        "Number of Cache dump submissions rejected because the waiting queue was full",
    ),
    (
        "cache_dump_waiting_enqueue_total",
        "Dump tasks accepted into the Cache dump waiting queue",
    ),
    (
        "cache_dump_waiting_dequeue_total",
        "Dump tasks popped from the Cache dump waiting queue for D2H dispatch",
    ),
    (
        "cache_dump_waiting_bytes_total",
        (
            "Bytes of Cache dump tasks accepted into the waiting queue (shard size × "
            "shards), counted at submission. Compare its rate with cache_dump_bytes_total "
            "to see offered load versus completed load."
        ),
    ),
    (
        "cache_dump_backend_wait_enqueue_total",
        "Dump tasks pushed onto the Cache dump backend-wait queue",
    ),
    (
        "cache_dump_backend_wait_dequeue_total",
        "Dump tasks popped from the Cache dump backend-wait queue to wait for the backend write",
    ),
    (
        "cache_backend_load_submit_errors_total",
        "Number of Cache load backend submit failures",
    ),
    (
        "cache_backend_load_wait_errors_total",
        "Number of Cache load backend wait failures",
    ),
    (
        "cache_backend_dump_submit_errors_total",
        "Number of Cache dump backend submit failures",
    ),
    (
        "cache_backend_dump_wait_errors_total",
        "Number of Cache dump backend wait failures",
    ),
    (
        "cache_h2d_errors_total",
        "Number of Cache host-to-device transfer or sync failures",
    ),
    (
        "cache_d2h_errors_total",
        "Number of Cache device-to-host transfer, event wait, or sync failures",
    ),
    (
        "cache_load_bytes_total",
        "Total bytes loaded through the Cache stage (per-task size summed)",
    ),
    (
        "cache_dump_bytes_total",
        "Total bytes dumped through the Cache stage (per-task size summed)",
    ),
    (
        "posix_s2h_bytes_total",
        (
            "Total bytes transferred from posix storage to host buffer (load path, "
            "summed per completed task)"
        ),
    ),
    (
        "posix_h2s_bytes_total",
        (
            "Total bytes transferred from host buffer to posix storage (dump path, "
            "summed per completed task)"
        ),
    ),
    (
        "posix_lookup_query_blocks_total",
        "Total blocks submitted to Posix lookup",
    ),
    (
        "posix_lookup_hit_blocks_total",
        "Blocks found by Posix lookup",
    ),
    (
        "posix_healthy_count_total",
        "Number of successful Posix health probes",
    ),
    (
        "posix_unhealthy_count_total",
        "Number of failed Posix health probes",
    ),
    (
        "posix_passive_failures_total",
        "Number of failed Posix IO tasks observed by passive health detection",
    ),
    (
        "posix_aio_timeout_total",
        "Number of Posix AIO task or submit timeouts",
    ),
    (
        "posix_io_timeout_total",
        "Number of Posix synchronous worker task timeouts",
    ),
    (
        "posix_open_errors_total",
        "Number of Posix open failures",
    ),
    (
        "posix_io_errors_total",
        "Number of Posix read, write, or AIO completion failures",
    ),
    (
        "posix_hotness_touched_blocks_total",
        "Number of hotness touches (utime) issued by Posix hotness workers",
    ),
    (
        "posix_hotness_dropped_blocks_total",
        "Number of hotness touches dropped because the Posix hotness queue was full",
    ),
    (
        "posix_hotness_deduped_blocks_total",
        "Number of hotness touches merged into a block already waiting in the Posix "
        "hotness queue",
    ),
    (
        "posix_handle_cache_hit_total",
        "Number of Posix load handle-cache hits",
    ),
    (
        "posix_handle_cache_miss_total",
        "Number of Posix load handle-cache misses",
    ),
    (
        "posix_handle_cache_evict_total",
        "Number of Posix load handle-cache CLOCK evictions",
    ),
    (
        "posix_handle_cache_bypass_total",
        "Number of Posix load opens that skipped the handle cache",
    ),
    (
        "yuanrong_load_success_shards_total",
        "Shards successfully loaded from YuanRong to device",
    ),
    (
        "yuanrong_lookup_miss_posix_load_success_shards_total",
        "Shards successfully loaded from Posix after YuanRong lookup miss",
    ),
    (
        "yuanrong_load_fallback_posix_load_success_shards_total",
        "Shards successfully loaded from Posix after YuanRong load failure",
    ),
    (
        "yuanrong_load_failed_shards_total",
        "YuanRong pipeline load shards that did not complete device delivery",
    ),
    (
        "yuanrong_local_dram_load_hits_total",
        "Estimated YuanRong local DRAM Get hits forwarded from kv_resource.log",
    ),
    (
        "yuanrong_remote_load_hits_total",
        "Estimated YuanRong remote worker Get hits forwarded from kv_resource.log",
    ),
    (
        "yuanrong_local_ssd_load_hits_total",
        "Estimated YuanRong local spill SSD Get hits forwarded from kv_resource.log",
    ),
    (
        "yuanrong_l2_load_hits_total",
        "YuanRong L2 persistence Get hits forwarded from kv_resource.log",
    ),
    (
        "yuanrong_resource_log_read_errors_total",
        "Number of failures opening, reading, or parsing YuanRong kv_resource.log",
    ),
    (
        "mooncake_load_blocks_total",
        "Total blocks loaded through the Mooncake stage",
    ),
    (
        "mooncake_dump_blocks_total",
        "Total blocks dumped through the Mooncake stage",
    ),
    (
        "mooncake_lookup_hit_blocks_total",
        "Blocks found directly by Mooncake lookup before backend descent",
    ),
    (
        "mooncake_healthy_count_total",
        "Number of successful Mooncake health probes",
    ),
    (
        "mooncake_unhealthy_count_total",
        "Number of failed Mooncake health probes",
    ),
    (
        "mooncake_passive_failures_total",
        "Number of failed Mooncake IO tasks observed by passive health detection",
    ),
    (
        "mooncake_load_bytes_total",
        "Total bytes loaded through the Mooncake stage",
    ),
    (
        "mooncake_dump_bytes_total",
        "Total bytes dumped through the Mooncake stage",
    ),
    (
        "mooncake_load_hit_shards_total",
        "Mooncake load shards served directly from Mooncake",
    ),
    (
        "mooncake_load_miss_shards_total",
        "Mooncake load shards that missed and descended to backend or recompute",
    ),
    (
        "mooncake_load_backend_shards_total",
        "Mooncake load shards submitted to the backend after a Mooncake miss",
    ),
    (
        "mooncake_dump_existing_shards_total",
        "Mooncake dump shards already present in Mooncake",
    ),
    (
        "mooncake_dump_missing_shards_total",
        "Mooncake dump shards written to Mooncake because they were missing",
    ),
    (
        "mooncake_dump_backend_shards_total",
        "Mooncake dump shards archived to the backend",
    ),
    (
        "mooncake_load_queue_full_total",
        (
            "Number of Mooncake load submissions rejected because the waiting queue was "
            "full"
        ),
    ),
    (
        "mooncake_dump_queue_full_total",
        (
            "Number of Mooncake dump submissions rejected because the waiting queue was "
            "full"
        ),
    ),
    (
        "mooncake_get_errors_total",
        "Number of Mooncake batch get failures",
    ),
    (
        "mooncake_put_errors_total",
        "Number of Mooncake batch put failures",
    ),
    (
        "mooncake_backend_load_submit_errors_total",
        "Number of Mooncake backend load submit failures",
    ),
    (
        "mooncake_backend_load_wait_errors_total",
        "Number of Mooncake backend load wait failures",
    ),
    (
        "mooncake_backend_dump_submit_errors_total",
        "Number of Mooncake backend dump submit failures",
    ),
    (
        "mooncake_backend_dump_wait_errors_total",
        "Number of Mooncake backend dump wait failures",
    ),
    (
        "mooncake_h2d_errors_total",
        "Number of Mooncake H2D transfer or sync failures",
    ),
    (
        "mooncake_d2h_errors_total",
        "Number of Mooncake D2H transfer, event wait, or sync failures",
    ),
    (
        "mooncake_h2d_bytes_total",
        "Total Mooncake bytes copied from host to device",
    ),
    (
        "mooncake_d2h_bytes_total",
        "Total Mooncake bytes copied from device to host",
    ),
    (
        "dramstore_lookup_tasks_submitted_total",
        "DramStore lookup: tasks submitted",
    ),
    (
        "dramstore_lookup_tasks_rejected_total",
        "DramStore lookup: tasks rejected",
    ),
    (
        "dramstore_lookup_tasks_succeeded_total",
        "DramStore lookup: tasks succeeded",
    ),
    (
        "dramstore_lookup_tasks_failed_total",
        "DramStore lookup: tasks failed",
    ),
    (
        "dramstore_lookup_task_timeouts_total",
        "DramStore lookup: task timeouts",
    ),
    (
        "dramstore_lookup_requests_completed_total",
        "DramStore lookup: requests completed",
    ),
    (
        "dramstore_lookup_requests_failed_total",
        "DramStore lookup: requests failed",
    ),
    (
        "dramstore_lookup_request_timeouts_total",
        "DramStore lookup: requests completed with Timeout status",
    ),
    (
        "dramstore_dump_tasks_submitted_total",
        "DramStore dump: tasks submitted",
    ),
    (
        "dramstore_dump_tasks_rejected_total",
        "DramStore dump: tasks rejected",
    ),
    (
        "dramstore_dump_tasks_succeeded_total",
        "DramStore dump: tasks succeeded",
    ),
    (
        "dramstore_dump_tasks_failed_total",
        "DramStore dump: tasks failed",
    ),
    (
        "dramstore_dump_task_timeouts_total",
        "DramStore dump: task timeouts",
    ),
    (
        "dramstore_dump_requests_completed_total",
        "DramStore dump: requests completed",
    ),
    (
        "dramstore_dump_requests_failed_total",
        "DramStore dump: requests failed",
    ),
    (
        "dramstore_dump_request_timeouts_total",
        "DramStore dump: requests completed with Timeout status",
    ),
    (
        "dramstore_load_tasks_submitted_total",
        "DramStore load: tasks submitted",
    ),
    (
        "dramstore_load_tasks_rejected_total",
        "DramStore load: tasks rejected",
    ),
    (
        "dramstore_load_tasks_succeeded_total",
        "DramStore load: tasks succeeded",
    ),
    (
        "dramstore_load_tasks_failed_total",
        "DramStore load: tasks failed",
    ),
    (
        "dramstore_load_task_timeouts_total",
        "DramStore load: task timeouts",
    ),
    (
        "dramstore_load_requests_completed_total",
        "DramStore load: requests completed",
    ),
    (
        "dramstore_load_requests_failed_total",
        "DramStore load: requests failed",
    ),
    (
        "dramstore_load_request_timeouts_total",
        "DramStore load: requests completed with Timeout status",
    ),
    (
        "dramstore_connect_attempts_total",
        "DramStore connect attempts",
    ),
    (
        "dramstore_connect_failures_total",
        "DramStore connect failures",
    ),
    (
        "dramstore_fence_attempts_total",
        "DramStore fence attempts",
    ),
    (
        "dramstore_fence_failures_total",
        "DramStore fence failures",
    ),
    (
        "dramstore_fence_timeout_triggers_total",
        "DramStore node fencing episodes triggered by request timeouts; excludes fence retries",
    ),
    (
        "dramstore_reply_slot_nospace_total",
        "DramStore reply slot acquisition failures due to exhausted capacity",
    ),
    (
        "dramstore_stale_replies_total",
        "DramStore stale replies",
    ),
    # -- DramPool server observability ----------------------------------------
    (
        "drampool_dump_requests_total",
        "Total DUMP requests received and processed by DramPool",
    ),
    (
        "drampool_load_requests_total",
        "Total LOAD requests received and processed by DramPool",
    ),
    (
        "drampool_lookup_requests_total",
        "Total LOOKUP requests received and processed by DramPool",
    ),
    (
        "drampool_dump_nospace_failures_total",
        "DUMP entries whose buffer allocation finally failed with NoSpace after eviction retries (registration failures excluded)",
    ),
    (
        "drampool_dump_failed_entries_total",
        "Total DUMP entries that settled with a Failed result (all failure paths merged)",
    ),
    (
        "drampool_load_miss_entries_total",
        "LOAD entries that missed stored data (LoadBegin failure or request longer than stored length)",
    ),
    (
        "drampool_lookup_miss_entries_total",
        "LOOKUP entries that do not exist or are not READY",
    ),
    (
        "drampool_transfer_failures_total",
        "Data transfers that ended in a non-Completed terminal state (DUMP and LOAD merged)",
    ),
    (
        "drampool_response_failures_total",
        "Response return-path failures (local submit failures plus write-back transfer failures, DUMP and LOAD merged)",
    ),
    (
        "drampool_submit_failures_total",
        "Data transfer submission failures (ExecuteAsync failure or invalid handle)",
    ),
    (
        "drampool_queue_request_full_total",
        "requestQueue TryPush failures because the queue was full",
    ),
    (
        "drampool_queue_completion_full_total",
        "completionQueue full events that forced SubmitCompletion to spin-wait",
    ),
    (
        "drampool_queue_response_buffer_retry_total",
        "Response flag-buffer NoSpace events where SubmitResponse parked the request for retry",
    ),
    (
        "drampool_resource_log_read_errors_total",
        "Number of failures opening, reading, or parsing the DramPool resource log",
    ),
]

_CONNECTOR_COUNTER_METRICS = [
    (
        "load_bytes_total",
        (
            "Total bytes loaded through the UCM connector (summed across all "
            "start_load_kv calls)"
        ),
    ),
    (
        "save_bytes_total",
        (
            "Total bytes saved through the UCM connector (summed across all "
            "wait_for_save calls)"
        ),
    ),
    (
        "total_prefix_query_tokens_total",
        "Total prefix cache query tokens observed by the UCM connector",
    ),
    (
        "gpu_hbm_hit_tokens_total",
        "Prefix cache tokens already hit in GPU or HBM before UCM lookup",
    ),
    (
        "ucm_hit_tokens_total",
        "Prefix cache tokens hit by the UCM connector",
    ),
    (
        "total_prefix_query_blocks_total",
        "Total full prefix blocks queried through the UCM connector",
    ),
    (
        "gpu_hbm_hit_blocks_total",
        "Full prefix blocks already hit in GPU or HBM before UCM lookup",
    ),
    (
        "connector_lookup_errors_total",
        "Number of connector lookup errors treated as cache misses",
    ),
    (
        "connector_load_submit_errors_total",
        "Number of connector load submit failures",
    ),
    (
        "connector_load_wait_errors_total",
        "Number of connector load wait failures",
    ),
    (
        "connector_load_invalid_requests_total",
        "Number of connector load failure events that invalidated request blocks",
    ),
    (
        "connector_load_invalid_blocks_total",
        "Number of newly invalidated vLLM block ids caused by connector load failures",
    ),
    (
        "connector_dump_submit_errors_total",
        "Number of connector dump submit failures",
    ),
    (
        "connector_dump_wait_errors_total",
        "Number of connector dump wait failures",
    ),
    (
        "connector_dump_pinned_blocks_total",
        "Number of vLLM KV cache blocks pinned while async dumps are in flight",
    ),
    (
        "connector_dump_unpinned_blocks_total",
        "Number of vLLM KV cache blocks unpinned after async dumps complete",
    ),
    (
        "connector_runtime_mode_bypassed_requests_total",
        "Requests whose external cache lookup was bypassed at least once because online runtime mode is disabled",
    ),
    (
        "connector_runtime_mode_transitions_total",
        "Online runtime mode transitions observed by this scheduler-side connector process; per-EngineCore, so summing across DP ranks counts one logical switch N times",
    ),
    # -- Multimodal Encoder Cache (EC) connector observability ----------------
    # Exported exclusively by UCMECPromMetrics to avoid duplicate registration
    # when UCMConnector (KV) and UCMECConnector (EC) coexist in one process.
    (
        "ec_lookup_items_total",
        "Total encoder-cache items evaluated by the UCM EC scheduler",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_kv_prefix_hit_items_total",
        "Encoder-cache items skipped because KV prefix caching already covered their token range",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_hbm_hit_items_total",
        "Encoder-cache items already resident in vLLM local HBM encoder cache",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_ucm_hit_items_total",
        "Encoder-cache items hit in the external UCM store and scheduled for loading",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_miss_items_total",
        "Encoder-cache items missing from both local HBM and external UCM store",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_lookup_errors_total",
        "Number of UCM EC scheduler store lookup or re-lookup errors",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_local_evict_relookups_total",
        "Number of on-demand store re-lookups after same-step local HBM EC eviction",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_epd_poll_rounds_total",
        "Number of EPD consumer store lookup polling rounds issued while waiting for visibility",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_epd_fallback_items_total",
        "Number of EPD encoder-cache items that fell back to local encoder computation",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_epd_timeout_requests_total",
        "Number of metadata-only EPD requests failed due to encoder-cache visibility timeout",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_layout_error_requests_total",
        "Number of requests rejected individually due to encoder-cache layout conflicts",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_load_items_total",
        "Number of encoder-cache items successfully loaded into worker HBM",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_load_chunks_total",
        "Number of fixed-size chunks successfully loaded by the UCM EC worker",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_load_bytes_total",
        "Effective tensor payload bytes successfully loaded by the UCM EC worker",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_load_submit_errors_total",
        "Number of UCM EC worker load_data submission failures",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_load_wait_errors_total",
        "Number of UCM EC worker load wait failures",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_save_items_total",
        "Number of encoder-cache items successfully saved by the UCM EC worker",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_save_chunks_total",
        "Number of fixed-size chunks successfully saved by the UCM EC worker",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_save_bytes_total",
        "Effective tensor payload bytes successfully saved by the UCM EC worker",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_save_submit_errors_total",
        "Number of UCM EC worker dump_data submission failures",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_save_wait_errors_total",
        "Number of UCM EC worker save wait or poll failures",
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_save_dedup_skipped_total",
        "Number of duplicate encoder-cache saves skipped on the worker",
        {"vllm_connector_enabled": False},
    ),
]
_STORE_GAUGE_METRICS = [
    (
        "yuanrong_dram_used_bytes",
        "YuanRong physical shared-memory usage in bytes",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "yuanrong_dram_capacity_bytes",
        "YuanRong shared-memory capacity in bytes",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "yuanrong_dram_usage_ratio",
        "YuanRong physical shared-memory usage ratio",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "yuanrong_ssd_used_bytes",
        "YuanRong physical spill-disk usage in bytes",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "yuanrong_ssd_capacity_bytes",
        "YuanRong spill-disk capacity in bytes",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "yuanrong_ssd_usage_ratio",
        "YuanRong physical spill-disk usage ratio",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "yuanrong_resource_log_last_update_timestamp_seconds",
        "Unix timestamp of the latest YuanRong resource snapshot parsed by UCM",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "yuanrong_resource_log_reporter_leader",
        "Whether this UCM process is the host YuanRong resource reporter leader",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "posix_store_used_bytes",
        "Estimated logical Posix Store usage in bytes from GC sampling",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "posix_store_capacity_bytes",
        "Configured logical Posix Store capacity in bytes",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "posix_store_usage_ratio",
        "Estimated logical Posix Store usage ratio",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "posix_store_health",
        "Effective Posix health breaker state, where 1 is enabled and 0 is fused",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "mooncake_store_health",
        "Effective Mooncake health breaker state, where 1 is enabled and 0 is fused",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "posix_gc_running",
        "Posix garbage collection state, where 1 is running and 0 is idle",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "posix_gc_cycle_removed_files",
        "Files removed by the Posix GC check of the latest interval, 0 if none ran",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "posix_hotness_pending_blocks",
        "Posix hotness backlog in blocks, summed over all Posix stores in the process: "
        "queued touches plus blocks in utime batches not yet finished",
        {"multiprocess_mode": 'livemostrecent'},
    ),
    (
        "dramstore_scheduler_request_queue_size",
        "Sampled queued Requests across scheduler runners, excluding batches already dequeued",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_scheduler_event_queue_size",
        "Sampled queued NodeEvents across scheduler runners, excluding batches already dequeued",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_task_queue_size",
        "Sampled TaskManager submission queue occupancy (tasks)",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_task_queue_capacity",
        "TaskManager submission queue capacity (tasks)",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_completion_queue_size",
        "Sampled TaskManager completion queue occupancy (request completions)",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_completion_queue_capacity",
        "TaskManager completion queue capacity (request completions)",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_tasks_active",
        "Sampled tasks awaiting completion, excluding queued submissions and retained results",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_io_entries_used",
        "Sampled entries reserved by active tasks",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_io_entries_capacity",
        "Maximum entries reserved by active tasks",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_reply_buffer_used_bytes",
        "Sampled leased reply slot bytes including alignment, not payload bytes",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_reply_buffer_capacity_bytes",
        "Total reply slot bytes including alignment",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_transport_queue_size",
        "Sampled aggregate queued Transmit and Connect admission occupancy",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_transport_queue_capacity",
        "Aggregate Transmit and Connect admission capacity",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_transport_fence_queue_size",
        "Sampled aggregate queued Fence admission occupancy",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "dramstore_transport_fence_queue_capacity",
        "Aggregate reserved Fence admission capacity",
        {"multiprocess_mode": "livemostrecent"},
    ),
    # -- DramPool server observability ----------------------------------------
    (
        "drampool_metadata_entry_count",
        "Current number of cached entries (blocks) in the pool, summed over all shards",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "drampool_buffer_pool_usage_ratio",
        "Used-slot ratio of the data pool per block size; exported as drampool_buffer_pool_usage_ratio{slot_size=<size>}",
        {
            "multiprocess_mode": "livemostrecent",
            "dynamic_labels": ["slot_size"],
        },
    ),
    (
        "drampool_flag_pool_usage_ratio",
        "Used-slot ratio of the flag response-buffer pool",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "drampool_queue_request_size",
        "Current number of requests queued in requestQueue",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "drampool_queue_completion_size",
        "Current number of completion records queued in completionQueue",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "drampool_queue_completion_inflight",
        "Completion records currently in flight in the Poller pending window",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "drampool_queue_request_capacity",
        "Configured requestQueue depth (requests)",
        {"multiprocess_mode": "livemostrecent"},
    ),
    (
        "drampool_queue_completion_capacity",
        "Configured completionQueue depth (records)",
        {"multiprocess_mode": "livemostrecent"},
    ),
]
_CONNECTOR_GAUGE_METRICS = [
    (
        "connector_runtime_mode",
        "Current online runtime mode, where 0 is enabled and 1 is disabled",
        {"multiprocess_mode": "livemostrecent"},
    ),
    # -- Multimodal Encoder Cache (EC) connector observability ----------------
    (
        "ec_inflight_saves",
        "Peak number of in-flight asynchronous EC save tasks observed in a worker step",
        {
            "multiprocess_mode": "livemostrecent",
            "vllm_connector_enabled": False,
        },
    ),
]
_CONNECTOR_INTERFACE_METHODS = [
    "get_block_size",
    "get_kv_connector_stats",
    "get_num_new_matched_tokens",
    "update_state_after_alloc",
    "register_kv_caches",
    "build_connector_meta",
    "bind_connector_metadata",
    "handle_preemptions",
    "has_connector_metadata",
    "start_load_kv",
    "wait_for_layer_load",
    "save_kv_layer",
    "wait_for_save",
    "request_finished_all_groups",
    "request_finished",
    "get_finished",
    "build_connector_worker_meta",
    "update_connector_output",
    "clear_connector_metadata",
    "get_handshake_metadata",
    "set_xfer_handshake_metadata_pp_aware",
    "get_block_ids_with_load_errors",
]
# Shared bucket layout for every millisecond duration histogram (connector
# interface calls, Cache stage and Posix stage), up to 100 s.
_DURATION_MS_BUCKETS = [
    0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50,
    100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000,
]
# Shared bucket layout for the Cache and Posix GB/s bandwidth histograms.
_BANDWIDTH_GBPS_BUCKETS = [
    0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000,
]
_STORE_HISTOGRAM_METRICS = [
    ("asu_lookup_duration_ms", "AsuStore lookup call duration including key conversion, query wait and result processing (ms)", [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000, 30000, 60000]),
    ("asu_load_submit_duration_ms", "AsuStore Load submission duration including buffer conversion and failed submissions (ms)", [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000, 30000, 60000]),
    ("asu_dump_submit_duration_ms", "AsuStore Dump submission duration including buffer conversion and failed submissions (ms)", [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000, 30000, 60000]),
    ("asu_wait_duration_ms", "AsuStore Wait call duration including failed and timed-out waits (ms)", [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000, 30000, 60000]),
    # BEGIN GENERATED KV histogram
    ("kv_client_task_enqueue_duration_seconds", "KV client API-to-enqueue duration", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_client_task_enqueue_duration_seconds"}),
    ("kv_client_task_queue_duration_seconds", "KV client task queue duration", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_client_task_queue_duration_seconds"}),
    ("kv_client_task_process_duration_seconds", "KV client task processing duration", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_client_task_process_duration_seconds"}),
    ("kv_client_task_send_duration_seconds", "KV client duration until all Send calls return", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_client_task_send_duration_seconds"}),
    ("kv_client_task_e2e_duration_seconds", "KV client task end-to-end duration", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_client_task_e2e_duration_seconds"}),
    ("kv_transport_task_pre_send_duration_seconds", "KV transport duration before Send", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_transport_task_pre_send_duration_seconds"}),
    ("kv_transport_task_queue_duration_seconds", "KV transport task queue duration", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_transport_task_queue_duration_seconds"}),
    ("kv_transport_task_process_duration_seconds", "KV transport task processing duration", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_transport_task_process_duration_seconds"}),
    ("kv_transport_task_send_duration_seconds", "KV transport duration until Send returns", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_transport_task_send_duration_seconds"}),
    ("kv_transport_task_send_call_duration_seconds", "KV transport provider Send call duration", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_transport_task_send_call_duration_seconds"}),
    ("kv_transport_task_completion_duration_seconds", "KV transport completion duration after Send", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_transport_task_completion_duration_seconds"}),
    ("kv_transport_node_task_send_duration_seconds", "KV transport send duration by node", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_transport_node_task_send_duration_seconds"}),
    ("kv_transport_node_task_completion_duration_seconds", "KV transport completion duration by node", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_transport_node_task_completion_duration_seconds"}),
    ("kv_transport_task_e2e_duration_seconds", "KV transport task end-to-end duration from submit to completion", [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0], {"prometheus_name": "kv:kv_transport_task_e2e_duration_seconds"}),
    # END GENERATED KV histogram
    (
        "cache_lookup_duration_ms",
        "Cache buffer lookup wall-clock time per `Lookup` / `LookupOnPrefix` call (ms)",
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_lookup_backend_duration_ms",
        (
            "Backend lookup wall-clock time when descending due to no buffer or buffer "
            "miss (ms)"
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_load_duration_ms",
        "End-to-end Cache stage load task duration (ms)",
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_dump_duration_ms",
        "End-to-end Cache stage dump task duration (ms)",
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_load_bandwidth_gbps",
        "Cache stage effective load bandwidth (GB/s)",
        _BANDWIDTH_GBPS_BUCKETS,
    ),
    (
        "cache_dump_bandwidth_gbps",
        "Cache stage effective dump bandwidth (GB/s)",
        _BANDWIDTH_GBPS_BUCKETS,
    ),
    (
        "cache_load_queue_wait_duration_ms",
        "Time a Cache load task spent queued before dispatch worker pickup (ms)",
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_dump_queue_wait_duration_ms",
        "Time a Cache dump task spent queued before dispatch worker pickup (ms)",
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_load_backend_submit_duration_ms",
        (
            "Cache load backend submit duration: buffer allocation plus synchronous "
            "backend load submission (ms)."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_load_prealloc_duration_ms",
        (
            "Cache load time spent preallocating the next shard slot of each loaded "
            "block during dispatch (ms). CPU-side buffer work; excludes the backend "
            "submit and the shard transfers."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_shard_running_queue_wait_ms",
        (
            "Cache load per-shard time from enqueue into the running queue until the "
            "H2D thread pops it (ms). Includes dispatch-side backpressure when the "
            "queue is full; large values mean the H2D thread cannot keep up."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_shard_backend_wait_ms",
        (
            "Cache load per-shard time spent in WaitShardReady before H2D submit "
            "(ms). This is not a task-level duration."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_shard_ready_wait_ms",
        (
            "Cache load per-shard time spent polling the cache slot until it becomes "
            "ready or fails (ms). Covers shards whose slot is filled by another "
            "in-flight task; backend-owned slots are reported by "
            "cache_shard_backend_wait_ms instead."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_task_total_backend_wait_ms",
        (
            "Per-task sum over the task's shards of cache_shard_backend_wait_ms (ms), "
            "reported once per completed Cache load task."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_task_total_ready_wait_ms",
        (
            "Per-task sum over the task's shards of cache_shard_ready_wait_ms (ms), "
            "reported once per completed Cache load task."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_task_total_h2d_submit_ms",
        (
            "Per-task sum over the task's shards of cache_h2d_submit_ms (ms), reported "
            "once per completed Cache load task."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_h2d_submit_ms",
        (
            "Cache load per-shard H2D async submit CPU cost after backend wait (ms). "
            "Submission only; NOT the actual transfer time (see cache_h2d_sync_ms)."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_h2d_sync_ms",
        (
            "Cache load residual H2D stream drain after the last shard submit (ms). "
            "Large => H2D copy is the bottleneck; ~0 with large "
            "cache_shard_backend_wait_ms => storage read is the bottleneck."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_dump_mkbuf_duration_ms",
        (
            "Cache dump mk_buf phase: buffer allocation/reuse + D2H async submit before "
            "stream sync (ms)"
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_dump_prereq_wait_ms",
        (
            "Cache dump time waiting for the prerequisite compute event (layer KV "
            "ready) to fire before D2H can start (ms). Large => dump is compute-gated, "
            "not copy-gated."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_d2h_duration_ms",
        (
            "Cache dump stream synchronize duration including prerequisite compute wait "
            "and D2H copy (ms). Use cache_dump_prereq_wait_ms to estimate the "
            "compute-gated portion."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_dump_backend_submit_duration_ms",
        (
            "Cache dump backend submit duration: synchronous time to pass buffers to "
            "the lower tier (ms). Does NOT include the lower tier's actual write time."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "cache_dump_backend_wait_duration_ms",
        (
            "Cache dump time waiting for the lower tier to finish writing a dumped task "
            "(ms). Large => storage write is the bottleneck."
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "posix_load_task_duration_ms",
        (
            "End-to-end Posix load task duration (ms): submit to last shard finished, "
            "task-level (compare with cache_load_duration_ms)"
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "posix_dump_task_duration_ms",
        (
            "End-to-end Posix dump task duration (ms): submit to last shard finished, "
            "task-level (compare with cache_dump_duration_ms)"
        ),
        _DURATION_MS_BUCKETS,
    ),
    (
        "posix_s2h_bandwidth_gbps",
        "Posix stage read bandwidth per task (GB/s) = totalBytes / task_wallclock",
        _BANDWIDTH_GBPS_BUCKETS,
    ),
    (
        "posix_h2s_bandwidth_gbps",
        "Posix stage write bandwidth per task (GB/s) = totalBytes / task_wallclock",
        _BANDWIDTH_GBPS_BUCKETS,
    ),
    (
        "posix_load_queue_wait_duration_ms",
        "Time a Posix load task spent queued before first worker pickup (ms)",
        _DURATION_MS_BUCKETS,
    ),
    (
        "posix_dump_queue_wait_duration_ms",
        "Time a Posix dump task spent queued before first worker pickup (ms)",
        _DURATION_MS_BUCKETS,
    ),
    (
        "mooncake_load_duration_ms",
        "End-to-end Mooncake load task duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "mooncake_dump_duration_ms",
        "End-to-end Mooncake dump task duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "mooncake_load_bandwidth_gbps",
        "Mooncake stage effective load bandwidth (GB/s)",
        [0.5, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256],
    ),
    (
        "mooncake_dump_bandwidth_gbps",
        "Mooncake stage effective dump bandwidth (GB/s)",
        [0.5, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256],
    ),
    (
        "mooncake_load_queue_wait_duration_ms",
        "Time a Mooncake load task spent queued before dispatch worker pickup (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "mooncake_dump_queue_wait_duration_ms",
        "Time a Mooncake dump task spent queued before dispatch worker pickup (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "mooncake_get_duration_ms",
        "Mooncake batch get duration on the load path (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "mooncake_exists_duration_ms",
        "Mooncake batch exists check duration on the dump path (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "mooncake_put_duration_ms",
        "Mooncake batch put duration on the dump path (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000],
    ),
    (
        "mooncake_load_backend_submit_duration_ms",
        "Mooncake load backend submit duration after Mooncake miss (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "mooncake_backend_load_wait_duration_ms",
        "Mooncake load time waiting for the backend to finish a missed shard (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "mooncake_h2d_duration_ms",
        "Mooncake load H2D stream drain duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "mooncake_dump_prereq_wait_ms",
        "Mooncake dump time waiting for prerequisite compute event before put (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "mooncake_d2h_duration_ms",
        "Mooncake dump D2H stream drain duration for backend archive (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "mooncake_dump_backend_submit_duration_ms",
        "Mooncake dump backend submit duration after D2H archive copy (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "mooncake_dump_backend_wait_duration_ms",
        "Mooncake dump time waiting for backend archive completion (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000],
    ),
    (
        "dramstore_lookup_duration_ms",
        "End-to-end DramStore lookup duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_lookup_task_queue_duration_ms",
        "DramStore lookup task queue duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "dramstore_lookup_task_to_request_duration_ms",
        "DramStore lookup duration from task admission through request construction (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "dramstore_lookup_request_duration_ms",
        "DramStore lookup request duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_lookup_request_queue_duration_ms",
        "DramStore lookup request NodeScheduler queue duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "dramstore_lookup_request_pending_duration_ms",
        "DramStore lookup request NodeActor pending duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_lookup_request_setup_duration_ms",
        "DramStore lookup request successful setup duration including reply-slot allocation and encoding (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "dramstore_lookup_request_transport_queue_duration_ms",
        "DramStore lookup request TransportExecutor queue duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "dramstore_lookup_request_transport_send_duration_ms",
        "DramStore lookup request TCP send duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000],
    ),
    (
        "dramstore_lookup_request_remote_duration_ms",
        "DramStore lookup request remote processing and reply duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_dump_duration_ms",
        "End-to-end DramStore dump duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_dump_task_queue_duration_ms",
        "DramStore dump task queue duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "dramstore_dump_task_to_request_duration_ms",
        "DramStore dump duration from task admission through request construction (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "dramstore_dump_request_duration_ms",
        "DramStore dump request duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_dump_request_queue_duration_ms",
        "DramStore dump request NodeScheduler queue duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "dramstore_dump_request_pending_duration_ms",
        "DramStore dump request NodeActor pending duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_dump_request_setup_duration_ms",
        "DramStore dump request successful setup duration including reply-slot allocation and encoding (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "dramstore_dump_request_transport_queue_duration_ms",
        "DramStore dump request TransportExecutor queue duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "dramstore_dump_request_transport_send_duration_ms",
        "DramStore dump request TCP send duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000],
    ),
    (
        "dramstore_dump_request_remote_duration_ms",
        "DramStore dump request remote processing and reply duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_load_duration_ms",
        "End-to-end DramStore load duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_load_task_queue_duration_ms",
        "DramStore load task queue duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "dramstore_load_task_to_request_duration_ms",
        "DramStore load duration from task admission through request construction (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "dramstore_load_request_duration_ms",
        "DramStore load request duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_load_request_queue_duration_ms",
        "DramStore load request NodeScheduler queue duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "dramstore_load_request_pending_duration_ms",
        "DramStore load request NodeActor pending duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_load_request_setup_duration_ms",
        "DramStore load request successful setup duration including reply-slot allocation and encoding (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    (
        "dramstore_load_request_transport_queue_duration_ms",
        "DramStore load request TransportExecutor queue duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "dramstore_load_request_transport_send_duration_ms",
        "DramStore load request TCP send duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000],
    ),
    (
        "dramstore_load_request_remote_duration_ms",
        "DramStore load request remote processing and reply duration (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "dramstore_dump_prerequisite_duration_ms",
        "DUMP prerequisite event wait before task admission (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
    ),
    # -- DramPool server observability ----------------------------------------
    (
        "drampool_dump_prepare_duration_ms",
        "DUMP local preparation duration per batch: StoreBegin per entry, buffer allocation, eviction retries, and transfer submission (ms, successful path only; split into dump_metadata and dump_submit)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "drampool_dump_metadata_duration_ms",
        "DUMP metadata-processing segment per batch: StoreBegin per entry, buffer allocation, eviction retries, and transfer-item building, excluding the ExecuteAsync submission (ms, successful path only)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "drampool_dump_submit_duration_ms",
        "DUMP data-transfer ExecuteAsync submission duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "drampool_load_prepare_duration_ms",
        "LOAD local preparation duration per batch: LoadBegin per entry, length validation, and transfer submission (ms, successful path only; split into load_metadata and load_submit)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "drampool_load_metadata_duration_ms",
        "LOAD metadata-processing segment per batch: LoadBegin per entry, length validation, and transfer-item building, excluding the ExecuteAsync submission (ms, successful path only)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "drampool_load_submit_duration_ms",
        "LOAD data-transfer ExecuteAsync submission duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "drampool_lookup_scan_duration_ms",
        "Per-batch LOOKUP metadata scan duration: per-entry existence checks plus result filling (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "drampool_dump_transfer_duration_ms",
        "DUMP data transfer duration from ExecuteAsync return to terminal-state observation, including HiXL transfer, polling delay, and GetStatus (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "drampool_load_transfer_duration_ms",
        "LOAD data transfer duration from ExecuteAsync return to terminal-state observation, including HiXL transfer, polling delay, and GetStatus (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "drampool_get_status_duration_ms",
        "GetStatus() execution duration when the Poller queries data or response transfers (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "drampool_response_submit_duration_ms",
        "Response write-back ExecuteAsync submission duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "drampool_response_rtt_ms",
        "Response round-trip duration from response-transfer ExecuteAsync return to write-back completion in client memory, including polling delay and GetStatus but excluding the submission itself (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "drampool_metadata_storeend_duration_ms",
        "Per-entry StoreEnd settlement duration after DUMP transfer completion (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "drampool_metadata_loadend_duration_ms",
        "Per-entry LoadEnd reference-release duration (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "drampool_metadata_evict_gc_duration_ms",
        "Duration of one background GC eviction sweep across all shards (ms)",
        [1, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000],
    ),
    (
        "drampool_queue_request_enqueue_wait_ms",
        "Per-request wait from preparation to successful requestQueue TryPush, including full-queue retries (ms)",
        [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500],
    ),
    (
        "drampool_queue_request_residence_ms",
        "Per-request residence in requestQueue from the successful TryPush to the TaskWorker dequeue, excluding the TryPush wait (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "drampool_dump_batch_total_duration_ms",
        "End-to-end DUMP batch duration across the full server-side request lifecycle: from requestQueue push to response-transfer terminal state, or the record leaving the Poller on a permanent response failure (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "drampool_load_batch_total_duration_ms",
        "End-to-end LOAD batch duration across the full server-side request lifecycle: from requestQueue push to response-transfer terminal state, or the record leaving the Poller on a permanent response failure (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
    (
        "drampool_lookup_batch_total_duration_ms",
        "End-to-end LOOKUP batch duration across the full server-side request lifecycle: from requestQueue push to response-transfer terminal state, or the record leaving the Poller on a permanent response failure (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    ),
]

# Bucket layouts for multimodal EC item payload bytes (64 KiB .. 128 MiB) and
# chunk counts per item.
_EC_ITEM_BYTES_BUCKETS = [
    65536, 262144, 524288, 1048576, 2097152, 4194304,
    8388608, 16777216, 33554432, 67108864, 134217728,
]
_EC_ITEM_CHUNKS_BUCKETS = [1, 2, 4, 8, 16, 32, 64, 128, 256]

_CONNECTOR_INTERFACE_DURATION_BUCKETS = [
    0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000,
    2000, 5000, 10000,
]

_CONNECTOR_HISTOGRAM_METRICS = [
    (
        "save_duration",
        "Time from UCM connector wait_for_save entry to async dump task completion (ms)",
        [0, 50, 100, 150, 200, 250, 300, 350, 400, 550, 600, 750, 800, 850, 900, 950, 1000],
    ),
    (
        "save_completion_wait_duration",
        "Time spent blocked while confirming async UCM connector dump completion (ms)",
        [0, 1, 2, 5, 10, 20, 50, 100, 150, 200, 250, 300, 350, 400, 550, 600, 750, 800, 850, 900, 950, 1000],
    ),
    (
        "interval_lookup_hit_rates",
        "Hit rates of ucm lookup requests",
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    ),
    *[
        (
            f"connector_{method}_duration_ms",
            f"Wall-clock duration of UCMConnector.{method} invoked by vLLM (ms)",
            _CONNECTOR_INTERFACE_DURATION_BUCKETS,
        )
        for method in _CONNECTOR_INTERFACE_METHODS
    ],
    (
        "layerwise_layer_load_duration_ms",
        "Layerwise per-layer wall-clock time from layer load start to wait_for_layer_load return (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000],
    ),
    (
        "layerwise_batch_load_duration_sum_ms",
        "Sum of per-layer load durations within one Layerwise batch (ms)",
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000],
    ),
    (
        "layerwise_batch_load_wait_duration_sum_ms",
        "Sum of per-layer blocking wait_for_layer_load durations within one Layerwise batch (ms)",
        _DURATION_MS_BUCKETS,
    ),
    # -- Multimodal Encoder Cache (EC) connector observability ----------------
    (
        "ec_lookup_duration_ms",
        "UCM EC scheduler store lookup wall-clock duration (ms)",
        _DURATION_MS_BUCKETS,
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_epd_wait_duration_ms",
        "EPD consumer per-request wait duration from first store miss until ready, fallback, or timeout (ms)",
        _DURATION_MS_BUCKETS,
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_item_bytes",
        "Effective tensor payload byte size distribution per registered encoder-cache item",
        _EC_ITEM_BYTES_BUCKETS,
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_item_chunks",
        "Fixed-size chunk count distribution per registered encoder-cache item",
        _EC_ITEM_CHUNKS_BUCKETS,
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_load_duration_ms",
        "UCM EC worker per-step start_load_caches end-to-end duration (ms)",
        _DURATION_MS_BUCKETS,
        {"vllm_connector_enabled": False},
    ),
    (
        "ec_save_duration_ms",
        "UCM EC worker per-item save duration from submit_save to wait/poll completion (ms)",
        _DURATION_MS_BUCKETS,
        {"vllm_connector_enabled": False},
    ),
]


def _metric(name: str, documentation: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "documentation": documentation, **extra}


def _histogram_metric(
    name: str, documentation: str, buckets: list[int | float], **extra: Any
) -> dict[str, Any]:
    return _metric(name, documentation, buckets=buckets, **extra)


_STORE_METRIC_DEFINITIONS: dict[str, Any] = {
    "counter": [
        _metric(name, documentation, **(extra[0] if extra else {}))
        for name, documentation, *extra in _STORE_COUNTER_METRICS
    ],
    "gauge": [
        _metric(name, documentation, **extra)
        for name, documentation, extra in _STORE_GAUGE_METRICS
    ],
    "histogram": [
        _histogram_metric(name, documentation, buckets, **(extra[0] if extra else {}))
        for name, documentation, buckets, *extra in _STORE_HISTOGRAM_METRICS
    ],
}


_CONNECTOR_METRIC_DEFINITIONS: dict[str, Any] = {
    "counter": [
        _metric(name, documentation, **(extra[0] if extra else {}))
        for name, documentation, *extra in _CONNECTOR_COUNTER_METRICS
    ],
    "gauge": [
        _metric(name, documentation, **extra)
        for name, documentation, extra in _CONNECTOR_GAUGE_METRICS
    ],
    "histogram": [
        _histogram_metric(name, documentation, buckets, **(extra[0] if extra else {}))
        for name, documentation, buckets, *extra in _CONNECTOR_HISTOGRAM_METRICS
    ],
}


DEFAULT_METRICS_CONFIG: dict[str, Any] = {
    "log_interval": 5,
    "vllm_connector_prefix": "ucm:",
    "consumers": {"vllm_connector": True},
    **{
        kind: store_metrics + _CONNECTOR_METRIC_DEFINITIONS[kind]
        for kind, store_metrics in _STORE_METRIC_DEFINITIONS.items()
    },
}


_LINKER_METRIC_DEFINITIONS: dict[str, list[dict[str, Any]]] = {
    "counter": [
        _metric(
            "linker_adapter_load_requests_total",
            "Direct Linker Store read attempts, including submission failures",
        ),
        _metric(
            "linker_adapter_load_bytes_total",
            "Direct Linker Store read bytes in successfully completed tasks",
        ),
        _metric(
            "linker_adapter_load_submit_errors_total",
            "Direct Linker Store read submission failures",
        ),
        _metric(
            "linker_adapter_load_wait_errors_total",
            "Direct Linker Store read completion wait failures",
        ),
        _metric(
            "linker_adapter_dump_requests_total",
            "Direct Linker Store write attempts, including submission failures",
        ),
        _metric(
            "linker_adapter_dump_bytes_total",
            "Direct Linker Store write bytes in successfully completed tasks",
        ),
        _metric(
            "linker_adapter_dump_submit_errors_total",
            "Direct Linker Store write submission failures",
        ),
        _metric(
            "linker_adapter_dump_wait_errors_total",
            "Direct Linker Store write completion wait failures",
        ),
        _metric(
            "linker_lookup_requests_total",
            "SGLang linker: Owner lookup attempts; excludes neutral non-owner responses",
        ),
        _metric(
            "linker_lookup_errors_total",
            "SGLang linker: Failed owner lookup attempts",
        ),
        _metric(
            "linker_lookup_query_pages_total",
            "SGLang linker: Full requested KV pages on successful owner lookups, including resumed prefixes; repeated lookups count again",
        ),
        _metric(
            "linker_lookup_hit_pages_total",
            "SGLang linker: Maximum locally restorable KV page boundary on successful owner lookups; before cross-rank intersection, not final token reuse",
        ),
        _metric(
            "linker_lookup_resumed_total",
            "SGLang linker: Owner lookup attempts with a previous hit boundary",
        ),
        _metric(
            "linker_lookup_fallback_total",
            "SGLang linker: Per-group prefix probes restarted at page zero after the cached boundary disappeared",
        ),
        _metric(
            "linker_lookup_skipped_total",
            "SGLang linker: Neutral lookup responses on non-owner ranks; not actual storage hits",
        ),
        _metric(
            "linker_load_requests_total",
            "SGLang linker: Requests accepted into the scheduler's pending load set",
        ),
        _metric(
            "linker_load_cancelled_requests_total",
            "SGLang linker: Pending requests removed by cancellation or reset before batching",
        ),
        _metric(
            "linker_load_ready_layers_total",
            "SGLang linker: Logical layers published ready across load batches; not physical Store tasks",
        ),
        _metric(
            "linker_offload_skipped_total",
            "SGLang linker: Offload calls acknowledged on non-owner ranks without storage I/O",
        ),
        _metric(
            "linker_load_check_errors_total",
            "SGLang linker: Physical load tasks with a Check failure; counted separately from Wait failures",
        ),
        _metric(
            "linker_dump_check_errors_total",
            "SGLang linker: Physical dump tasks with a Check failure; counted separately from Wait failures",
        ),
        _metric(
            "linker_load_operations_total",
            "SGLang linker: Enqueued load batches",
        ),
        _metric(
            "linker_load_started_total",
            "SGLang linker: Dequeued load batches, before event synchronization and preparation",
        ),
        _metric(
            "linker_load_completed_total",
            "SGLang linker: Finished load batches, including failures; before ordered publication",
        ),
        _metric(
            "linker_load_errors_total",
            "SGLang linker: Failed load batches, including preparation, submission and completion errors",
        ),
        _metric(
            "linker_prefetch_operations_total",
            "SGLang linker: Enqueued prefetch batches",
        ),
        _metric(
            "linker_prefetch_started_total",
            "SGLang linker: Dequeued prefetch batches, before event synchronization and preparation",
        ),
        _metric(
            "linker_prefetch_completed_total",
            "SGLang linker: Finished prefetch batches, including failures; before ordered publication",
        ),
        _metric(
            "linker_prefetch_errors_total",
            "SGLang linker: Failed prefetch batches, including preparation, submission and completion errors",
        ),
        _metric(
            "linker_offload_operations_total",
            "SGLang linker: Enqueued owner offload nodes",
        ),
        _metric(
            "linker_offload_started_total",
            "SGLang linker: Dequeued owner offload nodes, before event synchronization and preparation",
        ),
        _metric(
            "linker_offload_completed_total",
            "SGLang linker: Finished owner offload nodes, including failures; before ordered publication",
        ),
        _metric(
            "linker_offload_errors_total",
            "SGLang linker: Failed owner offload nodes, including preparation, submission and completion errors",
        ),
    ],
    "histogram": [
        _histogram_metric(
            "linker_adapter_load_pages",
            "Direct Linker Store read pages in successful tasks, per submitted layer or pool task",
            [1, 5, 10, 50, 100, 128, 256, 512],
        ),
        _histogram_metric(
            "linker_adapter_dump_pages",
            "Direct Linker Store write pages in successful tasks, per submitted layer or pool task",
            [1, 5, 10, 50, 100, 128, 256, 512],
        ),
        _histogram_metric(
            "linker_load_layer_duration_ms",
            "Per logical layer submission through worker wait and cleanup, including failures and ordered-reaping delay (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_load_queue_duration_ms",
            "SGLang linker load: Enqueue to worker dequeue time; excludes scheduler pending-load residence (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_load_duration_ms",
            "SGLang linker load: Enqueue to worker completion time including queueing, preparation and failures; excludes ordered-publication delay and downstream background persistence (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_prefetch_queue_duration_ms",
            "SGLang linker prefetch: Enqueue to worker dequeue time; excludes scheduler pending-load residence (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_prefetch_duration_ms",
            "SGLang linker prefetch: Enqueue to worker completion time including queueing, preparation and failures; excludes ordered-publication delay and downstream background persistence (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_offload_queue_duration_ms",
            "SGLang linker offload: Enqueue to worker dequeue time; excludes scheduler pending-load residence (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_offload_duration_ms",
            "SGLang linker offload: Enqueue to worker completion time including queueing, preparation and failures; excludes ordered-publication delay and downstream background persistence (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_interface_finish_layer_wise_loading_duration_ms",
            "Synchronous linker.finish_layer_wise_loading call duration including failures; not asynchronous I/O latency (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_interface_load_duration_ms",
            "Synchronous linker.load call duration including failures; not asynchronous I/O latency (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_interface_lookup_duration_ms",
            "linker.lookup execution time on the scheduler or worker, including failures and excluding queue wait (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_interface_offload_duration_ms",
            "Synchronous linker.offload call duration including failures; not asynchronous I/O latency (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_interface_start_layer_wise_loading_duration_ms",
            "Synchronous linker.start_layer_wise_loading call duration including failures; not asynchronous I/O latency (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_adapter_interface_prepare_load_duration_ms",
            "Synchronous adapter.prepare_load call duration including failures; not asynchronous I/O latency (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_adapter_interface_register_device_pools_duration_ms",
            "Synchronous adapter.register_device_pools call duration including failures; not asynchronous I/O latency (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_adapter_interface_submit_offload_duration_ms",
            "Synchronous adapter.submit_offload call duration including failures; not asynchronous I/O latency (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_adapter_interface_submit_prepared_load_layer_duration_ms",
            "Synchronous adapter.submit_prepared_load_layer call duration including failures; not asynchronous I/O latency (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_load_indices_sync_duration_ms",
            "Load worker wall time waiting for indices readiness, including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_prefetch_prepare_duration_ms",
            "Prefetch worker preparation wall-clock duration including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_load_prepare_duration_ms",
            "Linker load worker preparation time, including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_offload_prepare_duration_ms",
            "Linker offload worker preparation time, including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "linker_offload_io_duration_ms",
            "Linker offload worker time from Store submission to completion handling, including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
    ],
}


_HICACHE_METRIC_DEFINITIONS: dict[str, list[dict[str, Any]]] = {
    "counter": [
        _metric(
            "hicache_load_requests_total",
            "HiCache Store read attempts, including submission failures",
        ),
        _metric(
            "hicache_load_bytes_total",
            "HiCache Store read bytes in successfully completed tasks",
        ),
        _metric(
            "hicache_load_submit_errors_total",
            "HiCache Store read submission failures",
        ),
        _metric(
            "hicache_load_wait_errors_total",
            "HiCache Store read completion wait failures",
        ),
        _metric(
            "hicache_dump_requests_total",
            "HiCache Store write attempts, including submission failures",
        ),
        _metric(
            "hicache_dump_bytes_total",
            "HiCache Store write bytes in successfully completed tasks",
        ),
        _metric(
            "hicache_dump_submit_errors_total",
            "HiCache Store write submission failures",
        ),
        _metric(
            "hicache_dump_wait_errors_total",
            "HiCache Store write completion wait failures",
        ),
    ],
    "histogram": [
        _histogram_metric(
            "hicache_load_pages",
            "HiCache Store read pages in successful tasks, per submitted v1 batch or v2 pool task",
            [1, 5, 10, 50, 100, 128, 256, 512],
        ),
        _histogram_metric(
            "hicache_load_duration_ms",
            "HiCache Store read duration from submission through wait, including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "hicache_load_bandwidth_gbps",
            "HiCache Store read bandwidth per successful task (decimal GB/s)",
            [0.1, 0.5, 1, 5, 10, 20, 50, 100],
        ),
        _histogram_metric(
            "hicache_dump_pages",
            "HiCache Store write pages in successful tasks, per submitted v1 batch or v2 pool task",
            [1, 5, 10, 50, 100, 128, 256, 512],
        ),
        _histogram_metric(
            "hicache_dump_duration_ms",
            "HiCache Store write duration from submission through wait, including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "hicache_dump_bandwidth_gbps",
            "HiCache Store write bandwidth per successful task (decimal GB/s)",
            [0.1, 0.5, 1, 5, 10, 20, 50, 100],
        ),
        _histogram_metric(
            "hicache_interface_batch_get_v1_duration_ms",
            "HiCache batch_get_v1 synchronous call duration including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "hicache_interface_batch_set_v1_duration_ms",
            "HiCache batch_set_v1 synchronous call duration including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "hicache_interface_batch_get_v2_duration_ms",
            "HiCache batch_get_v2 synchronous call duration including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "hicache_interface_batch_set_v2_duration_ms",
            "HiCache batch_set_v2 synchronous call duration including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "hicache_interface_batch_exists_v2_duration_ms",
            "HiCache batch_exists_v2 synchronous call duration including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "hicache_interface_batch_exists_duration_ms",
            "HiCache batch_exists synchronous call duration including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "hicache_interface_exists_duration_ms",
            "HiCache exists synchronous call duration including failures (ms)",
            [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000],
        ),
        _histogram_metric(
            "hicache_storage_prefetch_wait_seconds",
            "Completed scheduler-observed L3 prefetch wait before first forward, for requests that waited (seconds)",
            [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10],
        ),
    ],
}


# Preserve the SGLang multiprocess export names for shared KV metrics.
_SGLANG_STORE_METRIC_DEFINITIONS = deepcopy(_STORE_METRIC_DEFINITIONS)
for definitions in _SGLANG_STORE_METRIC_DEFINITIONS.values():
    for definition in definitions:
        if str(definition.get("prometheus_name", "")).startswith("kv:"):
            definition.pop("prometheus_name")

DEFAULT_SGLANG_LINKER_METRICS_CONFIG: dict[str, Any] = {
    "log_interval": 5,
    "multiproc_prefix": "ucm:",
    "consumers": {"multiproc": True, "vllm_connector": False},
    **{
        kind: store_metrics + _LINKER_METRIC_DEFINITIONS.get(kind, [])
        for kind, store_metrics in _SGLANG_STORE_METRIC_DEFINITIONS.items()
    },
}

DEFAULT_SGLANG_HICACHE_METRICS_CONFIG: dict[str, Any] = {
    "log_interval": 5,
    "multiproc_prefix": "ucm:",
    "consumers": {"multiproc": True, "vllm_connector": False},
    **{
        kind: store_metrics + _HICACHE_METRIC_DEFINITIONS.get(kind, [])
        for kind, store_metrics in _SGLANG_STORE_METRIC_DEFINITIONS.items()
    },
}

_DEFAULT_SGLANG_METRICS_CONFIGS = {
    "linker": DEFAULT_SGLANG_LINKER_METRICS_CONFIG,
    "hicache": DEFAULT_SGLANG_HICACHE_METRICS_CONFIG,
}


def get_default_metrics_config() -> dict[str, Any]:
    return deepcopy(DEFAULT_METRICS_CONFIG)


def get_default_sglang_metrics_config(integration: str) -> dict[str, Any]:
    try:
        config = _DEFAULT_SGLANG_METRICS_CONFIGS[integration]
    except KeyError:
        raise ValueError(f"Unknown SGLang metrics integration: {integration}") from None
    return deepcopy(config)
