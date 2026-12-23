# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Wire the shared-store backend into the SGLang 0.5.21 PD entry points."""

from contextvars import ContextVar
from functools import wraps


def apply():
    import torch
    from sglang.srt.arg_groups import choices
    from sglang.srt.disaggregation import decode, prefill, utils
    from sglang.srt.disaggregation.base import KVPoll
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers import disagg_service
    from sglang.srt.runtime_context import get_disagg, get_memory

    from . import tail_offload_patch
    from .pd_conn import (
        UcmKVArgs,
        UcmKVBootstrapServer,
        UcmKVManager,
        UcmKVReceiver,
        UcmKVSender,
    )

    original_lookup = utils.get_kv_class
    if getattr(original_lookup, "_ucm_pd", False):
        return

    backend = object.__new__(utils.TransferBackend)
    backend._name_ = "UCM"
    backend._value_ = "ucm"
    original_missing = utils.TransferBackend._missing_.__func__

    def missing(cls, value):
        return backend if value == "ucm" else original_missing(cls, value)

    utils.TransferBackend._missing_ = classmethod(missing)
    choices.add_disagg_transfer_backend_choices(["ucm"])
    constructing_queue = ContextVar("ucm_pd_constructing_queue", default=None)

    def make_args():
        queue = constructing_queue.get()
        if queue is None:
            raise RuntimeError("UCM KVArgs construction requires a PD queue")
        args = UcmKVArgs()
        args.bind_scheduler(queue.scheduler, queue.metadata_buffers)
        return args

    classes = {
        utils.KVClassType.KVARGS: make_args,
        utils.KVClassType.MANAGER: UcmKVManager,
        utils.KVClassType.SENDER: UcmKVSender,
        utils.KVClassType.RECEIVER: UcmKVReceiver,
        utils.KVClassType.BOOTSTRAP_SERVER: UcmKVBootstrapServer,
    }

    @wraps(original_lookup)
    def get_kv_class(transfer_backend, class_type):
        if transfer_backend is backend:
            return classes[class_type]
        return original_lookup(transfer_backend, class_type)

    get_kv_class._ucm_pd = True
    for module in (utils, prefill, decode, disagg_service):
        module.get_kv_class = get_kv_class

    def wrap_init(original):
        @wraps(original)
        def init_kv_manager(queue):
            if queue.transfer_backend is not backend:
                return original(queue)
            tail_offload_patch.apply()
            memory, disagg = get_memory(), get_disagg()
            if (
                not memory.enable_unified_cache_external_linker
                or memory.disable_radix_cache
            ):
                raise ValueError("UCM PD requires the external linker and radix cache")
            is_decode = disagg.disaggregation_mode == DisaggregationMode.DECODE.value
            if is_decode and (
                not disagg.disaggregation_decode_enable_radix_cache
                or memory.enable_hierarchical_cache
                or disagg.disaggregation_decode_retraction_backup == "host_pool"
                or queue.scheduler.enable_hisparse
            ):
                raise ValueError("UCM PD Decode requires the device radix cache")
            token = constructing_queue.set(queue)
            try:
                manager = original(queue)
            finally:
                constructing_queue.reset(token)
            return manager

        return init_kv_manager

    for queue_cls in (prefill.PrefillBootstrapQueue, decode.DecodePreallocQueue):
        queue_cls._init_kv_manager = wrap_init(queue_cls._init_kv_manager)

    original_create_sender = prefill.PrefillBootstrapQueue.create_sender

    @wraps(original_create_sender)
    def create_sender(queue, req, num_kv_heads):
        created = original_create_sender(queue, req, num_kv_heads)
        if created and isinstance(req.disagg_kv_sender, UcmKVSender):
            req.disagg_kv_sender.set_request(req)
        return created

    prefill.PrefillBootstrapQueue.create_sender = create_sender

    mixin = prefill.SchedulerDisaggregationPrefillMixin
    original_cache_prefill = mixin.cache_unfinished_disagg_prefill

    @wraps(original_cache_prefill)
    def cache_unfinished_disagg_prefill(scheduler, req, *, chunked=False):
        if chunked and isinstance(req.disagg_kv_sender, UcmKVSender):
            # UCM sends full pages from the store. Enqueue the normal radix
            # write-through before sending this chunk, even during prefill.
            chunked = False
        return original_cache_prefill(scheduler, req, chunked=chunked)

    mixin.cache_unfinished_disagg_prefill = cache_unfinished_disagg_prefill

    def wrap_prefill_retirement(original):
        @wraps(original)
        def retire(scheduler, req):
            result = original(scheduler, req)
            sender = getattr(req, "disagg_kv_sender", None)
            if isinstance(sender, UcmKVSender):
                sender.clear()
            return result

        return retire

    for name in (
        "release_aborted_prefill_waiting_req",
        "_retire_aborted_prefill_result",
    ):
        setattr(mixin, name, wrap_prefill_retirement(getattr(mixin, name)))

    original_poll = prefill.poll_and_all_reduce_attn_cp_tp_group

    @wraps(original_poll)
    def poll_prefill(pollers, attn_cp_cpu_group, attn_tp_cpu_group):
        polls = original_poll(pollers, attn_cp_cpu_group, attn_tp_cpu_group)
        if (
            get_disagg().disaggregation_transfer_backend != "ucm"
            or not polls
            or KVPoll.Failed not in polls
        ):
            return polls
        waiting = torch.zeros(len(polls), dtype=torch.int, device="cpu")
        for i, (poller, poll) in enumerate(zip(pollers, polls, strict=True)):
            if poll == KVPoll.Failed and isinstance(poller, UcmKVSender):
                mgr, room = poller.kv_mgr, poller.bootstrap_room
                mgr.abort_prefill(room, reason=None)
                state = mgr.prefill_rooms.get(room)
                if state is not None:
                    waiting[i] = mgr.poll_prefill(room, state) == KVPoll.Transferring
        for group in (attn_tp_cpu_group, attn_cp_cpu_group):
            if torch.distributed.get_world_size(group) > 1:
                torch.distributed.all_reduce(
                    waiting, torch.distributed.ReduceOp.MAX, group
                )
        return [
            KVPoll.Transferring if held else poll
            for poll, held in zip(polls, waiting.tolist(), strict=True)
        ]

    prefill.poll_and_all_reduce_attn_cp_tp_group = poll_prefill
