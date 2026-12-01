# -*- coding: utf-8 -*-
#
# MIT License
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""Scheduler-side control plane and admission policies for UCM EC connector."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
)

from ucm.integration.vllm.ec.common import (
    ECItemKey,
    ECLoadSpec,
    EncoderCacheLayoutError,
    UCMECConfig,
    UCMECConnectorMetadata,
    UCMECWorkerMetadata,
)
from ucm.integration.vllm.ec.store_adapter import UCMStoreV1Adapter
from ucm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

EncoderCacheQuery = Callable[["Request", int], int | None]


@dataclass(slots=True)
class _SharedItemEntry:
    key: ECItemKey
    ref_count: int = 0


@dataclass(slots=True)
class _RequestRecord:
    processed_feature_count: int = 0
    item_keys: dict[str, ECItemKey] = field(default_factory=dict)
    hit_identifiers: set[str] = field(default_factory=set)


@dataclass(slots=True)
class _EPDRequestState:
    store_visible_ids: set[str] = field(default_factory=set)
    local_fallback_inputs: dict[str, tuple[int, ...]] = field(
        default_factory=dict
    )
    wait_started_at: float | None = None
    next_lookup_at: float = 0.0


class DirectCachePolicy:
    """Ordinary external-cache admission policy (non-EPD)."""

    def __init__(self, store: UCMStoreV1Adapter) -> None:
        self._store = store

    def ensure_available(
        self,
        request: Request,
        num_computed_tokens: int,
        item_keys: dict[str, ECItemKey],
        is_locally_cached: Callable[[int], bool],
    ) -> bool:
        del request, num_computed_tokens, item_keys, is_locally_cached
        return True

    def has_cache_item(self, identifier: str, key: ECItemKey) -> bool:
        del identifier
        return self._store.has_item(key)

    def is_local_fallback(self, req_id: str, identifier: str) -> bool:
        del req_id, identifier
        return False

    def take_unavailable_requests(self) -> set[str]:
        return set()

    def on_step_end(self) -> None:
        return

    def on_request_finished(self, req_id: str) -> None:
        del req_id

    def reset(self) -> None:
        return


class EPDPolicy:
    """EPD visibility-gating policy with local fallback and graceful failure."""

    def __init__(
        self,
        store: UCMStoreV1Adapter,
        resolver: PlaceholderMetadataResolver,
        *,
        timeout_s: float,
        poll_interval_s: float,
        is_consumer: bool,
    ) -> None:
        self._store = store
        self._resolver = resolver
        self._timeout_s = timeout_s
        self._poll_interval_s = poll_interval_s
        self._is_consumer = is_consumer
        self._req_states: dict[str, _EPDRequestState] = {}
        self._active_req_id: str | None = None
        self._pending_unavailable: set[str] = set()
        self._failed_reqs: set[str] = set()

    def _has_encoder_input(self, feature: Any) -> bool:
        has_fn = getattr(self._resolver, "has_encoder_input", None)
        if has_fn is not None:
            return bool(has_fn(feature))
        data = getattr(feature, "data", None)
        if not data:
            return False
        metadata = self._resolver.fields_for(feature.modality)
        return any(
            value.data is not None
            for key, value in data.items()
            if key not in metadata
        )

    def _try_local_fallback(
        self,
        request: Request,
        state: _EPDRequestState,
        identifier: str,
        indices: list[int],
    ) -> bool:
        if not all(
            self._has_encoder_input(request.mm_features[i]) for i in indices
        ):
            return False
        state.local_fallback_inputs[identifier] = tuple(indices)
        logger.warning(
            "EC local input fallback: request=%s, identifier=%s",
            request.request_id,
            identifier,
        )
        return True

    def _mark_unavailable(
        self, req_id: str, state: _EPDRequestState
    ) -> None:
        state.wait_started_at = None
        state.next_lookup_at = 0.0
        self._pending_unavailable.add(req_id)
        self._failed_reqs.add(req_id)

    def ensure_available(
        self,
        request: Request,
        num_computed_tokens: int,
        item_keys: dict[str, ECItemKey],
        is_locally_cached: Callable[[int], bool],
    ) -> bool:
        self._active_req_id = None
        if not self._is_consumer:
            return True
        if not request.mm_features:
            self._active_req_id = request.request_id
            return True

        req_id = request.request_id
        if req_id in self._failed_reqs:
            return False

        state = self._req_states.setdefault(req_id, _EPDRequestState())
        pending_ids: dict[str, list[int]] = {}
        local_occurrences = 0
        for index, feature in enumerate(request.mm_features):
            if (
                feature.mm_position.offset + feature.mm_position.length
                <= num_computed_tokens
            ):
                continue
            identifier = feature.identifier
            if is_locally_cached(index):
                local_occurrences += 1
            elif identifier not in state.store_visible_ids:
                pending_ids.setdefault(identifier, []).append(index)

        for identifier, indices in list(pending_ids.items()):
            if identifier not in state.local_fallback_inputs:
                continue
            if all(
                self._has_encoder_input(request.mm_features[i])
                for i in indices
            ):
                state.local_fallback_inputs[identifier] = tuple(indices)
                del pending_ids[identifier]
            else:
                del state.local_fallback_inputs[identifier]

        if local_occurrences:
            logger.debug(
                "EC local cache reuse: request=%s, occurrences=%d",
                req_id,
                local_occurrences,
            )

        if not pending_ids:
            state.wait_started_at = None
            state.next_lookup_at = 0.0
            self._active_req_id = req_id
            return True

        now = time.monotonic()
        if (
            state.wait_started_at is not None
            and now - state.wait_started_at >= self._timeout_s
        ):
            for identifier, indices in pending_ids.items():
                if not self._try_local_fallback(
                    request, state, identifier, indices
                ):
                    logger.error(
                        "Timed out waiting for encoder cache visibility for "
                        "request %r (identifier=%s); marking unavailable.",
                        req_id,
                        identifier,
                    )
                    self._mark_unavailable(req_id, state)
                    return False
            state.wait_started_at = None
            state.next_lookup_at = 0.0
            self._active_req_id = req_id
            return True

        if now < state.next_lookup_at:
            return False

        for identifier, indices in pending_ids.items():
            key = item_keys[identifier]
            try:
                found = self._store.has_item(key)
            except Exception:
                if self._try_local_fallback(
                    request, state, identifier, indices
                ):
                    continue
                logger.exception(
                    "Store lookup failed for request %r (identifier=%s) "
                    "without local encoder input; marking unavailable.",
                    req_id,
                    identifier,
                )
                self._mark_unavailable(req_id, state)
                return False
            if not found:
                if state.wait_started_at is None:
                    state.wait_started_at = now
                state.next_lookup_at = now + self._poll_interval_s
                return False
            state.store_visible_ids.add(identifier)

        state.wait_started_at = None
        state.next_lookup_at = 0.0
        self._active_req_id = req_id
        return True

    def has_cache_item(self, identifier: str, key: ECItemKey) -> bool:
        del key
        if self._active_req_id is None:
            return False
        state = self._req_states.get(self._active_req_id)
        if state is None:
            return False
        return identifier not in state.local_fallback_inputs

    def is_local_fallback(self, req_id: str, identifier: str) -> bool:
        state = self._req_states.get(req_id)
        return state is not None and identifier in state.local_fallback_inputs

    def take_unavailable_requests(self) -> set[str]:
        if not self._pending_unavailable:
            return set()
        unavailable = self._pending_unavailable
        self._pending_unavailable = set()
        return unavailable

    def on_step_end(self) -> None:
        self._active_req_id = None

    def on_request_finished(self, req_id: str) -> None:
        self._req_states.pop(req_id, None)
        self._pending_unavailable.discard(req_id)
        self._failed_reqs.discard(req_id)
        if self._active_req_id == req_id:
            self._active_req_id = None

    def reset(self) -> None:
        self._req_states.clear()
        self._active_req_id = None
        self._pending_unavailable.clear()
        self._failed_reqs.clear()


class ECScheduler:
    """Scheduler-process delegate managing EC admission, metadata, and lifecycle."""

    def __init__(
        self,
        config: UCMECConfig,
        vllm_config: VllmConfig,
        store: UCMStoreV1Adapter,
        *,
        is_producer: bool,
        is_consumer: bool,
        resolver: PlaceholderMetadataResolver | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._is_producer = is_producer
        self._is_consumer = is_consumer
        self._encoder_cache_query: EncoderCacheQuery | None = None

        self._resolver: PlaceholderMetadataResolver | None = None
        if config.enable_epd_disaggregate:
            self._resolver = (
                resolver
                if resolver is not None
                else PlaceholderMetadataResolver(vllm_config.model_config)
            )
            self._policy: DirectCachePolicy | EPDPolicy = EPDPolicy(
                store=store,
                resolver=self._resolver,
                timeout_s=config.epd_timeout_s,
                poll_interval_s=config.epd_poll_interval_s,
                is_consumer=is_consumer,
            )
        else:
            self._policy = DirectCachePolicy(store=store)

        self._req_records: dict[str, _RequestRecord] = {}
        self._active_items: dict[str, _SharedItemEntry] = {}
        self._step_verified_hits: set[str] = set()
        self._pending_loads: dict[str, ECLoadSpec] = {}

    def bind_encoder_cache_query(self, query: EncoderCacheQuery) -> None:
        self._encoder_cache_query = query

    def _is_locally_cached(self, request: Request, index: int) -> bool:
        if self._encoder_cache_query is None:
            return False
        cached_embeds = self._encoder_cache_query(request, index)
        return cached_embeds is not None and cached_embeds == int(
            request.get_num_encoder_embeds(index)
        )

    def _register_request(self, request: Request) -> _RequestRecord:
        req_id = request.request_id
        record = self._req_records.get(req_id)
        if record is None:
            record = _RequestRecord()

        num_features = len(request.mm_features)
        if num_features < record.processed_feature_count:
            raise EncoderCacheLayoutError(
                f"Encoder features cannot be removed from request {req_id!r}."
            )
        if num_features == record.processed_feature_count:
            self._req_records.setdefault(req_id, record)
            return record

        new_keys: dict[str, ECItemKey] = {}
        for index in range(record.processed_feature_count, num_features):
            feature = request.mm_features[index]
            identifier = feature.identifier
            num_embeds = int(request.get_num_encoder_embeds(index))

            existing = (
                record.item_keys.get(identifier) or new_keys.get(identifier)
            )
            seen_in_request = existing is not None
            if existing is None:
                shared = self._active_items.get(identifier)
                if shared is not None:
                    existing = shared.key

            if existing is None:
                existing = self._store.make_item_key(identifier, num_embeds)
            elif existing.num_embeds != num_embeds:
                scope = (
                    f"within request {req_id!r}"
                    if seen_in_request
                    else "across active requests"
                )
                raise EncoderCacheLayoutError(
                    f"Identifier {identifier!r} has inconsistent row counts "
                    f"{scope}: {existing.num_embeds} and {num_embeds}."
                )

            if not seen_in_request:
                new_keys[identifier] = existing

        for identifier, key in new_keys.items():
            entry = self._active_items.get(identifier)
            if entry is None:
                entry = _SharedItemEntry(key=key)
                self._active_items[identifier] = entry
            entry.ref_count += 1
            record.item_keys[identifier] = key

        record.processed_feature_count = num_features
        self._req_records[req_id] = record
        return record

    def on_new_request(self, request: Request) -> None:
        self._register_request(request)

    def ensure_cache_available(
        self, request: Request, num_computed_tokens: int
    ) -> bool:
        record = self._register_request(request)
        return self._policy.ensure_available(
            request,
            num_computed_tokens,
            record.item_keys,
            lambda idx: self._is_locally_cached(request, idx),
        )

    def has_cache_item(self, identifier: str) -> bool:
        if not self._is_consumer:
            return False
        entry = self._active_items.get(identifier)
        if entry is None:
            return False
        hit = self._policy.has_cache_item(identifier, entry.key)
        if hit:
            self._step_verified_hits.add(identifier)
        return hit

    def update_state_after_alloc(self, request: Request, index: int) -> None:
        if not self._is_consumer:
            return
        identifier = request.mm_features[index].identifier
        if self._policy.is_local_fallback(request.request_id, identifier):
            return
        if identifier not in self._step_verified_hits:
            return

        record = self._req_records.get(request.request_id)
        if record is not None:
            record.hit_identifiers.add(identifier)
        if identifier in self._pending_loads:
            return

        entry = self._active_items.get(identifier)
        if entry is None:
            return
        self._pending_loads[identifier] = ECLoadSpec(
            num_embeds=entry.key.num_embeds,
            chunk_ids=entry.key.chunk_ids,
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMECConnectorMetadata:
        needed_identifiers: set[str] = set()
        for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            if num_tokens > 0 and (
                record := self._req_records.get(req_id)
            ) is not None:
                needed_identifiers.update(record.item_keys)

        freed_identifiers = set(scheduler_output.free_encoder_mm_hashes)
        loads = {
            identifier: spec
            for identifier, spec in self._pending_loads.items()
            if identifier in needed_identifiers
            and identifier not in freed_identifiers
        }
        save_identifiers: tuple[str, ...] = ()
        if self._config.enable_epd_disaggregate and self._is_producer:
            save_identifiers = tuple(
                sorted(needed_identifiers - freed_identifiers)
            )

        self._pending_loads = {}
        self._step_verified_hits.clear()
        self._policy.on_step_end()
        return UCMECConnectorMetadata(
            loads=loads, save_identifiers=save_identifiers
        )

    def update_connector_output(
        self, connector_output: ECConnectorOutput
    ) -> None:
        worker_meta = getattr(
            connector_output, "ec_connector_worker_meta", None
        )
        if not isinstance(worker_meta, UCMECWorkerMetadata):
            return
        if worker_meta.failed_load_ids:
            logger.warning(
                "Worker reported EC load failures: %s",
                sorted(worker_meta.failed_load_ids),
            )
        if worker_meta.failed_save_ids:
            logger.warning(
                "Worker reported EC save failures: %s",
                sorted(worker_meta.failed_save_ids),
            )

    def take_unavailable_requests(self) -> set[str]:
        return self._policy.take_unavailable_requests()

    def request_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        transfer_params: dict[str, Any] | None = None
        if self._config.enable_epd_disaggregate and self._is_producer:
            assert self._resolver is not None
            transfer_params = (
                collect_ec_item_metadata(request.mm_features, self._resolver)
                or None
            )

        req_id = request.request_id
        self._policy.on_request_finished(req_id)
        record = self._req_records.pop(req_id, None)
        if record is None:
            return False, transfer_params

        if self._is_consumer:
            message = (
                "EC request external load selections: req=%s, mm_items=%d, "
                "selected_total=%d"
                if self._config.enable_epd_disaggregate
                else "EC request cache hits: req=%s, mm_items=%d, hits_total=%d"
            )
            logger.info(
                message,
                req_id,
                len(record.item_keys),
                len(record.hit_identifiers),
            )

        for identifier in record.item_keys:
            entry = self._active_items.get(identifier)
            if entry is None:
                continue
            entry.ref_count -= 1
            if entry.ref_count <= 0:
                del self._active_items[identifier]

        return False, transfer_params

    def reset(self) -> None:
        self._pending_loads.clear()
        self._step_verified_hits.clear()
        self._policy.reset()

    def shutdown(self) -> None:
        self.reset()
        self._req_records.clear()
        self._active_items.clear()
        self._store.close()
