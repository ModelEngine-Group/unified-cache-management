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

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
)

from ucm.integration.vllm.ec.common import (
    ECLoadSpec,
    EncoderCacheLayoutError,
    UCMECConfig,
    UCMECConnectorMetadata,
    UCMECWorkerMetadata,
    _configured_encoder_width,
    _positive_int,
)
from ucm.integration.vllm.ec.store_adapter import UCMStoreV1Adapter
from ucm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import Request

    from ucm.integration.vllm.ec.metrics import ECMetricsRecorder

logger = init_logger(__name__)

EncoderCacheQuery = Callable[["Request", int], int | None]


@dataclass(slots=True)
class _SharedItemEntry:
    spec: ECLoadSpec
    ref_count: int = 0


@dataclass(slots=True)
class _RequestRecord:
    processed_feature_count: int = 0
    feature_identifiers: list[str] = field(default_factory=list)
    item_specs: dict[str, ECLoadSpec] = field(default_factory=dict)
    hit_identifiers: set[str] = field(default_factory=set)
    computed_identifiers: set[str] = field(default_factory=set)
    kv_prefix_covered_ids: set[str] = field(default_factory=set)
    hbm_hit_ids: set[str] = field(default_factory=set)
    accounted_admission_ids: set[str] = field(default_factory=set)
    hbm_query_available: bool = False
    admission_tracked_count: int = 0


@dataclass(slots=True)
class _EPDRequestState:
    local_fallback_inputs: dict[str, tuple[int, ...]] = field(
        default_factory=dict
    )
    wait_started_at: float | None = None
    next_lookup_at: float = 0.0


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
        metrics: ECMetricsRecorder | None = None,
    ) -> None:
        self._store = store
        self._resolver = resolver
        self._timeout_s = timeout_s
        self._poll_interval_s = poll_interval_s
        self._is_consumer = is_consumer
        self._metrics = metrics
        self._req_states: dict[str, _EPDRequestState] = {}
        self._active_req_id: str | None = None
        self._active_verified_ids: set[str] = set()
        self._active_local_ids: set[str] = set()
        self._pending_unavailable: set[str] = set()
        self._failed_reqs: set[str] = set()

    def has_encoder_input(self, feature: Any) -> bool:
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
            self.has_encoder_input(request.mm_features[i]) for i in indices
        ):
            return False
        state.local_fallback_inputs[identifier] = tuple(indices)
        if self._metrics is not None:
            self._metrics.inc("ec_epd_fallback_items_total")
        logger.warning_limit(
            "EC local input fallback: stage=epd_fallback, req=%s, "
            "identifier=%s",
            request.request_id,
            identifier,
        )
        return True

    def _record_wait_duration(
        self, state: _EPDRequestState, now: float
    ) -> None:
        if self._metrics is not None and state.wait_started_at is not None:
            self._metrics.observe(
                "ec_epd_wait_duration_ms",
                max(0.0, (now - state.wait_started_at) * 1e3),
            )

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
        item_specs: dict[str, ECLoadSpec],
        is_locally_cached: Callable[[int], bool],
    ) -> bool:
        self._active_req_id = None
        self._active_verified_ids = set()
        self._active_local_ids = set()
        if not self._is_consumer:
            return True
        if not request.mm_features:
            self._active_req_id = request.request_id
            return True

        req_id = request.request_id
        if req_id in self._failed_reqs:
            return False

        state = self._req_states.setdefault(req_id, _EPDRequestState())
        needed_ids: dict[str, list[int]] = {}
        local_ids: set[str] = set()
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
                local_ids.add(identifier)
            else:
                needed_ids.setdefault(identifier, []).append(index)

        for identifier, indices in list(needed_ids.items()):
            if identifier not in state.local_fallback_inputs:
                continue
            if all(
                self.has_encoder_input(request.mm_features[i]) for i in indices
            ):
                state.local_fallback_inputs[identifier] = tuple(indices)
                del needed_ids[identifier]
            else:
                del state.local_fallback_inputs[identifier]

        # Items whose width could not be resolved on PD (e.g. raw retry without
        # ec_transfer_params under pruning) fall back to local encoding when
        # raw encoder inputs are available.
        for identifier, indices in list(needed_ids.items()):
            if identifier in item_specs:
                continue
            if self._try_local_fallback(request, state, identifier, indices):
                del needed_ids[identifier]
                continue
            logger.error_limit(
                "Missing EC load spec for request %r "
                "(stage=epd_width_missing, identifier=%s) "
                "without local encoder input; marking unavailable.",
                req_id,
                identifier,
            )
            self._mark_unavailable(req_id, state)
            return False

        if local_occurrences:
            logger.debug(
                "EC local cache reuse: request=%s, occurrences=%d",
                req_id,
                local_occurrences,
            )

        if not needed_ids:
            if state.wait_started_at is not None:
                self._record_wait_duration(state, time.monotonic())
            state.wait_started_at = None
            state.next_lookup_at = 0.0
            self._active_req_id = req_id
            self._active_local_ids = local_ids
            return True

        now = time.monotonic()
        timed_out = (
            state.wait_started_at is not None
            and now - state.wait_started_at >= self._timeout_s
        )
        if not timed_out and now < state.next_lookup_at:
            return False

        ordered_ids = list(needed_ids)
        if self._metrics is not None:
            self._metrics.inc("ec_epd_poll_rounds_total")
        try:
            hits = self._store.batched_has_items(
                [item_specs[identifier] for identifier in ordered_ids]
            )
        except Exception as exc:
            if self._metrics is not None:
                self._metrics.inc("ec_lookup_errors_total")
            for identifier, indices in needed_ids.items():
                if not self._try_local_fallback(
                    request, state, identifier, indices
                ):
                    self._record_wait_duration(state, now)
                    logger.error_limit(
                        "Store lookup failed for request %r "
                        "(stage=epd_lookup, identifier=%s, error=%s) "
                        "without local encoder input; marking unavailable.",
                        req_id,
                        identifier,
                        exc,
                    )
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "EPD lookup traceback for request %r",
                            req_id,
                            exc_info=exc,
                        )
                    self._mark_unavailable(req_id, state)
                    return False
            self._record_wait_duration(state, now)
            state.wait_started_at = None
            state.next_lookup_at = 0.0
            self._active_req_id = req_id
            self._active_local_ids = local_ids
            return True

        hit_ids: set[str] = set()
        missing_ids: list[str] = []
        for identifier, found in zip(ordered_ids, hits):
            if found:
                hit_ids.add(identifier)
            else:
                missing_ids.append(identifier)

        if not missing_ids:
            self._record_wait_duration(state, now)
            state.wait_started_at = None
            state.next_lookup_at = 0.0
            self._active_req_id = req_id
            self._active_verified_ids = hit_ids
            self._active_local_ids = local_ids
            return True

        if timed_out:
            self._record_wait_duration(state, now)
            for identifier in missing_ids:
                if not self._try_local_fallback(
                    request, state, identifier, needed_ids[identifier]
                ):
                    if self._metrics is not None:
                        self._metrics.inc("ec_epd_timeout_requests_total")
                    logger.error_limit(
                        "Timed out waiting for encoder cache visibility for "
                        "request %r (stage=epd_timeout, identifier=%s); "
                        "marking unavailable.",
                        req_id,
                        identifier,
                    )
                    self._mark_unavailable(req_id, state)
                    return False
            state.wait_started_at = None
            state.next_lookup_at = 0.0
            self._active_req_id = req_id
            self._active_verified_ids = hit_ids
            self._active_local_ids = local_ids
            return True

        if state.wait_started_at is None:
            state.wait_started_at = now
        state.next_lookup_at = now + self._poll_interval_s
        return False

    def _probe_evicted_local(self, identifier: str, spec: ECLoadSpec) -> bool:
        if identifier not in self._active_local_ids:
            return False
        self._active_local_ids.discard(identifier)
        if self._metrics is not None:
            self._metrics.inc("ec_local_evict_relookups_total")
        try:
            found = self._store.has_item(spec)
        except Exception as exc:
            if self._metrics is not None:
                self._metrics.inc("ec_lookup_errors_total")
            logger.error_limit(
                "Store re-lookup failed for evicted local EC item "
                "(stage=evicted_local_relookup, identifier=%s, error=%s)",
                identifier,
                exc,
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Evicted local EC re-lookup traceback for %s",
                    identifier,
                    exc_info=exc,
                )
            return False
        if found:
            self._active_verified_ids.add(identifier)
        return found

    def requires_readmission(
        self, req_id: str, identifier: str, spec: ECLoadSpec
    ) -> bool:
        if not self._is_consumer or self._active_req_id != req_id:
            return False
        if identifier in self._active_verified_ids:
            return False
        if identifier not in self._active_local_ids:
            return False
        return not self._probe_evicted_local(identifier, spec)

    def has_cache_item(self, identifier: str, spec: ECLoadSpec) -> bool:
        if self._active_req_id is None:
            return False
        if identifier in self._active_verified_ids:
            return True
        return self._probe_evicted_local(identifier, spec)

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
        self._active_verified_ids.clear()
        self._active_local_ids.clear()

    def on_request_finished(self, req_id: str) -> None:
        self._req_states.pop(req_id, None)
        self._pending_unavailable.discard(req_id)
        self._failed_reqs.discard(req_id)
        if self._active_req_id == req_id:
            self._active_req_id = None
            self._active_verified_ids.clear()
            self._active_local_ids.clear()

    def reset(self) -> None:
        self._req_states.clear()
        self._active_req_id = None
        self._active_verified_ids.clear()
        self._active_local_ids.clear()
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
        metrics: ECMetricsRecorder | None = None,
    ) -> None:
        self._config = config
        self._vllm_config = vllm_config
        self._store = store
        self._is_producer = is_producer
        self._is_consumer = is_consumer
        self._metrics = metrics
        self._encoder_cache_query: EncoderCacheQuery | None = None
        self._fallback_model_width: int | None = None

        self._resolver: PlaceholderMetadataResolver | None = None
        self._epd: EPDPolicy | None = None
        if config.enable_epd_disaggregate:
            self._resolver = (
                resolver
                if resolver is not None
                else PlaceholderMetadataResolver(vllm_config.model_config)
            )
            self._epd = EPDPolicy(
                store=store,
                resolver=self._resolver,
                timeout_s=config.epd_timeout_s,
                poll_interval_s=config.epd_poll_interval_s,
                is_consumer=is_consumer,
                metrics=metrics,
            )

        self._req_records: dict[str, _RequestRecord] = {}
        self._active_items: dict[str, _SharedItemEntry] = {}
        self._step_verified_hits: set[str] = set()
        self._pending_loads: dict[str, ECLoadSpec] = {}
        self._pending_unavailable: set[str] = set()
        self._failed_reqs: set[str] = set()

    def bind_encoder_cache_query(self, query: EncoderCacheQuery) -> None:
        self._encoder_cache_query = query

    def _is_locally_cached(self, request: Request, index: int) -> bool:
        if self._encoder_cache_query is None:
            return False
        cached_embeds = self._encoder_cache_query(request, index)
        return cached_embeds is not None and cached_embeds == int(
            request.get_num_encoder_embeds(index)
        )

    def _resolve_item_width(
        self, request: Request, feature: Any
    ) -> int | None:
        """Resolve per-feature encoder output width across 4 priority levels.

        1. Per-item EPD handle: ``request.ec_transfer_params[id]['encoder_output_width']``
        2. Startup measured widths: ``ec_transfer_config.mm_encoder_output_widths[modality]``
        3. Explicit config: ``config.configured_hidden_dims.get(modality, config.configured_hidden_dim)``
        4. Non-pruning static model fallback: ``_configured_encoder_width(model_config)``
        """
        identifier = feature.identifier
        modality = getattr(feature, "modality", "")

        # Level 1: per-item EPD handle forwarded from producer (EPD consumer only).
        if self._epd is not None and self._is_consumer:
            ec_params = getattr(request, "ec_transfer_params", None)
            if isinstance(ec_params, dict):
                entry = ec_params.get(identifier)
                if isinstance(entry, dict) and "encoder_output_width" in entry:
                    try:
                        return _positive_int(
                            f"ec_transfer_params[{identifier!r}].encoder_output_width",
                            entry["encoder_output_width"],
                        )
                    except ValueError as exc:
                        raise EncoderCacheLayoutError(str(exc)) from exc

        # Level 2: startup measured encoder output widths (producer / ec_both).
        transfer = getattr(self._vllm_config, "ec_transfer_config", None)
        measured = getattr(transfer, "mm_encoder_output_widths", None)
        if measured is not None and not isinstance(measured, dict):
            raise EncoderCacheLayoutError(
                "mm_encoder_output_widths must be a mapping."
            )
        if measured and modality in measured:
            try:
                return _positive_int(
                    f"mm_encoder_output_widths[{modality!r}]",
                    measured[modality],
                )
            except ValueError as exc:
                raise EncoderCacheLayoutError(str(exc)) from exc

        # Level 3: explicit user config (per-modality or uniform).
        configured = self._config.configured_hidden_dims.get(
            modality, self._config.configured_hidden_dim
        )
        if configured is not None:
            return configured

        # Level 4: static inference fallback (only valid when pruning is off).
        if self._config.pruning_spec is None:
            if self._fallback_model_width is None:
                try:
                    self._fallback_model_width = _configured_encoder_width(
                        self._vllm_config.model_config
                    )
                except ValueError as exc:
                    raise EncoderCacheLayoutError(str(exc)) from exc
            return self._fallback_model_width

        # Pruning enabled and width unavailable: allow EPD local fallback if
        # raw encoder inputs are attached; otherwise fail this request cleanly.
        if (
            self._epd is not None
            and self._is_consumer
            and self._epd.has_encoder_input(feature)
        ):
            return None

        raise EncoderCacheLayoutError(
            f"Unable to determine encoder output width for modality "
            f"{modality!r} (identifier={identifier!r}) with multimodal "
            "pruning enabled. Configure encoder_cache_hidden_dim or propagate "
            "encoder_output_width via ec_transfer_params."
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

        new_specs: dict[str, ECLoadSpec] = {}
        new_feature_ids: list[str] = []
        for index in range(record.processed_feature_count, num_features):
            feature = request.mm_features[index]
            identifier = feature.identifier
            num_embeds = int(request.get_num_encoder_embeds(index))
            width = self._resolve_item_width(request, feature)
            new_feature_ids.append(identifier)

            if width is None:
                continue

            existing = (
                record.item_specs.get(identifier) or new_specs.get(identifier)
            )
            seen_in_request = existing is not None
            if existing is None:
                shared = self._active_items.get(identifier)
                if shared is not None:
                    existing = shared.spec

            if existing is None:
                existing = self._store.make_load_spec(
                    identifier, num_embeds, width
                )
            elif existing.tensor_info.num_embeds != num_embeds:
                scope = (
                    f"within request {req_id!r}"
                    if seen_in_request
                    else "across active requests"
                )
                raise EncoderCacheLayoutError(
                    f"Identifier {identifier!r} has inconsistent row counts "
                    f"{scope}: {existing.tensor_info.num_embeds} and "
                    f"{num_embeds}."
                )
            elif existing.tensor_info.width != width:
                scope = (
                    f"within request {req_id!r}"
                    if seen_in_request
                    else "across active requests"
                )
                raise EncoderCacheLayoutError(
                    f"Identifier {identifier!r} has inconsistent widths "
                    f"{scope}: {existing.tensor_info.width} and {width}."
                )

            if not seen_in_request:
                new_specs[identifier] = existing

        for identifier, spec in new_specs.items():
            entry = self._active_items.get(identifier)
            if entry is None:
                entry = _SharedItemEntry(spec=spec)
                self._active_items[identifier] = entry
            entry.ref_count += 1
            record.item_specs[identifier] = spec
            if self._metrics is not None:
                self._metrics.observe(
                    "ec_item_bytes", spec.tensor_info.payload_bytes
                )
                self._metrics.observe(
                    "ec_item_chunks", spec.tensor_info.num_chunks
                )

        record.feature_identifiers.extend(new_feature_ids)
        record.processed_feature_count = num_features
        self._req_records[req_id] = record
        return record

    def _record_admission_hits(
        self,
        request: Request,
        record: _RequestRecord,
        num_computed_tokens: int,
    ) -> None:
        if not self._is_consumer or not request.mm_features:
            return
        num_features = len(request.mm_features)
        if num_features <= record.admission_tracked_count:
            return

        new_indices_by_id: dict[str, list[int]] = {}
        for index in range(record.admission_tracked_count, num_features):
            identifier = request.mm_features[index].identifier
            new_indices_by_id.setdefault(identifier, []).append(index)

        has_query = self._encoder_cache_query is not None
        if has_query:
            record.hbm_query_available = True

        for identifier, indices in new_indices_by_id.items():
            if identifier in record.accounted_admission_ids:
                continue
            uncovered = [
                idx
                for idx in indices
                if (
                    request.mm_features[idx].mm_position.offset
                    + request.mm_features[idx].mm_position.length
                    > num_computed_tokens
                )
            ]
            if not uncovered:
                record.kv_prefix_covered_ids.add(identifier)
                record.accounted_admission_ids.add(identifier)
                if self._metrics is not None:
                    self._metrics.inc("ec_kv_prefix_hit_items_total")
                    self._metrics.inc("ec_lookup_items_total")
                continue

            if has_query and any(
                self._is_locally_cached(request, idx) for idx in uncovered
            ):
                record.hbm_hit_ids.add(identifier)
                record.accounted_admission_ids.add(identifier)
                if self._metrics is not None:
                    self._metrics.inc("ec_hbm_hit_items_total")
                    self._metrics.inc("ec_lookup_items_total")

        record.admission_tracked_count = num_features

    def _mark_unavailable(self, req_id: str) -> None:
        self._pending_unavailable.add(req_id)
        self._failed_reqs.add(req_id)

    def on_new_request(self, request: Request) -> None:
        req_id = request.request_id
        if req_id in self._failed_reqs:
            return
        try:
            self._register_request(request)
        except EncoderCacheLayoutError as exc:
            if self._metrics is not None:
                self._metrics.inc("ec_layout_error_requests_total")
            logger.error_limit(
                "Invalid encoder cache layout: stage=on_new_request, "
                "req=%r, error=%s; marking unavailable.",
                req_id,
                exc,
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Layout error traceback for request %r",
                    req_id,
                    exc_info=exc,
                )
            self._mark_unavailable(req_id)

    def ensure_cache_available(
        self, request: Request, num_computed_tokens: int
    ) -> bool:
        req_id = request.request_id
        if req_id in self._failed_reqs:
            return False
        try:
            record = self._register_request(request)
        except EncoderCacheLayoutError as exc:
            if self._metrics is not None:
                self._metrics.inc("ec_layout_error_requests_total")
            logger.error_limit(
                "Invalid encoder cache layout: stage=ensure_cache_available, "
                "req=%r, error=%s; marking unavailable.",
                req_id,
                exc,
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Layout error traceback for request %r",
                    req_id,
                    exc_info=exc,
                )
            self._mark_unavailable(req_id)
            return False
        if self._epd is None:
            self._record_admission_hits(request, record, num_computed_tokens)
            return True
        ready = self._epd.ensure_available(
            request,
            num_computed_tokens,
            record.item_specs,
            lambda idx: self._is_locally_cached(request, idx),
        )
        if ready:
            self._record_admission_hits(request, record, num_computed_tokens)
        return ready

    def requires_encoder_cache_readmission(
        self, request: Request, input_id: int
    ) -> bool:
        if self._epd is None or not self._is_consumer:
            return False
        identifier = request.mm_features[input_id].identifier
        entry = self._active_items.get(identifier)
        if entry is None:
            return False
        return self._epd.requires_readmission(
            request.request_id, identifier, entry.spec
        )

    def has_cache_item(self, identifier: str) -> bool:
        if not self._is_consumer:
            return False
        entry = self._active_items.get(identifier)
        if entry is None:
            return False
        if self._epd is not None:
            hit = self._epd.has_cache_item(identifier, entry.spec)
        else:
            try:
                hit = self._store.has_item(entry.spec)
            except Exception:
                if self._metrics is not None:
                    self._metrics.inc("ec_lookup_errors_total")
                raise
        if self._metrics is not None:
            self._metrics.inc("ec_lookup_items_total")
            if hit:
                self._metrics.inc("ec_ucm_hit_items_total")
            else:
                self._metrics.inc("ec_miss_items_total")
        if hit:
            self._step_verified_hits.add(identifier)
        return hit

    def update_state_after_alloc(self, request: Request, index: int) -> None:
        if not self._is_consumer:
            return
        identifier = request.mm_features[index].identifier
        if self._epd is not None and self._epd.is_local_fallback(
            request.request_id, identifier
        ):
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
        self._pending_loads[identifier] = entry.spec

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMECConnectorMetadata:
        needed_identifiers: set[str] = set()
        for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            if num_tokens > 0 and (
                record := self._req_records.get(req_id)
            ) is not None:
                needed_identifiers.update(record.item_specs)

        freed_identifiers = set(scheduler_output.free_encoder_mm_hashes)
        scheduled_encoder_inputs = (
            getattr(scheduler_output, "scheduled_encoder_inputs", None) or {}
        )
        for req_id, input_indices in scheduled_encoder_inputs.items():
            record = self._req_records.get(req_id)
            if record is None:
                continue
            for idx in input_indices:
                if 0 <= idx < len(record.feature_identifiers):
                    record.computed_identifiers.add(
                        record.feature_identifiers[idx]
                    )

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
        if self._epd is not None:
            self._epd.on_step_end()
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
            logger.warning_limit(
                "Worker reported EC load failures: %s",
                sorted(worker_meta.failed_load_ids),
            )
        if worker_meta.failed_save_ids:
            logger.warning_limit(
                "Worker reported EC save failures: %s",
                sorted(worker_meta.failed_save_ids),
            )

    def take_unavailable_requests(self) -> set[str]:
        unavailable = self._pending_unavailable
        self._pending_unavailable = set()
        if self._epd is not None:
            unavailable |= self._epd.take_unavailable_requests()
        return unavailable

    def request_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        req_id = request.request_id
        record = self._req_records.pop(req_id, None)

        transfer_params: dict[str, Any] | None = None
        if self._config.enable_epd_disaggregate and self._is_producer:
            assert self._resolver is not None
            transfer_params = (
                collect_ec_item_metadata(request.mm_features, self._resolver)
                or None
            )
            if transfer_params:
                for identifier, entry in transfer_params.items():
                    spec = (
                        record.item_specs.get(identifier)
                        if record is not None
                        else None
                    )
                    if spec is not None:
                        entry["encoder_output_width"] = spec.tensor_info.width
                        continue
                    indices = entry.get("item_indices") or ()
                    if indices and 0 <= indices[0] < len(request.mm_features):
                        try:
                            width = self._resolve_item_width(
                                request, request.mm_features[indices[0]]
                            )
                        except (EncoderCacheLayoutError, AttributeError):
                            width = None
                        if width is not None:
                            entry["encoder_output_width"] = width

        self._pending_unavailable.discard(req_id)
        self._failed_reqs.discard(req_id)
        if self._epd is not None:
            self._epd.on_request_finished(req_id)
        if record is None:
            return False, transfer_params

        if self._is_consumer and record.item_specs:
            total_items = len(record.item_specs)
            kv_prefix_hits = len(record.kv_prefix_covered_ids)
            ucm_hits = len(record.hit_identifiers)
            computed_val = len(record.computed_identifiers)
            if record.hbm_query_available:
                hbm_hits_val = len(
                    record.hbm_hit_ids
                    - record.hit_identifiers
                    - record.kv_prefix_covered_ids
                )
                hbm_hits_str = str(hbm_hits_val)
            else:
                hbm_hits_str = "n/a"
            if (
                kv_prefix_hits == total_items
                and computed_val == 0
                and ucm_hits == 0
            ):
                logger.info_limit(
                    "EC request summary: req=%s, total_items=%d, "
                    "kv_prefix_hits=%d, hbm_hits=%s, ucm_hits=%d, computed=%d",
                    req_id,
                    total_items,
                    kv_prefix_hits,
                    hbm_hits_str,
                    ucm_hits,
                    computed_val,
                )
            else:
                logger.info(
                    "EC request summary: req=%s, total_items=%d, "
                    "kv_prefix_hits=%d, hbm_hits=%s, ucm_hits=%d, computed=%d",
                    req_id,
                    total_items,
                    kv_prefix_hits,
                    hbm_hits_str,
                    ucm_hits,
                    computed_val,
                )

        for identifier in record.item_specs:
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
        self._pending_unavailable.clear()
        self._failed_reqs.clear()
        if self._epd is not None:
            self._epd.reset()

    def shutdown(self) -> None:
        self.reset()
        self._req_records.clear()
        self._active_items.clear()
        self._store.close()
