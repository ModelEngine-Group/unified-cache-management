"""Layer-at-a-time consumption for early prefetch."""

from __future__ import annotations

from dataclasses import dataclass

from ucm.logger import init_logger

from .connector_worker import UCMConnectorWorker
from .early_prefetch import PrefetchGroup
from .protocol import RequestMetadata, UCMConnectorMetadata
from .store_client import PreparedJob, log_store_failure

logger = init_logger(__name__)


@dataclass
class _LayerWindow:
    layers: tuple[int, ...]
    requests: list[RequestMetadata]
    index: int = 0

    @property
    def current(self) -> int:
        return self.layers[self.index]


class EarlyPrefetchWorker(UCMConnectorWorker):
    """Keep each backfilled V2 grant on its own native completion path."""

    def _execute_prefetch(self, prefetch_job: PreparedJob) -> None:
        if isinstance(prefetch_job, PrefetchGroup):
            for part in prefetch_job.parts:
                super()._execute_prefetch(part)
        else:
            super()._execute_prefetch(prefetch_job)


class EarlyConnectorWorker(EarlyPrefetchWorker):
    """Overlap the next layer's loads with computation of the current layer."""

    _window: _LayerWindow | None = None

    def begin_step(self, connector_metadata: UCMConnectorMetadata) -> None:
        if self._window is not None:
            raise RuntimeError("Previous early load step is still active")
        super().begin_step(connector_metadata)

    def start_load_kv(self, connector_metadata, forward_context, **kwargs) -> None:
        for job in connector_metadata.offload_jobs:
            self._execute_offload(job)
        failed = self._step_failed_loads()
        loads = []
        for request in connector_metadata.requests.values():
            if request.load_plans:
                loads.append(request)
            if request.prefetch_job is not None:
                self._execute_prefetch(request.prefetch_job)

        requests = [r for r in loads if r.request_id not in failed]
        if not requests:
            return
        layers = tuple(self.layout.layer_ids)
        if not layers:
            raise RuntimeError("Early loads have no registered attention layers")
        self._window = _LayerWindow(layers, requests)
        self._submit_current_layer(self._window)

    def _submit_current_layer(self, window: _LayerWindow) -> None:
        failed = self._step_failed_loads()
        with self._shared_transfer_event():
            for request in window.requests:
                if request.request_id in failed:
                    continue
                for plan in request.load_plans:
                    try:
                        self._submit_load(request, plan, window.current)
                    except Exception as exc:
                        job = plan.prepared_job
                        log_store_failure(
                            logger,
                            exc,
                            "Early load submission failed for request %s, job %s, layer %d",
                            request.request_id,
                            job.job_id if job else None,
                            window.current,
                            client=self._store_worker,
                        )
                        self._mark_load_failed(request)
                        break

    def _wait_layer_load(self, layer_id: int) -> None:
        window = self._window
        if window is None:
            super()._wait_layer_load(layer_id)
            return

        # Callback IDs can repeat or skip a registered layer. Drain through
        # the requested ID exactly once, including gaps in local numbering.
        while window.current <= layer_id:
            super()._wait_layer_load(window.current)
            window.index += 1
            if window.index == len(window.layers):
                self._window = None
                return

            self._submit_current_layer(window)

    def _drain_load_tasks(self) -> None:
        # A model may omit a trailing hook. The parent job still covers
        # every layer, including those with no device ranges on this rank.
        if self._window is not None:
            self._wait_layer_load(self._window.layers[-1])
        super()._drain_load_tasks()

    def _drain_device_tasks(self) -> None:
        # Unregister and shutdown may race an unfinished step. Only submitted
        # DMA can be drained safely before the cache mappings go away.
        if self._window is not None:
            for request in self._window.requests:
                self._mark_load_failed(request)
            self._window = None
            super()._drain_load_tasks()
        super()._drain_device_tasks()
