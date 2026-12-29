"""Event ordering, storage ownership and liveness of the READY scheduler."""

from itertools import accumulate, product
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.stage(0), pytest.mark.feature("connector_v2")]


class Harness:
    """Use the native key planner and rank receipts with controllable SSD latency."""

    def __init__(self, *, ranks=1, budget=64, config=None, native=False):
        from ucm.integration.vllm.v2.early_prefetch import EarlyConnectorScheduler
        from ucm.integration.vllm.v2.kv_cache_spec import (
            RestorePolicy,
            UCMKVCacheGroupSpec,
            UCMKVCacheSpec,
        )
        from ucm.integration.vllm.v2.runtime import ParallelTopology

        context = NS(
            spec=UCMKVCacheSpec(
                (UCMKVCacheGroupSpec(0, 128, frozenset()),), 128, "npu"
            ),
            parallel_topology=ParallelTopology(pcp_size=ranks),
            launch_config=config or {},
            fingerprint="test",
            num_hash_lookahead_tokens=0,
            use_prefetch=True,
            use_layerwise=True,
            drop_eagle_block=False,
        )
        engine = self.engine = EarlyConnectorScheduler(context)
        engine.shards_by_group = {0: ((0, 0),)}
        engine.shards_by_policy = {RestorePolicy.FA: ((0, 0, 0),)}
        engine._chunk_hasher = lambda req: req.hashes
        engine._prefetch_budget = budget
        self.resident = set()
        store = self.store = engine._store_scheduler = Mock()
        store._proxy.UcmError = RuntimeError
        store.prepare_offload.return_value = ()
        store.lookup_on_prefix.side_effect = lambda keys: (
            len(keys) - 1,
            not self.resident.issuperset(keys),
        )
        store.prepare_prefetch.side_effect = lambda keys: tuple(
            key for key in keys if key not in self.resident
        )
        store.finish_prefetch.side_effect = lambda keys, ok: (
            self.resident.update(keys) if ok else None
        )
        self.ready = []
        self.native = native
        if native:
            return

        from ucm.integration.vllm.v2.early_scheduler import _ReadyOrder

        self.local = Mock(return_value=0)
        self.order = _ReadyOrder(
            context.launch_config.get("early_ready_max_bypasses", 8)
        )
        self.enqueue = self.ready.append
        engine.bind_scheduler(
            self.local,
            self._publish,
            allocated=self.order.allocated,
            cancelled=self.order.cancelled,
        )

    def _publish(self, req, prefix_end):
        self.order.publish(req, prefix_end)
        self.enqueue(req)

    def repark(self, remove):
        for req in self.engine.repark_expired():
            remove(req)
            self.order.expired(req.request_id)

    def add(self, key, blocks=1, *, prefix=None):
        req = NS(
            request_id=key,
            num_tokens=128 * blocks + 1,
            num_preemptions=0,
            num_computed_tokens=0,
            skip_reading_external_kv=False,
            all_token_ids=range(128 * blocks + 1),
            hashes=tuple(
                f"{prefix or key}-{i}".encode().ljust(16, b".") for i in range(blocks)
            ),
        )
        self.engine.on_new_request(req)
        if not self.native:
            self.engine.park(req)
        return req

    def dispatch(self):
        if not self.native:
            self.engine.advance(idle=True)
        output = NS(kv_connector_block_state=NS(req_ids=[]), num_scheduled_tokens={})
        return self.engine.build_connector_meta(output).requests

    def complete(self, job, rank=0, *, ok=True):
        from ucm.integration.vllm.v2.protocol import JobResult, UCMWorkerMetadata
        from ucm.integration.vllm.v2.runtime import ParallelRank

        result = JobResult(job.job_id, ParallelRank(pcp_rank=rank), ok)
        self.engine.update_connector_output(
            NS(kv_connector_worker_meta=UCMWorkerMetadata(job_results={result}))
        )


def test_native_prefetch_without_demand_or_ttft_callbacks():
    h = Harness(native=True, ranks=2, config={"early_ready_max_bypasses": 0})
    req = h.add("later", 2)
    # The active batch used all the tokens before vLLM could probe this request.
    output = NS(
        kv_connector_block_state=NS(req_ids=[]), num_scheduled_tokens={"busy": 8}
    )
    job = h.engine.build_connector_meta(output).requests["later"].prefetch_job
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    assert not h.dispatch()
    h.complete(job)
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    h.complete(job, rank=1)
    assert h.engine.get_num_new_matched_tokens(req, 128) == (128, False)
    assert h.store.prepare_prefetch.call_count == 1
    h.engine.request_finished("later")
    assert not h.engine._protected_count and not h.engine._ready.entered


def test_native_probes_share_one_hrrn_round_with_unprobed_requests(monkeypatch):
    from ucm.integration.vllm.v2 import early_prefetch

    h = Harness(native=True)
    engine = h.engine
    monkeypatch.setattr(early_prefetch, "time", NS(monotonic=lambda: 10.0))
    slow = h.add("slow", 4)
    h.add("fast", 2)
    engine._ready.entered.update(slow=1.0, fast=1.0)
    engine._lookup_hit_tokens = Mock(wraps=engine._lookup_hit_tokens)
    engine._order_new_offers = Mock(wraps=engine._order_new_offers)
    for _ in range(2):
        assert engine.get_num_new_matched_tokens(slow, 0) == (None, False)
    engine._order_new_offers.assert_not_called()
    h.store.prepare_prefetch.assert_not_called()
    assert engine._lookup_hit_tokens.call_count == 1

    assert list(h.dispatch()) == ["fast", "slow"]
    engine._order_new_offers.assert_called_once()
    assert engine._lookup_hit_tokens.call_count == 2
    assert h.store.prepare_prefetch.call_count == 2
    assert not h.dispatch()
    assert h.store.prepare_prefetch.call_count == 2


def test_native_probe_replaces_stale_candidate_and_forgets_cancelled_requests():
    h = Harness(native=True)
    req = h.add("r", 2)
    cancelled = h.add("cancelled")
    assert h.engine.get_num_new_matched_tokens(cancelled, 0) == (None, False)
    h.engine.request_finished("cancelled")
    assert h.engine.get_num_new_matched_tokens(req, 128) == (None, False)
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    h.store.prepare_prefetch.assert_not_called()
    jobs = h.dispatch()
    assert list(jobs) == ["r"]
    assert len(jobs["r"].prefetch_job.ucm_keys) == 2
    h.store.prepare_prefetch.assert_called_once()


def test_native_resident_hit_can_load_before_ssd_dispatch():
    h = Harness(native=True)
    h.store.lookup_on_prefix.side_effect = lambda keys: (len(keys) - 1, False)
    req = h.add("warm", 2)
    assert h.engine.get_num_new_matched_tokens(req, 0) == (256, False)
    h.store.prepare_load.assert_called_once()
    assert not h.dispatch()
    h.store.lookup_on_prefix.assert_called_once()
    h.store.prepare_prefetch.assert_not_called()


@pytest.mark.parametrize("native", [True, False])
def test_truncated_resident_prefix_is_ready_during_busy_steps(native):
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    h = Harness(native=native, budget=1)
    req = h.add("mixed", 2)
    keys = h.engine._lookup_keys(req.hashes, RestorePolicy.FA)
    h.resident.add(keys[0])
    # The lookup spans SSD, but only the resident first chunk fits the window.
    if native:
        assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    else:
        h.engine.advance(idle=False)
        assert h.ready == [req]
    busy = NS(kv_connector_block_state=NS(req_ids=[]), num_scheduled_tokens={"x": 1})
    assert not h.engine.build_connector_meta(busy).requests
    assert h.engine.get_num_new_matched_tokens(req, 0) == (128, False)
    assert not h.engine._capacity_waiters and not h.engine._continuations
    h.store.prepare_prefetch.assert_not_called()
    h.store.prepare_load.assert_called_once_with(keys[:1])
    h.engine.request_finished("mixed")
    h.store.finish_load.assert_called_once_with(keys[:1], False)
    assert not h.engine._protected_count


def test_shared_retry_counts_attempt_without_another_prefetch_grant():
    h = Harness(native=True, budget=1)
    h.add("producer", prefix="shared")
    job = h.dispatch()["producer"].prefetch_job
    req = h.add("reader", 2, prefix="shared")
    assert not h.dispatch()
    assert "reader" in h.engine._capacity_waiters
    h.engine.request_finished("producer")
    h.complete(job)

    # The reader's bounded prefix is now resident. The SSD suffix cannot fit.
    busy = NS(kv_connector_block_state=NS(req_ids=[]), num_scheduled_tokens={"x": 1})
    assert not h.engine.build_connector_meta(busy).requests
    assert h.engine.get_num_new_matched_tokens(req, 0) == (128, False)
    assert (h.engine._retry_attempts, h.engine._retry_grants) == (1, 0)
    h.store.prepare_prefetch.assert_called_once_with(job.ucm_keys)
    h.engine.request_finished("reader")
    assert not h.engine._protected_count


@pytest.mark.parametrize("native", [True, False])
def test_touch_only_the_adopted_prefix_once_per_attempt(native):
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    h = Harness(native=native)
    req = h.add("warm", 3)
    keys = h.engine._lookup_keys(req.hashes, RestorePolicy.FA)
    h.resident.update(keys)
    if not native:
        h.local.return_value = 128
        h.engine.advance(idle=False)
    for _ in range(2):
        assert h.engine.get_num_new_matched_tokens(req, 128) == (256, False)
    h.store.touch.assert_not_called()
    # The allocation adopts only one external chunk after the HBM hit.
    h.engine.update_state_after_alloc(req, 128)
    h.engine.update_state_after_alloc(req, 128)
    h.store.touch.assert_called_once_with(keys[:2])
    h.engine.request_finished("warm")


def test_touch_hbm_on_resume_but_not_when_external_reads_are_disabled():
    h = Harness(native=True)
    req = h.add("local")
    for attempt, skip, expected in [(0, False, 1), (1, False, 2), (2, True, 2)]:
        req.num_preemptions = attempt
        req.skip_reading_external_kv = skip
        assert h.engine.get_num_new_matched_tokens(req, 128) == (0, False)
        h.engine.update_state_after_alloc(req, 0)
        assert h.store.touch.call_count == expected


def test_native_probe_and_metadata_reuse_one_prefetch_after_preemption():
    h = Harness(native=True)
    req = h.add("r", 2)
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    job = h.dispatch()["r"].prefetch_job
    assert h.store.prepare_prefetch.call_count == 1
    assert h.engine.get_num_new_matched_tokens(req, 256) == (0, False)
    h.engine.update_state_after_alloc(req, 0)
    req.num_preemptions += 1
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    h.complete(job)
    assert not h.dispatch()
    assert h.engine.get_num_new_matched_tokens(req, 0) == (256, False)
    assert h.store.prepare_prefetch.call_count == 1


def test_native_refreshes_evicted_hbm_prefix_before_allocation():
    h = Harness(native=True)
    req = h.add("r", 2)
    # The first block was local, so the initial grant only covers the second.
    assert h.engine.get_num_new_matched_tokens(req, 128) == (None, False)
    suffix = h.dispatch()["r"].prefetch_job
    h.complete(suffix)
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    missing = h.dispatch()["r"].prefetch_job
    assert set(missing.ucm_keys).isdisjoint(suffix.ucm_keys)
    h.complete(missing)
    assert h.engine.get_num_new_matched_tokens(req, 0) == (256, False)
    h.engine.request_finished("r")
    assert not h.engine._protected_count


def test_native_miss_does_not_wait_for_an_extra_step():
    h = Harness(native=True)
    h.store.lookup_on_prefix.side_effect = lambda keys: (-1, False)
    req = h.add("miss")
    assert h.engine.get_num_new_matched_tokens(req, 0) == (0, False)
    h.engine.update_state_after_alloc(req, 0)
    assert not h.dispatch()
    h.store.prepare_prefetch.assert_not_called()


def test_ttft_metadata_does_not_advance_preparation_twice():
    h = Harness()
    h.add("r")
    h.engine.advance = Mock(wraps=h.engine.advance)
    assert h.dispatch()["r"].prefetch_job is not None
    h.engine.advance.assert_called_once_with(idle=True)


def test_queued_mean_ttft_matches_exhaustive_insertion():
    from ucm.integration.vllm.v2.early_scheduler import _minimum_mean_ttft_position

    assert _minimum_mean_ttft_position([10, 40, 60], 20) == 1
    assert _minimum_mean_ttft_position([10, 20, 20, 60], 20) == 3
    assert _minimum_mean_ttft_position([30, 10, 40], 20) == 2
    assert _minimum_mean_ttft_position([20, 20, 20], 20) == 3
    for length in range(7):
        for waiting in product((1, 3, 8), repeat=length):
            for incoming in (1, 2, 3, 5, 8, 9):
                totals = [
                    sum(accumulate(waiting[:i] + (incoming,) + waiting[i:]))
                    for i in range(length + 1)
                ]
                best = min(totals)
                expected = max(i for i, value in enumerate(totals) if value == best)
                assert _minimum_mean_ttft_position(iter(waiting), incoming) == expected


def test_queued_capped_gaps_match_constrained_exhaustive_insertion():
    from ucm.integration.vllm.v2.early_scheduler import _minimum_mean_ttft_position

    for length in range(6):
        for costs in product((1, 3, 8), repeat=length):
            for blocked in product((False, True), repeat=length):
                for incoming in (1, 2, 5, 9):
                    allowed = [i for i in range(length + 1) if not any(blocked[i:])]
                    expected = min(
                        allowed,
                        key=lambda i: (
                            sum(accumulate(costs[:i] + (incoming,) + costs[i:])),
                            -i,
                        ),
                    )
                    waiting = (None if stop else p for p, stop in zip(costs, blocked))
                    assert _minimum_mean_ttft_position(waiting, incoming) == expected


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "8"])
def test_queued_invalid_bypass_limit(limit):
    with pytest.raises(ValueError, match="early_ready_max_bypasses"):
        Harness(config={"early_ready_max_bypasses": limit})


def _ready_queue(h):
    from collections import deque

    waiting = deque()
    h.enqueue = lambda req: h.order.insert_ready(req, waiting)
    h.store.lookup_on_prefix.side_effect = lambda keys: (-1, False)
    return waiting


def test_queued_eight_bypasses_protect_each_crossed_request():
    h = Harness()
    waiting = _ready_queue(h)
    a = h.add("a", 5)
    b = h.add("b", 7)
    h.dispatch()
    short = [h.add(f"s{i}") for i in range(9)]
    h.dispatch()
    assert list(waiting) == [*short[:8], a, b, short[8]]
    # Allocation commits the crossing, even when the short request later ends.
    for req in short[:8]:
        assert waiting.popleft() is req
        h.engine.update_state_after_alloc(req, 0)
        h.engine.request_finished(req.request_id)
    c = h.add("c", 6)
    h.dispatch()
    assert list(waiting) == [a, b, short[8], c]


def test_queued_refund_on_cancel_and_fresh_budget_on_reentry():
    h = Harness(config={"early_ready_max_bypasses": 1})
    waiting = _ready_queue(h)
    a = h.add("a", 5)
    x = h.add("x", 2)
    h.dispatch()
    assert list(waiting) == [x, a]
    waiting.remove(x)
    h.engine.request_finished("x")
    y = h.add("y", 3)
    h.dispatch()
    assert list(waiting) == [y, a]
    for _ in range(3):
        assert h.engine.get_num_new_matched_tokens(y, 0) == (0, False)
    z = h.add("z", 1)
    h.dispatch()
    assert list(waiting) == [y, a, z]
    for req in (y, a):
        assert waiting.popleft() is req
        h.engine.update_state_after_alloc(req, 0)
    a.num_preemptions += 1
    h.engine.park(a)
    h.dispatch()
    fresh = h.add("fresh", 2)
    h.dispatch()
    assert list(waiting) == [z, fresh, a]


def test_queued_insertion_uses_suffix_without_rescanning_store():
    h = Harness()
    short, long, incoming = [h.add(key, 4) for key in ("short", "long", "new")]
    h.local.side_effect = [384, 0, 128]
    # Equal prompt sizes yield different costs. The last request is missing
    # one chunk on SSD, so it becomes eligible after the other two.
    h.store.lookup_on_prefix.side_effect = [
        (-1, False),
        (-1, False),
        (0, True),
        (0, True),
        (0, False),
    ]
    job = h.dispatch()["new"].prefetch_job
    assert h.ready == [short, long]
    h.complete(job)
    assert h.ready == [short, long, incoming]
    before = list(h.store.mock_calls)
    assert h.order.ready_position(incoming, iter([short, long])) == 1
    assert h.store.mock_calls == before
    assert h.local.call_count == 3


def test_queued_rank_completion_publishes_once_without_pending_polls():
    h = Harness(ranks=2)
    first, second, third = [h.add(key) for key in ("a", "b", "c")]
    jobs = h.dispatch()
    assert not h.ready and len(h.engine._ready.preparing) == 3
    before = h.store.lookup_on_prefix.call_count
    for _ in range(20):
        assert not h.dispatch()
    assert h.local.call_count == 3
    assert h.store.lookup_on_prefix.call_count == before
    for name in ("c", "b", "a"):
        h.complete(jobs[name].prefetch_job, 0)
        h.complete(jobs[name].prefetch_job, 0)
    assert not h.ready
    for name in ("b", "c", "a"):
        h.complete(jobs[name].prefetch_job, 1)
        h.complete(jobs[name].prefetch_job, 1)
    assert h.ready == [second, third, first]
    assert not h.engine._ready.preparing
    assert h.store.finish_prefetch.call_count == 3
    assert h.engine.get_num_new_matched_tokens(first, 0) == (128, False)


def test_queued_partial_grant_rechecks_remaining_prefix():
    h = Harness()
    req = h.add("a", 2)
    h.store.prepare_prefetch.side_effect = lambda keys: keys[:1]
    first = h.dispatch()["a"].prefetch_job
    h.complete(first)
    assert not h.ready
    assert h.engine.num_preparing == 1
    assert not h.engine.has_pending_push_work()
    second = h.dispatch()["a"].prefetch_job
    assert set(first.ucm_keys).isdisjoint(second.ucm_keys)
    assert not h.ready
    h.complete(second)
    assert h.ready == [req]
    assert h.engine.get_num_new_matched_tokens(req, 0) == (256, False)
    assert h.engine.get_num_new_matched_tokens(req, 128) == (128, False)


def test_queued_last_grant_and_last_rank_required():
    # A complete three-block prefix fits globally, but a runnable
    # request still owns one slot while the Store filters the first key.
    h = Harness(budget=3, ranks=2)
    h.add("held")
    job = h.dispatch()["held"].prefetch_job
    h.complete(job, 1)
    h.complete(job)
    h.ready.clear()
    req = h.add("a", 3)
    h.local.return_value = 0
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    keys = make_ucm_chunk_ids(req.hashes, group_id=0)
    # Simulate one key filtered by a producer outside the early ledger.
    h.engine._protect_resident_hits = Mock()
    h.store.prepare_prefetch.side_effect = lambda batch: batch[-1:]
    parts = h.dispatch()["a"].prefetch_job.parts
    assert len(parts) == 2
    h.complete(parts[1], 1)
    h.complete(parts[1])
    h.complete(parts[0])
    assert not h.ready
    h.complete(parts[0], 1)
    assert not h.ready
    assert keys[0] not in h.resident
    h.engine.advance(idle=False)
    assert not h.ready
    h.engine.request_finished("a")
    assert h.engine._protected_count == 1
    h.engine.request_finished("held")
    assert not h.engine._protected_count


def test_queued_distinguishes_shared_producer_and_capacity():
    h = Harness(budget=1)
    first = h.add("first", prefix="same")
    other = h.add("other", prefix="same")
    h.add("third")
    jobs = h.dispatch()
    assert list(jobs) == ["first"]
    h.complete(jobs["first"].prefetch_job)
    assert not h.dispatch()
    assert h.ready == [first, other]
    assert h.engine._protected_count == 1
    h.engine.request_finished("first")
    assert h.engine._protected_count == 1
    assert not h.dispatch()
    h.engine.request_finished("other")
    assert list(h.dispatch()) == ["third"]


@pytest.mark.parametrize("after_dispatch", [True, False])
def test_queued_abort_cannot_resurrect_request(after_dispatch):
    h = Harness(ranks=2)
    h.add("old")
    if after_dispatch:
        job = h.dispatch()["old"].prefetch_job
    else:
        h.engine.advance(idle=True)
    assert h.engine.has_pending_push_work()
    h.engine.request_finished("old")
    if after_dispatch:
        assert h.engine._protected_count == 1
        h.complete(job)
        assert h.engine.has_pending_push_work()
        h.complete(job, 1)
    assert not h.ready and not h.engine._ready.preparing
    assert not h.engine._protected_count and not h.engine.has_pending_push_work()
    assert h.store.finish_prefetch.call_count == 1


def test_queued_failed_prefetch_only_allows_recompute():
    h = Harness()
    req = h.add("r")
    job = h.dispatch()["r"].prefetch_job
    h.complete(job, ok=False)
    assert h.ready == [req]
    assert h.engine.get_num_new_matched_tokens(req, 0) == (0, False)
    assert not h.engine._protected_count


def test_queued_capacity_stall_no_hidden_ssd_on_demand():
    # A genuine Store refusal after a partial grant must still trigger the
    # idle fallback. An oversized request now has a shorter bound up front.
    h = Harness(budget=2)
    req = h.add("r", 2)
    h.store.prepare_prefetch.side_effect = lambda keys: () if h.resident else keys[:1]
    first = h.dispatch()["r"].prefetch_job
    h.complete(first)
    assert not h.ready
    h.engine.advance(idle=False)
    assert not h.ready
    h.engine.advance(idle=True)
    assert h.ready == [req]
    h.store.lookup_on_prefix.reset_mock()
    assert h.engine.get_num_new_matched_tokens(req, 0) == (128, False)
    h.store.lookup_on_prefix.assert_not_called()
    h.engine.request_finished("r")
    assert not h.engine._protected_count


def test_queued_hbm_and_resident_hits_require_no_ssd():
    h = Harness()
    a = h.add("a")
    b = h.add("b", 2)
    h.local.return_value = 128
    h.store.lookup_on_prefix.side_effect = lambda keys: (len(keys) - 1, False)
    assert not h.dispatch()
    assert h.ready == [a, b]
    assert h.engine.get_num_new_matched_tokens(a, 128) == (0, False)
    assert h.engine.get_num_new_matched_tokens(b, 128) == (128, False)
    assert h.engine.get_num_new_matched_tokens(b, 256) == (0, False)
    assert h.engine.get_num_new_matched_tokens(b, 0) == (None, False)
    h.repark(h.ready.remove)
    assert not h.dispatch()
    assert h.ready == [a, b]
    assert h.engine.get_num_new_matched_tokens(b, 0) == (256, False)
    assert h.engine._protected_count == 2
    h.store.prepare_prefetch.assert_not_called()


def test_queued_capacity_stall_counts_partial_hbm_chunk_once():
    h = Harness(budget=1)
    req = h.add("r", 2)
    h.local.return_value = 64
    first = h.dispatch()["r"].prefetch_job
    h.complete(first)
    h.engine.advance(idle=True)
    assert h.ready == [req]
    assert h.engine.get_num_new_matched_tokens(req, 64) == (64, False)
    with pytest.raises(RuntimeError, match="protected prefix"):
        h.engine._prepare_load_plan("r", NS(all_ucm_keys=(b"outside",)))
    h.engine.request_finished("r")
    assert not h.engine._protected_count


def test_queued_expired_hbm_requires_every_rank_before_republication():
    h = Harness(ranks=4)
    req = h.add("r", 2)
    h.local.return_value = 256
    assert not h.dispatch()
    assert h.ready == [req]
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    h.repark(h.ready.remove)
    assert not h.ready
    # Even if a subsequent speculative lookup still reports the old prefix,
    # re-preparation must converge without another invalidation cycle.
    job = h.dispatch()["r"].prefetch_job
    for rank in (2, 0, 1):
        h.complete(job, rank)
        assert not h.ready
    h.complete(job, 3)
    assert h.ready == [req]
    assert h.engine.get_num_new_matched_tokens(req, 0) == (256, False)
    assert h.engine.get_num_new_matched_tokens(req, 128) == (128, False)
    assert h.engine._protected_count == 2
    h.engine.request_finished("r")
    assert not h.engine._protected_count


@pytest.mark.parametrize("cancel_at", ["deferred", "preparing", "in_flight"])
def test_queued_expired_hbm_cancellation_retires_only_owned_windows(cancel_at):
    h = Harness(ranks=2)
    req = h.add("r", 2)
    h.local.return_value = 128
    job = h.dispatch()["r"].prefetch_job
    h.complete(job)
    h.complete(job, 1)
    assert h.engine._protected_count == 1
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    if cancel_at != "deferred":
        h.repark(h.ready.remove)
        assert not h.engine._protected_count
    if cancel_at == "in_flight":
        job = h.dispatch()["r"].prefetch_job
    h.engine.request_finished("r")
    h.repark(h.ready.remove)
    assert not h.order._entries
    assert not h.engine._ready.expired and not h.engine._ready.refreshing
    assert (
        not h.engine._ready.entered
        and not h.engine._ready.prefixes
        and not h.engine._ready.preparing
    )
    if cancel_at == "in_flight":
        h.complete(job)
        assert h.engine._protected_count
        h.complete(job, 1)
    assert not h.engine._protected_count and not h.engine.has_pending_push_work()


def test_queued_expired_hbm_keeps_age_and_bypass_limit():
    h = Harness(config={"early_ready_max_bypasses": 1})
    waiting = _ready_queue(h)
    req = h.add("r", 5)
    age = h.engine._ready.entered["r"]
    h.local.return_value = 128
    h.dispatch()
    h.local.return_value = 0
    first = h.add("first", 1)
    h.dispatch()
    assert waiting.popleft() is first
    h.engine.update_state_after_alloc(first, 0)
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    h.repark(waiting.remove)
    assert "r" in h.engine._arrivals
    assert h.engine._ready.entered["r"] == age
    assert not h.dispatch()
    assert h.engine.get_num_new_matched_tokens(req, 0) == (0, False)
    second = h.add("second", 1)
    h.dispatch()
    assert list(waiting) == [req, second]


def test_queued_expired_hbm_refunds_crossing_and_resets_on_preemption():
    h = Harness(config={"early_ready_max_bypasses": 1})
    waiting = _ready_queue(h)
    other = h.add("other", 4)
    h.dispatch()
    req = h.add("r", 5)
    h.local.return_value = 384
    h.dispatch()
    assert list(waiting) == [req, other]
    assert h.order._entries["other"].bypasses
    assert h.engine.get_num_new_matched_tokens(req, 128) == (None, False)
    h.repark(waiting.remove)
    assert not h.order._entries["other"].bypasses
    h.dispatch()
    assert list(waiting) == [other, req]
    assert h.engine.get_num_new_matched_tokens(req, 128) == (0, False)
    for queued in (other, req):
        assert waiting.popleft() is queued
        h.engine.update_state_after_alloc(queued, 0)
    req.num_preemptions += 1
    h.engine.park(req)
    h.dispatch()
    assert h.engine._ready.prefixes["r"].local == 384
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)


def test_queued_expired_hbm_tight_window_cannot_loop():
    h = Harness(budget=1)
    req = h.add("r", 2)
    h.local.return_value = 128
    h.complete(h.dispatch()["r"].prefetch_job)
    assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
    h.repark(h.ready.remove)
    for _ in range(3):
        jobs = h.dispatch()
        if h.ready:
            break
        if jobs:
            h.complete(jobs["r"].prefetch_job)
    assert h.ready == [req]
    assert h.engine.get_num_new_matched_tokens(req, 0) == (128, False)
    h.engine.request_finished("r")
    assert not h.engine._protected_count


def _reordered_waiters():
    h = Harness(budget=1)
    h.add("holder")
    for i in range(10):
        h.add(f"r{i}")
    h.complete(h.dispatch()["holder"].prefetch_job)
    engine = h.engine
    assert len(engine._capacity_waiters) == 10
    first = min(engine._capacity_waiters, key=engine._ready.turn.__getitem__)
    engine._defer(first, engine._continuations[first])
    assert next(iter(engine._capacity_waiters)) != first
    return h, first


def test_queued_frozen_order_before_retry_limit():
    h, first = _reordered_waiters()
    h.engine.request_finished("holder")
    ordered = sorted(h.engine._capacity_waiters, key=h.engine._ready.turn.__getitem__)
    assert first == ordered[0]
    assert h.engine._take_retries() == set(ordered[:8])


def test_queued_frozen_order_when_idle_with_no_progress():
    h, first = _reordered_waiters()
    h.ready.clear()
    h.engine.request_finished("holder")
    h.store.prepare_prefetch.side_effect = lambda keys: ()
    for _ in range(4):
        h.engine.advance(idle=True)
        if h.ready:
            break
    assert [r.request_id for r in h.ready] == [first]


def test_queued_safe_partial_producer_leaves_a_completion_order():
    h = Harness(budget=3)
    a = h.add("a", 3)
    b = h.add("b", 3)
    h.store.prepare_prefetch.side_effect = lambda keys: keys[:1]
    first = h.dispatch()
    assert list(first) == ["a"]
    assert "b" in h.engine._capacity_waiters
    for request in (a, b):
        for _ in range(3):
            jobs = first if first else h.dispatch()
            first = {}
            assert list(jobs) == [request.request_id]
            h.complete(jobs[request.request_id].prefetch_job)
        assert h.ready.pop() == request
        assert h.engine.get_num_new_matched_tokens(request, 0) == (384, False)
        h.engine.request_finished(request.request_id)
    assert not h.engine._protected_count


def test_queued_oversized_prefix_is_complete_without_idle_or_suffix_pins():
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    h = Harness(budget=2)
    req = h.add("long", 5)
    keys = tuple(make_ucm_chunk_ids(req.hashes, group_id=0))
    h.resident.update(keys[2:])
    job = h.dispatch()["long"].prefetch_job
    assert job.ucm_keys == keys[:2]
    h.complete(job)
    assert h.ready == [req]
    assert h.engine.get_num_new_matched_tokens(req, 0) == (256, False)
    assert set(h.engine._resident_windows["long"]) == set(keys[:2])


def test_queued_pin_ceiling_bounds_even_a_full_l1_hit():
    h = Harness(budget=4)
    req = h.add("r", 3)
    h.engine._early_pin_ceiling = 2
    h.store.lookup_on_prefix.side_effect = lambda keys: (len(keys) - 1, False)
    h.engine.advance(idle=False)
    assert h.ready == [req]
    assert h.engine.get_num_new_matched_tokens(req, 0) == (256, False)
    assert h.engine._protected_count == 2


def test_queued_shared_completion_proof_matches_exhaustive_orders():
    from itertools import permutations

    from ucm.integration.vllm.v2.ready_prefix import completion_safe, prefix_length

    assert prefix_length((b"x", b"y", b"x", b"z", b"a", b"b"), 2, 4) == 2
    bounds = {"a": frozenset(b"xyz"), "b": frozenset(b"yzw"), "c": frozenset(b"zwx")}

    def feasible(capacity, held, order):
        remaining = dict(held)
        for key in order:
            if len(bounds[key].union(*remaining.values())) > capacity:
                return False
            del remaining[key]
        return True

    for values in product(range(1, 8), repeat=3):
        held = {
            name: {k for j, k in enumerate(sorted(bounds[name])) if mask & 1 << j}
            for name, mask in zip(bounds, values)
        }
        for capacity in (2, 3, 4):
            expected = any(
                feasible(capacity, held, order) for order in permutations(held)
            )
            assert completion_safe(capacity, bounds, held) == expected


def test_queued_shared_holders_keep_one_charge_until_load_receipts():
    from ucm.integration.vllm.v2.connector_scheduler import JobOperation

    h = Harness(budget=2, ranks=2)
    a = h.add("a", 2, prefix="shared")
    h.add("b", 2, prefix="shared")
    job = h.dispatch()["a"].prefetch_job
    h.complete(job, 1)
    h.complete(job)
    h.dispatch()
    engine = h.engine
    assert engine._protected_count == 2
    assert set(engine._protection_counts.values()) == {2}
    engine.request_finished("b")
    assert set(engine._protection_counts.values()) == {1}
    h.add("c", 2)
    keys = engine._resident_windows["a"]
    load = engine._track_prepared_job(
        engine._allocate_job_id(), JobOperation.LOAD, a.request_id, keys
    )
    engine._handoff_load_credit("a", load)
    engine.update_state_after_alloc(a, 0)
    engine.request_finished("a")
    h.complete(load)
    assert not h.dispatch() and engine._protected_count == 2
    h.complete(load, 1)
    assert list(h.dispatch()) == ["c"]


def test_queued_hbm_bypass_does_not_retire_a_live_producer():
    h = Harness(ranks=2)
    req = h.add("r", 2)
    job = h.dispatch()["r"].prefetch_job
    h.local.return_value = 256
    h.engine.advance(idle=False, model_advanced=True)
    assert h.ready == [req]
    assert h.engine.get_num_new_matched_tokens(req, 256) == (0, False)
    h.engine.update_state_after_alloc(req, 0)
    h.engine.request_finished("r")
    assert h.engine._protected_count == 2
    h.complete(job, 1)
    assert h.engine._protected_count == 2
    h.complete(job)
    assert not h.engine._protected_count
    assert h.ready == [req]
    assert not h.engine._request_states
    assert h.store.finish_prefetch.call_count == 1


@pytest.mark.parametrize("preempted", [False, True])
def test_queued_hbm_bypass_revalidated_while_previous_read_is_active(preempted):
    h = Harness(ranks=2)
    req = h.add("r", 2)
    job = h.dispatch()["r"].prefetch_job
    h.local.return_value = 256
    h.engine.advance(idle=False, model_advanced=True)
    assert h.ready == [req]
    h.local.return_value = 0
    if preempted:
        h.ready.remove(req)
        h.engine.update_state_after_alloc(req, 0)
        req.num_preemptions += 1
        h.engine.park(req)
    else:
        assert h.engine.get_num_new_matched_tokens(req, 0) == (None, False)
        h.repark(h.ready.remove)
    assert not h.dispatch() and not h.ready
    h.complete(job)
    assert not h.dispatch() and not h.ready
    assert h.engine._protected_count == 2
    h.complete(job, 1)
    assert not h.dispatch()
    assert h.ready == [req]
    assert h.engine.get_num_new_matched_tokens(req, 0) == (256, False)
    h.store.prepare_prefetch.assert_called_once()
    h.engine.request_finished("r")
    assert not h.engine._protected_count


def test_queued_hbm_probe_is_bounded_and_preserves_a_shorter_lookup():
    h = Harness(budget=64)
    requests = [h.add(str(i), 2) for i in range(21)]
    jobs = h.dispatch()
    h.local.reset_mock()
    h.local.return_value = 128
    h.engine.advance(idle=False, model_advanced=True)
    assert 0 < h.local.call_count <= 8 and not h.ready
    h.local.return_value = 256
    for _ in range(3):
        h.engine.advance(idle=False, model_advanced=True)
    assert len(h.ready) == len(requests)
    for req in requests:
        h.engine.request_finished(req.request_id)
        h.complete(jobs[req.request_id].prefetch_job)
    assert not h.engine._protected_count and not h.engine._pending_jobs


def test_queued_hbm_covers_external_end_but_not_newly_published_suffix():
    h = Harness()
    req = h.add("r", 3)
    h.store.lookup_on_prefix.side_effect = lambda keys: (min(len(keys), 2) - 1, True)
    job = h.dispatch()["r"].prefetch_job
    h.local.return_value = 256
    h.engine.advance(idle=False, model_advanced=True)
    assert not h.ready
    assert h.engine._request_states["r"].hbm_hit_tokens == 0
    h.store.lookup_on_prefix.side_effect = lambda keys: (-1, False)
    h.engine.advance(idle=False, model_advanced=True)
    assert h.ready == [req]
    h.complete(job)
    assert h.ready == [req] and not h.engine._protected_count


@pytest.mark.parametrize("running_tokens, expected", [(0, ["b", "c"]), (5, ["c", "b"])])
def test_scheduler_places_ready_requests_using_prefix_and_budget(
    running_tokens, expected
):
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue

    from ucm.integration.vllm.v2.early_scheduler import EarlyScheduler, _ReadyOrder

    scheduler = NS(
        waiting=FCFSRequestQueue(),
        running=(
            [NS(num_tokens=running_tokens, num_computed_tokens=0)]
            if running_tokens
            else []
        ),
        max_num_scheduled_tokens=8,
        max_num_running_reqs=3,
        scheduler_config=NS(enable_chunked_prefill=True),
        _ready_order=_ReadyOrder(1),
        _is_blocked_waiting_status=lambda _: False,
        deferred_waiting=Mock(),
    )
    # Equal prompt lengths leave different amounts of compute after the KV hit.
    for key, prefix in (("b", 2), ("c", 6)):
        req = NS(request_id=key, num_tokens=8, status=None)
        EarlyScheduler._enqueue_ready(scheduler, req, prefix)
    assert [req.request_id for req in scheduler.waiting] == expected


def test_queued_batch_position_accounts_for_running_work_and_ties():
    from ucm.integration.vllm.v2.early_scheduler import BatchBudget

    # Both requests finish together when there is room. One running
    # prefill leaves space only for the short one in the current step.
    assert BatchBudget(8, 3, (), True).position([6], 2, 0) == 1
    assert BatchBudget(8, 3, (5,), True).position([6], 2, 0) == 0
    assert BatchBudget(8, 1, (5,), True).position([6], 2, 0) == 1
    assert BatchBudget(8, 3, (5,), True).position([6], 2, 1) == 1
    assert BatchBudget(8, 3, (), True).position([17], 2, 0) == 0


def test_queued_batch_position_matches_step_replay():
    from ucm.integration.vllm.v2.early_scheduler import BatchBudget

    def replay(budget, queue):
        remaining = list(budget.running) + queue
        steps = total = 0
        while remaining:
            steps += 1
            available = budget.tokens
            for _ in range(budget.sequences):
                if not remaining or not available:
                    break
                if not budget.chunked and remaining[0] > available:
                    break
                used = min(remaining[0], available)
                remaining[0] -= used
                available -= used
                if remaining[0]:
                    break
                if len(remaining) <= len(queue):
                    total += steps
                remaining.pop(0)
        return total

    for running, chunked, slots in product(((), (2,)), (False, True), (1, 3)):
        budget = BatchBudget(4, slots, running, chunked)
        for a, b, incoming in product((1, 3, 7) if chunked else (1, 3, 4), repeat=3):
            order = [a, b]
            scores = [
                replay(budget, order[:gap] + [incoming] + order[gap:])
                for gap in range(3)
            ]
            for start in range(3):
                expected = min(range(start, 3), key=lambda i: (scores[i], -i))
                assert budget.position(order, incoming, start) == expected


def test_queued_frozen_turn_progress_under_continuous_arrivals():
    h = Harness(budget=3)
    h.store.prepare_prefetch.side_effect = lambda keys: keys[:1]
    h.add("a", 3)
    h.add("b", 3)
    done = []
    for i in range(10):
        for meta in h.dispatch().values():
            h.complete(meta.prefetch_job)
        while h.ready:
            req = h.ready.pop(0)
            assert h.engine.get_num_new_matched_tokens(req, 0) == (384, False)
            done.append(req.request_id)
            h.engine.request_finished(req.request_id)
        if "b" in done:
            break
        h.add(f"later-{i}", 3)
    assert done[:2] == ["a", "b"]
    for key in list(h.engine._ready.preparing):
        h.engine.request_finished(key)
    assert not h.engine._pending_jobs and not h.engine._protected_count


@pytest.mark.parametrize("cancel", [False, True])
def test_queued_late_failed_prefetch_after_hbm_promotion(cancel):
    h = Harness(ranks=2)
    req = h.add("r", 2)
    job = h.dispatch()["r"].prefetch_job
    h.local.return_value = 256
    h.engine.advance(idle=False, model_advanced=True)
    assert h.ready == [req]
    if cancel:
        h.engine.request_finished("r")
    h.complete(job, ok=False)
    assert h.engine._protected_count == 2
    h.complete(job, 1)
    assert not h.engine._protected_count
    assert not h.engine._pending_jobs
    if not cancel:
        assert h.engine.get_num_new_matched_tokens(req, 256) == (0, False)
        h.engine.update_state_after_alloc(req, 0)
        h.engine.request_finished("r")
    assert not h.engine._request_states and not h.engine._ready.prefixes
    assert not h.engine._ready.bounds and not h.engine._ready.hbm_probes


def test_queued_proof_rejects_resident_pin_that_strands_both_readers():
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    h = Harness(budget=3)
    h.add("a", 3)
    h.store.prepare_prefetch.side_effect = lambda keys: keys[:1]
    job = h.dispatch()["a"].prefetch_job
    req = h.add("b", 3)
    keys = tuple(make_ucm_chunk_ids(req.hashes, group_id=0))
    h.resident.add(keys[1])
    h.engine.advance(idle=False)
    assert h.engine._protected_count == 1
    assert "b" not in h.engine._resident_windows
    assert "b" in h.engine._capacity_waiters
    h.complete(job)
    h.engine.request_finished("b")
    h.engine.request_finished("a")
    assert not h.engine._protected_count


@pytest.mark.parametrize("receipt_first", [True, False])
def test_queued_partial_hbm_expiry_preserves_frozen_turn(receipt_first):
    h = Harness(budget=3)
    req = h.add("r", 3)
    engine = h.engine
    h.store.prepare_prefetch.side_effect = lambda keys: keys[:1]
    job = h.dispatch()["r"].prefetch_job
    turn = engine._ready.turn["r"]
    age = engine._continuations["r"]
    h.local.return_value = 384
    engine.advance(idle=False, model_advanced=True)
    assert h.ready == [req]
    if receipt_first:
        h.complete(job)
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    h.repark(h.ready.remove)
    if not receipt_first:
        h.complete(job)
    assert engine._continuations["r"] == age
    assert engine._ready.turn["r"] == turn
    assert "r" not in engine._arrivals
    h.local.return_value = 0
    h.add("late")
    resumed = h.dispatch()
    assert next(iter(resumed)) == "r"
    assert engine._ready.turn["r"] == turn
    for key in ("r", "late"):
        engine.request_finished(key)
    for metadata in resumed.values():
        h.complete(metadata.prefetch_job)
    assert not engine._ready.turn and not engine._protected_count


@pytest.mark.parametrize("observed", [False, True])
def test_queued_resident_tail_yields_the_last_free_slot_to_the_head(observed):
    from ucm.integration.vllm.v2.runtime import make_ucm_chunk_ids

    h = Harness(budget=2)
    h.add("other")
    h.complete(h.dispatch()["other"].prefetch_job)
    req = h.add("partial", 2)
    keys = tuple(make_ucm_chunk_ids(req.hashes, group_id=0))
    h.resident.add(keys[1])
    if observed:
        h.engine._observer = Mock()
        h.engine._observer.end.return_value = keys[0]
    job = h.dispatch()["partial"].prefetch_job
    assert job.ucm_keys == keys[:1]
    assert h.engine._protected_count == 2
    h.complete(job)
    assert h.engine._resident_windows["partial"] == keys[:1]
    assert not h.dispatch()
    assert "partial" in h.engine._capacity_waiters
    h.engine.request_finished("other")
    assert not h.dispatch()
    assert h.engine.get_num_new_matched_tokens(req, 0) == (256, False)
    assert h.engine._resident_windows["partial"] == keys
    h.engine.request_finished("partial")
    assert not h.engine._protected_count
