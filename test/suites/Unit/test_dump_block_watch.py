# SPDX-License-Identifier: Apache-2.0
"""Coverage for the sliding-window dump watch.

A FAWA dump does not have to be waited on right after it is submitted. It only
has to be waited on before the step that can overwrite one of the blocks it
reads, and a sliding window says exactly when that happens: once the window
start passes a block, ``remove_skipped_blocks`` frees it and a later request can
write it.

Two halves are pinned down here: the arithmetic that turns window progress into
dropped block ids (``_note_window_recycles``), and the id bookkeeping that
carries them scheduler -> worker (``_DumpBlockWatch``). Anything the watch cannot
cover must be reported as "dropped" so the caller falls back to waiting.
"""

import ast
from dataclasses import dataclass, field
from pathlib import Path
from types import MethodType
from types import SimpleNamespace as NS
from typing import Optional

import numpy as np

HMA_PATH = (
    Path(__file__).resolve().parents[3]
    / "ucm"
    / "integration"
    / "vllm"
    / "hma_connector.py"
)

BLOCK_SIZE = 128


def _load_nodes(names):
    """Exec the named top-level and class-level definitions from the connector."""

    tree = ast.parse(HMA_PATH.read_text())
    wanted = {}
    # The dataclasses must be real: _generate_dispatch_meta constructs them.
    needed = set(names) | {"FAWARequestMeta", "FAWARequestDispatchMeta"}
    for node in ast.walk(tree):
        name = getattr(node, "name", None)
        if name in needed:
            wanted[name] = node
    missing = needed - set(wanted)
    assert not missing, f"missing definitions: {sorted(missing)}"

    namespace = {
        "dataclass": dataclass,
        "field": field,
        "FAWADumpTask": object,
        "UCMFAWAConnectorMetadata": object,
        "Optional": Optional,
        "np": np,
        "logger": NS(error=lambda *a, **k: None),
    }
    for name in ("FAWARequestMeta", "FAWARequestDispatchMeta", *sorted(names)):
        module = ast.Module(body=[wanted[name]], type_ignores=[])
        ast.fix_missing_locations(module)
        exec(compile(module, str(HMA_PATH), "exec"), namespace)
    return namespace


_ns = _load_nodes(
    {
        "_DumpBlockWatch",
        "_note_window_recycles",
        "_generate_dispatch_meta",
        "_slice_group_block_ids",
        "_drain_best_effort_dump_tasks",
    }
)
Watch = _ns["_DumpBlockWatch"]
note_window_recycles = _ns["_note_window_recycles"]
generate_dispatch_meta = _ns["_generate_dispatch_meta"]
slice_group_block_ids = _ns["_slice_group_block_ids"]
drain_best_effort_dump_tasks = _ns["_drain_best_effort_dump_tasks"]
RequestMeta = _ns["FAWARequestMeta"]


class FakeConnector:
    """The state ``_note_window_recycles`` reads, without the connector."""

    def __init__(self, watch, window_group_ids, group_metas):
        self._dump_watch = watch
        self.window_group_ids = window_group_ids
        self.group_metas = group_metas


def make_connector(*, window_groups=(1,), windows=(128,), block_ids=None):
    """Build a connector whose window groups are group ids 1, 2, ..."""

    num_groups = max(window_groups, default=0) + 1
    watch = Watch()
    group_metas = {
        group_id: NS(token_block_size=BLOCK_SIZE, tail_tokens=windows[index])
        for index, group_id in enumerate(window_groups)
    }
    if block_ids is None:
        block_ids = [[index * 10 for index in range(64)] for _ in range(num_groups)]
    # Pad the shorter group tables the way a partially allocated request looks.
    block_ids = [list(ids) for ids in block_ids]
    block_ids += [[] for _ in range(num_groups - len(block_ids))]
    connector = FakeConnector(watch, list(window_groups), group_metas)
    return connector, watch, NS(vllm_block_ids=block_ids)


# -- id bookkeeping ---------------------------------------------------------


def test_take_recycled_reports_each_id_once():
    watch = Watch()
    watch.mark_recycled([3, 4])
    watch.mark_recycled([4, 5])

    assert watch.take_recycled() == frozenset({3, 4, 5})
    # take_recycled() starts the next step from scratch.
    assert watch.take_recycled() == frozenset()


def test_merged_ids_accumulate_across_steps():
    watch = Watch()
    watch.merge_recycled(frozenset({1}))
    watch.merge_recycled({2})

    assert watch.needs_wait([NS(block_ids=frozenset({1, 2}))]) is True


def test_needs_wait_is_false_until_a_block_is_dropped():
    watch = Watch()

    assert watch.needs_wait([NS(block_ids=frozenset({7, 8}))]) is False


def test_needs_wait_ignores_unrelated_batches():
    watch = Watch()
    watch.merge_recycled(frozenset({5}))

    assert watch.needs_wait([NS(block_ids=frozenset({7, 8}))]) is False
    assert watch.needs_wait([NS(block_ids=frozenset({7, 5}))]) is True


def test_needs_wait_without_block_coverage_waits():
    watch = Watch()
    watch.merge_recycled(frozenset({1}))

    assert watch.needs_wait([NS(block_ids=frozenset())]) is True


def test_prune_forgets_ids_no_inflight_batch_needs():
    watch = Watch()
    watch.merge_recycled(frozenset({1, 2, 3}))

    watch.prune({2, 3})

    assert watch.needs_wait([NS(block_ids=frozenset({1}))]) is False
    assert watch.needs_wait([NS(block_ids=frozenset({2}))]) is True


# -- window arithmetic ------------------------------------------------------


def test_window_advance_marks_the_block_that_left():
    connector, watch, req_meta = make_connector(windows=(BLOCK_SIZE,))

    # A 128-token window over 128-token blocks holds exactly one block, so
    # advancing from 128 to 256 computed tokens drops block index 0.
    note_window_recycles(connector, req_meta, 128, 256)

    assert watch.take_recycled() == frozenset({0})


def test_no_window_progress_marks_nothing():
    connector, watch, req_meta = make_connector(windows=(BLOCK_SIZE,))

    # Both starts round down to block 0: the second block is still held.
    note_window_recycles(connector, req_meta, 128, 200)

    assert watch.take_recycled() == frozenset()


def test_a_step_without_progress_marks_nothing():
    connector, watch, req_meta = make_connector(windows=(BLOCK_SIZE,))

    note_window_recycles(connector, req_meta, 256, 256)
    note_window_recycles(connector, req_meta, 256, 128)

    assert watch.take_recycled() == frozenset()


def test_several_blocks_drop_at_once():
    connector, watch, req_meta = make_connector(windows=(2 * BLOCK_SIZE,))

    # A 256-token window: 128 -> 640 computed tokens moves the start from block
    # 0 to block 3, dropping the first three blocks of the group.
    note_window_recycles(connector, req_meta, 128, 640)

    assert watch.take_recycled() == frozenset({0, 10, 20})


def test_full_attention_groups_never_mark():
    connector, watch, req_meta = make_connector(window_groups=(), windows=())

    note_window_recycles(connector, req_meta, 4096, 8192)

    assert watch.take_recycled() == frozenset()


def test_sequence_shorter_than_the_window_never_marks():
    connector, watch, req_meta = make_connector(windows=(4 * BLOCK_SIZE,))

    note_window_recycles(connector, req_meta, 128, 384)

    assert watch.take_recycled() == frozenset()


def test_group_without_tail_tokens_is_skipped():
    connector, watch, req_meta = make_connector(windows=(0,))

    note_window_recycles(connector, req_meta, 128, 1024)

    assert watch.take_recycled() == frozenset()


def test_missing_blocks_for_a_group_are_ignored():
    connector, watch, req_meta = make_connector(
        windows=(BLOCK_SIZE,), block_ids=[[], []]
    )

    note_window_recycles(connector, req_meta, 128, 256)

    assert watch.take_recycled() == frozenset()


def test_ids_beyond_the_allocated_blocks_are_truncated():
    connector, watch, req_meta = make_connector(
        windows=(BLOCK_SIZE,), block_ids=[[], [0]]
    )

    # The window wants block index 0..2 but only one block was allocated.
    note_window_recycles(connector, req_meta, 128, 512)

    assert watch.take_recycled() == frozenset({0})


def test_two_window_groups_are_tracked_independently():
    connector, watch, req_meta = make_connector(
        window_groups=(1, 2),
        windows=(BLOCK_SIZE, 2 * BLOCK_SIZE),
        # Group 0 is a full-attention group, so it holds no window blocks.
        block_ids=[[], [0, 1, 2, 3], [10, 11, 12, 13]],
    )

    note_window_recycles(connector, req_meta, 128, 384)

    # Group 1 (128-token window) drops blocks 0 and 1; group 2 (256-token
    # window) only moves from block 0 to block 1.
    assert watch.take_recycled() == frozenset({0, 1, 10})


# -- the two halves together ------------------------------------------------


def test_dropped_blocks_reach_the_worker_and_decide_the_wait():
    connector, watch, req_meta = make_connector(windows=(BLOCK_SIZE,))
    in_flight = [NS(block_ids=frozenset({0, 10}))]

    note_window_recycles(connector, req_meta, 128, 256)
    assert watch.needs_wait(in_flight) is False

    watch.merge_recycled(watch.take_recycled())

    assert watch.needs_wait(in_flight) is True


def test_a_dump_of_retained_blocks_is_never_waited_for():
    connector, watch, req_meta = make_connector(window_groups=())
    in_flight = [NS(block_ids=frozenset({0, 10}))]

    for start in range(128, 4096, BLOCK_SIZE):
        note_window_recycles(connector, req_meta, start, start + BLOCK_SIZE)
        watch.merge_recycled(watch.take_recycled())

    assert watch.needs_wait(in_flight) is False


def test_the_helper_is_inert_without_a_watch():
    connector, _, req_meta = make_connector(windows=(BLOCK_SIZE,))
    connector._dump_watch = None

    note_window_recycles(connector, req_meta, 128, 4096)
    # Test doubles built from the class body have no watcher at all.
    note_window_recycles(NS(), NS(vllm_block_ids=[[]]), 128, 4096)


# -- dispatch-level recycle tracking ----------------------------------------


def _make_dispatch_connector(*, window=2 * BLOCK_SIZE):
    """A connector double rich enough to run ``_generate_dispatch_meta``."""

    watch = Watch()
    connector = NS(
        _dump_watch=watch,
        group_metas={
            0: NS(token_block_size=BLOCK_SIZE),
            1: NS(
                token_block_size=BLOCK_SIZE,
                tail_tokens=window,
                tail_blocks=window // BLOCK_SIZE,
            ),
        },
        hash_block_size=BLOCK_SIZE,
        window_group_ids=[1],
        transient_group_ids=set(),
        wa_dump_block_wise=False,
    )
    connector._note_window_recycles = MethodType(note_window_recycles, connector)
    connector._slice_group_block_ids = MethodType(slice_group_block_ids, connector)
    return connector, watch, MethodType(generate_dispatch_meta, connector)


def test_decode_progress_still_marks_recycles_past_the_prompt():
    """The last prefill dump stays in flight; decode recycles its block later.

    ``num_token_ids`` freezes at the prompt length, so the dump boundary stops
    there — but the sliding window follows the real scheduled position and
    keeps dropping blocks during decode. Dropping those marks must not stop at
    the prompt boundary or the in-flight dump is overwritten unwatched.
    """

    connector, watch, gen = _make_dispatch_connector()
    worker_watch = Watch()
    req_meta = RequestMeta(
        ucm_block_ids=[b"h0", b"h1", b"h2", b"h3"],
        num_token_ids=4 * BLOCK_SIZE,
    )

    # Prefill in two 256-token chunks; the second chunk's dump stays in flight.
    gen(req_meta, 2 * BLOCK_SIZE, ([0, 1], [10, 11]))
    dispatch = gen(req_meta, 2 * BLOCK_SIZE, ([2, 3], [12, 13]))
    assert dispatch.dump_keys == [b"h2", b"h3"]
    batch = NS(
        task="dump-task",
        block_ids=frozenset(
            block_id for row in dispatch.dump_vllm_block_ids for block_id in row
        ),
        label="req-dump",
        key_count=2,
        event_handle=1,
    )
    # Prefill drops WA blocks 10 and 11, which this batch does not read.
    worker_watch.merge_recycled(watch.take_recycled())
    assert worker_watch.needs_wait([batch]) is False

    # 127 decode tokens: the window slides but has not passed WA block 12 yet.
    for _ in range(127):
        gen(req_meta, 1, ([], []))
        worker_watch.merge_recycled(watch.take_recycled())
    assert worker_watch.needs_wait([batch]) is False

    # The 128th decode token pushes the window start past WA block 12, which
    # the in-flight prefill dump still reads.
    gen(req_meta, 1, ([], []))
    worker_watch.merge_recycled(watch.take_recycled())
    assert worker_watch.needs_wait([batch]) is True

    # The dump boundary stayed at the prompt; only the recycle tracking moved.
    assert req_meta.token_processed == 4 * BLOCK_SIZE
    assert req_meta.sched_processed == 5 * BLOCK_SIZE

    # And the drain actually waits for the batch before the block is reused.
    waited = []
    worker = NS(
        _dump_watch=worker_watch,
        tp_dump_tasks={("req",): [batch]},
        _rank_consistency=NS(wait_dump=waited.append),
        device=NS(destroy_event_handle=lambda handle: None),
        _record_counter=lambda *args: None,
    )
    drain_best_effort_dump_tasks(worker, None)
    assert waited == ["dump-task"]
    assert worker.tp_dump_tasks == {}


# -- drain conditions --------------------------------------------------------


def _make_drain_worker(watch, tp_dump_tasks, waited):
    return NS(
        _dump_watch=watch,
        tp_dump_tasks=tp_dump_tasks,
        _rank_consistency=NS(wait_dump=waited.append),
        device=NS(destroy_event_handle=lambda handle: None),
        _record_counter=lambda *args: None,
    )


def _batch(task, block_ids, event_handle):
    return NS(
        task=task,
        block_ids=frozenset(block_ids),
        label=task,
        key_count=len(block_ids),
        event_handle=event_handle,
    )


def test_drain_combines_explicit_preemption_and_recycled_blocks():
    """A preempted request and an unrelated recycled batch drain together."""

    watch = Watch()
    watch.merge_recycled(frozenset({9}))
    waited = []
    worker = _make_drain_worker(
        watch,
        {
            ("a",): [_batch("task-a", {1, 2}, 1)],
            ("b",): [_batch("task-b", {9}, 2)],
            ("c",): [_batch("task-c", {50}, 3)],
        },
        waited,
    )

    drain_best_effort_dump_tasks(worker, {"a"})

    # "task-a" is explicit; "task-b" reads the block the window dropped in the
    # same step. Only the untouched batch survives.
    assert waited == ["task-a", "task-b"]
    assert list(worker.tp_dump_tasks) == [("c",)]


def test_drain_without_a_watch_keeps_legacy_semantics():
    waited = []
    worker = _make_drain_worker(
        None,
        {
            ("a",): [_batch("task-a", {1}, 1)],
            ("b",): [_batch("task-b", {2}, 2)],
        },
        waited,
    )
    del worker._dump_watch

    # Explicit ids drain only their own batches...
    drain_best_effort_dump_tasks(worker, {"a"})
    assert waited == ["task-a"]
    # ...and no ids still drain everything, exactly as before the watch.
    drain_best_effort_dump_tasks(worker, None)
    assert waited == ["task-a", "task-b"]
    assert worker.tp_dump_tasks == {}
