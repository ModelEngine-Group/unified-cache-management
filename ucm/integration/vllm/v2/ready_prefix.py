"""Prefix validity and capacity checks for requests awaiting KV preparation."""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from vllm.v1.request import Request


def prefix_length(keys: tuple[bytes, ...], width: int, capacity: int) -> int:
    """Count contiguous complete chunks fitting the unique-block budget.

    Args:
        keys: Chunk-major lookup keys, including every shard.
        width: Number of keys required for a complete chunk.
        capacity: Maximum protected unique blocks.

    Returns:
        Number of usable chunks, excluding any partial final chunk.
    """
    if len(keys) <= capacity:
        return len(keys) // width
    seen = set()
    for index, block in enumerate(keys):
        seen.add(block)
        if len(seen) > capacity:
            return index // width
    return len(keys) // width


def completion_safe(
    capacity: int,
    bounds: Mapping[str, frozenset[bytes]],
    held: Mapping[str, set[bytes]],
) -> bool:
    """Check whether all partial holders can finish in some order.

    Args:
        capacity: Early logical window, after reserving demand space.
        bounds: Maximum prefix dependencies for each preparing request.
        held: Unique references by partial holder after a proposed grant.

    Returns:
        True if a sequence of completions exists. Already runnable requests
        and final LOADs can release independently and do not enter this
        simulation. Actual availability is checked against all live credits.
    """
    owners = Counter(block for blocks in held.values() for block in blocks)
    free = capacity - len(owners)
    if free < 0:
        return False
    pending = list(held)
    live = set(owners)
    while pending:
        blocked = []
        for key in pending:
            if len(bounds[key] - live) > free:
                blocked.append(key)
                continue
            # Only the last reference frees a slot. Removing one live key
            # increases both free and any dependent's missing count by one.
            for block in held[key]:
                owners[block] -= 1
                if not owners[block]:
                    live.remove(block)
                    free += 1
        if len(blocked) == len(pending):
            return False
        pending = blocked
    return True


@dataclass(frozen=True)
class _ReadyPrefix:
    """A snapshot of the local prefix followed by protected L1 chunks."""

    attempt: int
    local: int
    end: int


class ReadyPrefixes:
    """Track protected prefixes. Only the TTFT scheduler subscribes to changes."""

    def __init__(
        self,
        local_prefix: Callable[[Request], int] | None = None,
        on_ready: Callable[[Request, int], None] | None = None,
        allocated: Callable[[str], None] | None = None,
        cancelled: Callable[[str], None] | None = None,
    ) -> None:
        self.local_prefix = local_prefix
        self.on_ready = on_ready
        self.allocated = allocated
        self.cancelled = cancelled
        self.preparing: dict[str, Request] = {}
        self.prefixes: dict[str, _ReadyPrefix] = {}
        self.expired: dict[str, Request] = {}
        self.refreshing: set[str] = set()
        self.entered: dict[str, float] = {}
        self.hbm_probes: OrderedDict[str, None] = OrderedDict()
        self.after_io: set[str] = set()
        self.probes_left = 0
        self.bounds: dict[str, frozenset[bytes]] = {}
        self.completed: set[str] = set()
        self.sequence = count()
        self.turn: dict[str, int] = {}

    def publish(self, key: str, local: int, end: int, *, hbm_only: bool) -> None:
        request = self.preparing.pop(key)
        self.hbm_probes.pop(key, None)
        self.bounds.pop(key, None)
        self.prefixes[key] = _ReadyPrefix(request.num_preemptions, local, end)
        self.refreshing.discard(key)
        if self.on_ready is not None:
            self.on_ready(request, end)
        if not hbm_only:
            self.turn.pop(key, None)
        self.completed.discard(key)

    def release(self, key: str, *, allocated: bool) -> None:
        """Report only published attempts, including those being refreshed."""
        if key not in self.entered:
            return
        self.preparing.pop(key, None)
        self.expired.pop(key, None)
        self.hbm_probes.pop(key, None)
        self.after_io.discard(key)
        self.entered.pop(key, None)
        self.bounds.pop(key, None)
        self.completed.discard(key)
        self.turn.pop(key, None)
        if self.prefixes.pop(key, None) is not None or key in self.refreshing:
            self.refreshing.discard(key)
            notify = self.allocated if allocated else self.cancelled
            if notify is not None:
                notify(key)
