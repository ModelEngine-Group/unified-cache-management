"""Cache observations, HRRN offers and V2 prefetch grant metadata."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

from .store_client import PreparedJob

_KEY_BYTES = 16


class PrefixObserver:
    """Read the hits that Posix returned for Cache's missing subsequence."""

    def __init__(self, proxy_file: str) -> None:
        # Use the very same plugin object as the Store pipeline. The GIL may
        # be released in LookupOnPrefix; the native thread is preserved.
        library = Path(proxy_file).with_name("libucm_store_lookupobserver.so")
        self._plugin = ctypes.CDLL(str(library))
        self._begin = self._plugin.UCBeginPrefixObservation
        self._begin.argtypes = []
        self._begin.restype = ctypes.c_bool
        self._end = self._plugin.UCEndPrefixObservation
        self._end.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._end.restype = ctypes.c_int64

    def begin(self) -> bool:
        return self._begin()

    def end(self) -> bytes | None:
        data = ctypes.c_void_p()
        count = self._end(ctypes.byref(data))
        if count < 0:
            return None
        return ctypes.string_at(data, count * _KEY_BYTES)


def scoring_keys(
    matched: tuple[bytes, ...], lower: bytes | None
) -> tuple[bytes, ...] | None:
    """Restrict a lower verdict to the connector's final external prefix.

    Args:
        matched: Post-truncation keys, including any ready L1 slots.
        lower: Packed lower hit subsequence from this lookup.

    Returns:
        Keys contributing to work, or None for a missing or ambiguous verdict.
    """
    if not lower or len(lower) % _KEY_BYTES:
        return None
    if len(lower) == len(matched) * _KEY_BYTES and lower == b"".join(matched):
        return matched
    # A final partial shard group or the EAGLE suffix may have been dropped.
    # Only a prefix of the lower hits can therefore appear in matched.
    pos = 0
    work = []
    for key in matched:
        if lower.startswith(key, pos) and len(key) == _KEY_BYTES:
            work.append(key)
            pos += _KEY_BYTES
            if pos == len(lower):
                break
    return tuple(work) if work else None


@dataclass(frozen=True)
class _Offer:
    request_id: str
    entered: float
    tokens: int
    keys: tuple[bytes, ...]
    lower_keys: tuple[bytes, ...] | None = None

    def priority(self, now: float) -> tuple[float, float, str]:
        # Lookup excludes published L1 hits. An open window prevents duplicate
        # reads but its producer may still be filling the block. Without a
        # reliable observation, charge the entire matched prefix.
        work = len(self.keys if self.lower_keys is None else self.lower_keys)
        ratio = 1 + (now - self.entered) / max(1, work)
        return -ratio, self.entered, self.request_id


@dataclass(frozen=True)
class _CapacityWaiter:
    generation: int
    preemptions: int
    producer_keys: tuple[bytes, ...]
    store_pins: int | None


@dataclass(frozen=True)
class PrefetchGroup(PreparedJob):
    """One request's metadata slot carrying independently paired V2 jobs."""

    parts: tuple[PreparedJob, ...]
