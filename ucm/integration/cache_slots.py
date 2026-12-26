# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cache2 per-rank sizing. A slot holds one physical Store shard."""

from dataclasses import dataclass
from typing import NamedTuple

GIB = 1 << 30
DUMP_STEPS = 8


def ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


class SlotBounds(NamedTuple):
    """Only minimum is mandatory. Load and eight-step estimates are advisory."""

    minimum: int
    load: int
    recommended: int

    def log_fields(self, available: int) -> str:
        """Show the workload estimate separately from any explicit reserve."""
        fields = f"slots_per_rank={available}"
        if self.load:
            fields += f" slots_for_max_len_request={self.load}"
        if self.minimum > 1:
            fields += f" min_slots_per_rank={self.minimum}"
        return fields


@dataclass(frozen=True)
class CacheSlots:
    load: int
    dump_step: int

    @classmethod
    def estimate(
        cls,
        pages: int,
        step_pages: int,
        fill_ranks: int,
        *,
        dump_ranks: int | None = None,
    ) -> "CacheSlots":
        # A partial step still needs a whole slot.
        return cls(
            ceil_div(pages, fill_ranks),
            ceil_div(step_pages, dump_ranks if dump_ranks is not None else fill_ranks),
        )

    @staticmethod
    def is_memory_only(config: dict) -> bool:
        return (config.get("store_pipeline") or "Cache") in ("Cache", "Cache|Empty")

    @staticmethod
    def capacity_hint(scope: str, load_gib: int, recommended_gib: int | None) -> str:
        """Format the per-rank estimates shared by startup and registration diagnostics."""
        hint = (
            f" Estimated cache_rank_capacity_gb for {scope}: "
            f"longest Load={load_gib} GiB/rank"
        )
        if recommended_gib is not None:
            hint += (
                f", recommended minimum (Load + {DUMP_STEPS} Dump steps)="
                f"{recommended_gib} GiB/rank"
            )
        return hint + "."

    def bounds(self, config: dict, ranks: int, dump_layers: int = 1) -> SlotBounds:
        """Keep the physical minimum independent of the model's context length."""
        reserve = config.get("cache_load_exclusive_buffer_number")
        if reserve is None:
            reserve = 0
        if type(reserve) is not int or reserve < 0:
            raise ValueError(
                "cache_load_exclusive_buffer_number must be a non-negative integer"
            )
        reserved = ceil_div(reserve, ranks)
        # Cache2 always requires at least one non-exclusive slot. Load can
        # use the entire partition, including any explicitly reserved slots.
        floor = reserved + 1
        if self.is_memory_only(config):
            return SlotBounds(floor, 0, floor)
        # Layers can overlap but each completed transfer releases its pins.
        # Neither the overlap nor a slow backend is a startup constraint.
        recommended = (
            max(self.load, reserved) + DUMP_STEPS * self.dump_step * dump_layers
        )
        return SlotBounds(floor, self.load, max(floor, recommended))
