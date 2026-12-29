# SPDX-License-Identifier: MIT
"""Model construction and KV specification hooks for vLLM 0.34."""

from ...common.meta_model import make_model
from .specs import collect_specs, native_kv_head_partitions

__all__ = ["collect_specs", "make_model", "native_kv_head_partitions"]
