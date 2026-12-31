# SPDX-License-Identifier: MIT
"""Model construction and KV specification hooks for vLLM 0.35."""

from .meta_model import make_model
from .specs import collect_layer_configs, native_kv_head_partitions

__all__ = ["collect_layer_configs", "make_model", "native_kv_head_partitions"]
