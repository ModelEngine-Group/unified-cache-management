# SPDX-License-Identifier: MIT
"""The extra contract between the case process and its vLLM workers.

The workers keep vLLM's own protocol; the model check adds three collective
RPCs on top of it and drives them through three phases. Both ends import the
names from here, so a rename cannot leave the two sides disagreeing.
"""

from __future__ import annotations

# Extra collective RPCs the workers implement beyond vLLM's own.
BEGIN_PHASE = "begin_phase"
PHASE_RESULT = "phase_result"
CONNECTOR_CHUNK_SIZE = "connector_chunk_size"
# vLLM's EngineCore calls this one itself, so the name must match its hook.
KV_CONNECTOR_HANDSHAKE = "get_kv_connector_handshake_metadata"

WORKER_RPCS = (BEGIN_PHASE, PHASE_RESULT, CONNECTOR_CHUNK_SIZE)


class Phase:
    """The three passes one case runs through the engine."""

    COLD = "cold"
    NEGATIVE = "negative"
    HOT = "hot"
