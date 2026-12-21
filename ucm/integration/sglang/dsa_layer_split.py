"""Device-pool and prefetch hooks for UCM's DSA layer split."""

from functools import wraps

from sglang.srt.mem_cache.hicache_storage import PoolName

from ucm.integration.sglang.patch.v0520.layerwise_load_counter import (
    LayerWiseLoadCounter,
)


def build_device_pool_group(pool, page_size, layers):
    from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
        DevicePoolEntry,
        DevicePoolGroup,
    )

    if pool.page_size != page_size:
        raise ValueError("DSA KV page size must match the tree page size.")
    mapping = {layer: index for index, layer in enumerate(layers)}
    entries = []
    for name, buffers in (
        (PoolName.KV, pool.kv_buffer),
        (PoolName.INDEXER, pool.index_k_with_scale_buffer),
    ):
        selected = [buffers[layer - pool.start_layer] for layer in layers]
        if any(not buffer.shape[0] for buffer in selected):
            raise ValueError(f"DSA layer split requires {name} on every owned layer.")
        entries.append(
            DevicePoolEntry(
                name=name,
                indices_from_pool=PoolName.KV,
                device_pool=pool,
                components=[selected],
                layer_mapping=mapping,
                page_size=page_size,
                rows_are_pages=(name == PoolName.INDEXER),
            )
        )
    return DevicePoolGroup(entries, pool.layer_num, page_size, rank_replicated=True)


class DsaLayerSplitLoadCounter(LayerWiseLoadCounter):
    def __init__(self, pool, layers):
        super().__init__(len(layers))
        self.pool = pool
        first_owned_layer = layers[0] - pool.start_layer
        self.owned_layers = range(first_owned_layer, first_owned_layer + len(layers))
        prefetch = pool.prefetch_kv_buffer
        self._original_prefetch = prefetch

        @wraps(prefetch)
        def prefetch_with_counter(layer_id):
            # Let SGLang wait on the dedicated broadcast path after its early returns.
            return prefetch(
                layer_id,
                layer_transfer_counter=self,
                layer_transfer_idx=layer_id - pool.start_layer,
            )

        self._prefetch = pool.prefetch_kv_buffer = prefetch_with_counter

    def complete(self, index: int, layer: int) -> None:
        super().complete(index, layer - self.owned_layers.start)

    def wait_until(self, threshold):
        if threshold not in self.owned_layers:
            return
        with self._lock:
            index = self.consumer_index
            futures = self.futures.get(index)
        if futures is None:
            return
        local_index = threshold - self.owned_layers.start
        futures[local_index].result()
        if local_index == len(futures) - 1:
            # The GET worker completes owned layers in order.
            with self._lock:
                self.futures.pop(index, None)

    def close(self):
        if self.pool.prefetch_kv_buffer is self._prefetch:
            self.pool.prefetch_kv_buffer = self._original_prefetch
