# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from types import SimpleNamespace as NS

import pytest

from test_ucm_v41_compat import _load_hma_methods


def test_registration_covers_backing_storage_and_deduplicates_aliases():
    class Tensor:
        def __init__(self, base, size):
            self.base, self.size = base, size

        def untyped_storage(self):
            return NS(data_ptr=lambda: self.base, nbytes=lambda: self.size)

        def data_ptr(self):
            raise AssertionError("View origins cannot describe the backing allocation")

        def numel(self):
            raise AssertionError("Logical element counts omit page padding")

    method = _load_hma_methods({"_store_gpu_buffers"})["_store_gpu_buffers"]
    method.__globals__["torch"] = NS(Tensor=Tensor)
    connector = NS(
        group_layouts={
            0: NS(
                kvcaches={
                    "main": Tensor(8192, 65536),
                    "index": (Tensor(8192, 65536), Tensor(8192, 65536)),
                }
            ),
            1: NS(kvcaches={"window": Tensor(131072, 32768)}),
        }
    )
    assert method(connector, (0,)) == ([8192], [65536])
    assert method(connector, (1,)) == ([131072], [32768])
    assert method(connector, (0, 1)) == ([8192, 131072], [65536, 32768])
    assert method(connector, (2,)) == ([], [])

    owners = []
    assert method(connector, (0, 1), owners=owners) == ([8192, 131072], [65536, 32768])
    assert len(owners) == 2
    connector.group_layouts[1].kvcaches["window"] = Tensor(65536, 32768)
    with pytest.raises(ValueError, match="overlapping FAWA KV cache storage"):
        method(connector, (0, 1), owners=[])
