# MIT License
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from collections import OrderedDict

from ucm.logger import init_logger

logger = init_logger(__name__)


class FailedDumpKeySet:
    def __init__(self, capacity: int = 2_000_000) -> None:
        self._capacity = capacity
        self._keys: OrderedDict[bytes, tuple[str, str]] = OrderedDict()

    def add(self, request_id: str, ranked_keys: list[tuple[str, bytes]]) -> None:
        inserted: list[tuple[str, bytes]] = []
        for rank, key in ranked_keys:
            if key in self._keys:
                continue
            while len(self._keys) >= self._capacity:
                evicted_key, (evicted_rank, _) = self._keys.popitem(last=False)
                logger.warning(
                    "Evicted failed dump key; lookup may hit it again. "
                    "rank=%s key=%s",
                    evicted_rank,
                    evicted_key.hex(),
                )
            self._keys[key] = (rank, request_id)
            inserted.append((rank, key))
        if inserted:
            logger.warning(
                "Recorded failed dump keys for request %s: %s",
                request_id,
                ", ".join(f"rank={rank} key={key.hex()}" for rank, key in inserted),
            )

    def __contains__(self, key: bytes) -> bool:
        return key in self._keys

    def valid_prefix(self, block_ids: list[bytes]) -> list[bytes]:
        for index, block_id in enumerate(block_ids):
            if block_id in self._keys:
                return block_ids[:index]
        return block_ids

    def __len__(self) -> int:
        return len(self._keys)
