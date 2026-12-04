# -*- coding: utf-8 -*-
#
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
#
"""Decide which rank deletes blocks after a load failure.

The scheduler enqueues the delete and returns. A dump that is reported after
that request is a newer write, so its blocks are removed from the deleting set
and the queued delete is cancelled.
"""


def dumps_after_failure(failed_ids, succeeded_ids) -> list[bytes]:
    """Drop ids whose dump succeeded in the same failure step.

    That dump is the bad copy. A success that is not part of this failure is a
    later write and should cancel the pending delete.
    """
    failed = set(failed_ids)
    return [block_id for block_id in succeeded_ids if block_id not in failed]


def is_rank0_delete_worker(physical_tp_rank: int, pp_rank: int, pp_size: int) -> bool:
    """Return whether this worker should issue the store delete."""
    if physical_tp_rank != 0:
        return False
    if pp_size > 1 and pp_rank != 0:
        return False
    return True


class LoadFailureDeletes:
    """Track block ids whose bad dump should be removed."""

    def __init__(self) -> None:
        self._deleting_block_ids: set[bytes] = set()

    def on_failure(self, block_ids: list[bytes]) -> list[bytes]:
        """Record these blocks and return the ids to delete."""
        delete_ids: list[bytes] = []
        seen: set[bytes] = set()
        for block_id in block_ids:
            if block_id in seen:
                continue
            seen.add(block_id)
            self._deleting_block_ids.add(block_id)
            delete_ids.append(block_id)
        return delete_ids

    def on_dump_success(self, block_ids: list[bytes]) -> list[bytes]:
        """Cancel blocks in the deleting set that a later dump has rewritten."""
        cancel_ids = [
            block_id for block_id in block_ids if block_id in self._deleting_block_ids
        ]
        self._deleting_block_ids.difference_update(cancel_ids)
        return cancel_ids

    def is_deleting(self, block_id: bytes) -> bool:
        """Return whether lookup must treat this id as absent."""
        return block_id in self._deleting_block_ids

    def prefix_before_deleting(self, block_ids: list[bytes]) -> list[bytes]:
        """Return the leading ids that lookup may still hit.

        The first id in the deleting set ends the prefix. A later good dump
        removes that id, so the following lookup can see the rewritten block.
        """
        for index, block_id in enumerate(block_ids):
            if block_id in self._deleting_block_ids:
                return block_ids[:index]
        return block_ids
