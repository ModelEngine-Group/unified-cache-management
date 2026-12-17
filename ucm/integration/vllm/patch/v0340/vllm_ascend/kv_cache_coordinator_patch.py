# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Align the Ascend hybrid coordinator's EAGLE group flags with the drop set."""

from functools import wraps

from ucm.integration.vllm.patch.utils import patch_or_inject, when_imported


@when_imported("vllm_ascend.patch.platform.patch_kv_cache_coordinator")
def patch_kv_cache_coordinator(mod):
    target = getattr(mod, "AscendHybridKVCacheCoordinator", None)
    if target is None:
        return
    original = target.verify_and_split_kv_cache_groups
    if getattr(original, "_ucm_eagle_flags_patched", False):
        return

    @wraps(original)
    def verify_and_split_kv_cache_groups(self):
        # Lookahead hashes (or disable_eagle_block_drop) clear the drop set,
        # but Ascend still flags groups from eagle_group_ids, so the read path
        # keeps dropping one hash unit and caps the Mamba probe window.
        # Upstream flags from the drop set; mirror that when nothing drops.
        drop_ids = getattr(self, "drop_eagle_group_ids", None)
        if drop_ids is None or drop_ids:
            return original(self)
        flagged = self.eagle_group_ids
        self.eagle_group_ids = set()
        try:
            return original(self)
        finally:
            self.eagle_group_ids = flagged

    verify_and_split_kv_cache_groups._ucm_eagle_flags_patched = True
    patch_or_inject(
        target, "verify_and_split_kv_cache_groups", verify_and_split_kv_cache_groups
    )
