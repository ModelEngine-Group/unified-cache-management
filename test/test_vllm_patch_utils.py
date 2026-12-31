"""Regression tests for the shared vLLM post-import hook registry."""

import importlib
import sys
import types

from ucm.integration.vllm.patch import utils as patch_utils


def test_already_imported_module_runs_every_registered_hook(monkeypatch):
    name = "_ucm_test_already_imported_hooks"
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    calls = []

    def first(mod):
        calls.append(("first", mod))

    def second(mod):
        calls.append(("second", mod))

    try:
        patch_utils.when_imported(name)(first)
        patch_utils.when_imported(name)(second)
        assert calls == [("first", module), ("second", module)]
        # Registering an already executed hook again must not run it twice.
        patch_utils.when_imported(name)(second)
        assert calls == [("first", module), ("second", module)]
    finally:
        patch_utils._POST_IMPORT_HOOKS.pop(name, None)


def test_fresh_module_import_runs_every_registered_hook(tmp_path, monkeypatch):
    name = "_ucm_test_fresh_import_hooks"
    (tmp_path / f"{name}.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    calls = []

    def first(mod):
        calls.append(("first", mod))

    def second(mod):
        calls.append(("second", mod))

    patch_utils.when_imported(name)(first)
    patch_utils.when_imported(name)(second)
    try:
        module = importlib.import_module(name)
        assert module.VALUE == 1
        assert calls == [("first", module), ("second", module)]
    finally:
        sys.modules.pop(name, None)
        patch_utils._POST_IMPORT_HOOKS.pop(name, None)
