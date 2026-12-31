#
# MIT License
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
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

"""Mount UCM's runtime mode control endpoint on the vLLM OpenAI API server.

The vLLM API server runs in a different process from the engine-core
scheduler.  This module exposes an HTTP endpoint on the API server and adds
two utility methods (``ucm_get_runtime_mode`` / ``ucm_set_runtime_mode``) to
``EngineCore``.  HTTP requests are forwarded over vLLM's existing EngineCore
utility RPC to the in-memory switch owned by the scheduler-side UCM connector;
no control or status files are used.

The FastAPI app builder moved between vLLM releases:

* vLLM <= 0.27: ``vllm.entrypoints.openai.api_server.build_app``
* vLLM >= 0.30: ``vllm.entrypoints.launchers.app.build_app`` (re-exported by
  the deprecated ``vllm.entrypoints.openai.api_server`` module)

Both modules are hooked lazily through ``when_imported``.  Wrapping at
``build_app`` (instead of patching a specific router import) keeps this
compatible with the different API-server layouts without touching engine
code.  Route installation is idempotent in case both hooks see the same
function.
"""

import functools
from typing import Any

from ucm.integration.vllm.patch.utils import when_imported
from ucm.logger import init_logger

logger = init_logger(__name__)

ROUTE_STATE_MARK = "_ucm_runtime_mode_http_installed"
_PATCH_MARK = "_ucm_runtime_mode_http_patched"
_ENGINE_CORE_PATCH_MARK = "_ucm_runtime_mode_engine_core_patched"


def _is_json_content_type(request: Any) -> bool:
    content_type = request.headers.get("content-type", "")
    return content_type.split(";", 1)[0].strip().lower() == "application/json"


def install_runtime_mode_http_routes(app: Any, service: Any = None):
    """Attach GET/POST ``/v1/ucm/runtime_mode`` to a FastAPI app.

    Imports FastAPI lazily so importing this patch module does not require a
    running API server (it is also imported by CPU-only tests).
    """
    if getattr(app.state, ROUTE_STATE_MARK, False):
        return

    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse

    from ucm.runtime_mode_http import ROUTE_PATH, RuntimeModeHttpService

    if service is None:
        service = RuntimeModeHttpService()
    router = APIRouter()

    @router.get(ROUTE_PATH)
    async def get_runtime_mode(request: Request):
        engine_client = getattr(request.app.state, "engine_client", None)
        status_code, body = await service.get_state(engine_client)
        return JSONResponse(status_code=status_code, content=body)

    @router.post(ROUTE_PATH)
    async def set_runtime_mode(request: Request):
        if not _is_json_content_type(request):
            return JSONResponse(
                status_code=415,
                content={"detail": "Content-Type must be application/json"},
            )
        try:
            payload = await request.json()
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": "request body must be valid JSON"},
            )
        engine_client = getattr(request.app.state, "engine_client", None)
        status_code, body = await service.set_mode(payload, engine_client)
        return JSONResponse(status_code=status_code, content=body)

    app.include_router(router)
    setattr(app.state, ROUTE_STATE_MARK, True)
    logger.info("UCM runtime mode HTTP API mounted at /v1/ucm/runtime_mode")


def _patch_build_app_module(module: Any) -> None:
    original = getattr(module, "build_app", None)
    if not callable(original) or getattr(original, _PATCH_MARK, False):
        return

    @functools.wraps(original)
    def build_app(*args, **kwargs):
        app = original(*args, **kwargs)
        try:
            install_runtime_mode_http_routes(app)
        except Exception:
            # The control API is an optional management surface: never let a
            # failure here prevent the engine API server from starting.
            logger.exception(
                "Failed to install UCM runtime mode HTTP API; the vLLM API "
                "server will start without it."
            )
        return app

    setattr(build_app, _PATCH_MARK, True)
    module.build_app = build_app
    logger.info(
        "UCM patched %s.build_app for runtime mode HTTP control",
        getattr(module, "__name__", "<unknown module>"),
    )


def _patch_engine_core_module(module: Any) -> None:
    """Expose the scheduler-side runtime switch as EngineCore utility methods."""
    from ucm.runtime_mode import UCMRuntimeMode

    engine_core_cls = getattr(module, "EngineCore", None)
    if engine_core_cls is None or getattr(
        engine_core_cls, _ENGINE_CORE_PATCH_MARK, False
    ):
        return

    def _ucm_connector(engine_core: Any) -> Any:
        scheduler = getattr(engine_core, "scheduler", None)
        return getattr(scheduler, "connector", None)

    def _unsupported_state(connector: Any) -> dict[str, Any]:
        return {
            "engine_id": getattr(connector, "engine_id", None),
            "mode": UCMRuntimeMode.ENABLED.value,
            "enabled": True,
            "supported": False,
            "connector": type(connector).__name__ if connector is not None else None,
        }

    def ucm_get_runtime_mode(self) -> dict[str, Any]:
        connector = _ucm_connector(self)
        getter = getattr(connector, "get_runtime_mode_state", None)
        if not callable(getter):
            return _unsupported_state(connector)
        return getter()

    def ucm_set_runtime_mode(self, enabled: bool) -> dict[str, Any]:
        connector = _ucm_connector(self)
        setter = getattr(connector, "set_runtime_mode", None)
        if not callable(setter):
            state = _unsupported_state(connector)
            state.update(
                {
                    "applied": False,
                    "detail": "the vLLM engine on this core is not using a "
                    "controllable UCMConnector",
                }
            )
            return state
        if not isinstance(enabled, bool):
            state = ucm_get_runtime_mode(self)
            state.update({"applied": False, "detail": "'enabled' must be a boolean"})
            return state
        return setter(enabled)

    engine_core_cls.ucm_get_runtime_mode = ucm_get_runtime_mode
    engine_core_cls.ucm_set_runtime_mode = ucm_set_runtime_mode
    setattr(engine_core_cls, _ENGINE_CORE_PATCH_MARK, True)
    logger.info(
        "UCM patched %s.EngineCore for in-memory runtime mode control",
        getattr(module, "__name__", "<unknown module>"),
    )


when_imported("vllm.v1.engine.core")(_patch_engine_core_module)
# Kept on purpose: every vLLM release from 0.11.0 through 0.28.0 in
# apply_patch.get_supported_versions() defines ``build_app`` only in this
# module, so removing the hook would drop the route on those releases. On
# vLLM >= 0.30 the module is a deprecated re-export; the hook never imports
# it itself, so it only runs if something else still imports that path, and
# the ``_PATCH_MARK`` guard makes the extra wrap a no-op.
when_imported("vllm.entrypoints.openai.api_server")(_patch_build_app_module)
when_imported("vllm.entrypoints.launchers.app")(_patch_build_app_module)
# The >=0.30 entry module imports ``build_app`` by name; hooking it as well
# covers a module import order in which that binding predates our app hook.
when_imported("vllm.entrypoints.launchers.api_server.entry")(_patch_build_app_module)
