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
scheduler.  This module therefore only exposes HTTP; the endpoint writes the
same control file that the scheduler-side UCM connector polls (see
``ucm/runtime_mode.py``), and reads the scheduler status records for the
effective mode.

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

import asyncio
import functools
from typing import Any, Optional

from ucm.integration.vllm.patch.utils import when_imported
from ucm.logger import init_logger

logger = init_logger(__name__)

ROUTE_STATE_MARK = "_ucm_runtime_mode_http_installed"
_PATCH_MARK = "_ucm_runtime_mode_http_patched"


def install_runtime_mode_http_routes(app: Any, args: Any = None, service: Any = None):
    """Attach GET/POST ``/v1/ucm/runtime_mode`` to a FastAPI app.

    Imports FastAPI lazily so importing this patch module does not require a
    running API server (it is also imported by CPU-only tests).
    """
    if getattr(app.state, ROUTE_STATE_MARK, False):
        return

    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse

    from ucm.runtime_mode_http import (
        DEFAULT_WAIT_S,
        ROUTE_PATH,
        RuntimeModeHttpService,
    )

    if service is None:
        service = RuntimeModeHttpService(args=args)
    router = APIRouter()

    @router.get(ROUTE_PATH)
    async def get_runtime_mode(engine_id: Optional[str] = None):
        status_code, body = await asyncio.to_thread(service.get_state, engine_id)
        return JSONResponse(status_code=status_code, content=body)

    @router.post(ROUTE_PATH)
    async def set_runtime_mode(
        request: Request,
        engine_id: Optional[str] = None,
        wait: float = DEFAULT_WAIT_S,
    ):
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={"detail": "request body must be valid JSON"},
            )
        status_code, body = await asyncio.to_thread(
            service.set_mode, payload, engine_id, wait
        )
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
        vllm_args = args[0] if args else kwargs.get("args")
        try:
            install_runtime_mode_http_routes(app, vllm_args)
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


when_imported("vllm.entrypoints.openai.api_server")(_patch_build_app_module)
when_imported("vllm.entrypoints.launchers.app")(_patch_build_app_module)
# The >=0.30 entry module imports ``build_app`` by name; hooking it as well
# covers a module import order in which that binding predates our app hook.
when_imported("vllm.entrypoints.launchers.api_server.entry")(_patch_build_app_module)
