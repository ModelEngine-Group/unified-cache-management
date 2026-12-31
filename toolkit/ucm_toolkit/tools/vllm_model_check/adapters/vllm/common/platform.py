# SPDX-License-Identifier: MIT
"""Declare accelerator metadata for CPU KV MRV2 model discovery and host stubs.

The model-inspection child process uses the same module as its entry point so
both parent and child discover the target CUDA or Ascend platform without
initializing real hardware.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

# Every UCM module whose device factory this tool replaces on CPU KV, and the
# modules whose worker device it pins to the host. One list each, so an upstream
# rename fails here instead of at a call site.
UCM_DEVICE_MODULES = ("device", "ucm_connector", "hla_connector", "hma_connector")
UCM_WORKER_DEVICE_MODULES = ("device", "ucm_connector")


class HostDeviceStub:
    """No-op device adapter used when v1 connectors run on CPU KV tensors."""

    def get_event_handle(self) -> int:
        return 0

    def synchronize(self) -> None:
        return None

    def record_timing_event(self):
        return None

    def elapsed_time_ms(self, start_event, end_event) -> float:
        return 0.0

    def destroy_event_handles(self) -> None:
        return None

    def destroy_event_handle(self, event_handle: int) -> None:
        return None

    def get_cpu_affinity(self, local_rank: int):
        return None

    def get_numa_node(self, device_ordinal: int):
        # The native Cache chooses an allowed NUMA node from the local rank.
        return None

    def split_cores(self, local_rank: int):
        return ([], [])


def install_connector_device(cleanup):
    """Keep UCM's rank and Store intact while using host-backed KV tensors."""
    import importlib
    from unittest.mock import patch

    import torch

    modules = {
        name: importlib.import_module(f"ucm.integration.vllm.{name}")
        for name in set(UCM_DEVICE_MODULES) | set(UCM_WORKER_DEVICE_MODULES)
    }
    for name in UCM_DEVICE_MODULES:
        cleanup.enter_context(
            patch.object(modules[name], "create_device", HostDeviceStub)
        )
    for name in UCM_WORKER_DEVICE_MODULES:
        cleanup.enter_context(
            patch.object(
                modules[name],
                "get_ucm_worker_torch_device",
                lambda local_rank: torch.device("cpu"),
            )
        )


class PlatformSimulator:
    """Declare one accelerator platform without touching real hardware."""

    platform = ""

    def __init__(self, identity: str, world_size: int):
        self.identity = identity
        self.world_size = world_size

    @staticmethod
    def local_rank() -> int:
        """WorkerProc assigns the local rank after the spawn bootstrap imports vLLM."""
        return int(os.environ.get("LOCAL_RANK", "0"))

    @staticmethod
    def refuse_device_init(*args, **kwargs):
        raise RuntimeError("Model-check attempted real accelerator initialization")

    def declare(self) -> None:
        """Patch torch and the vLLM platform so discovery sees this platform."""
        raise NotImplementedError

    def verify(self) -> None:
        """Check that vLLM selected the platform this simulator declared."""
        from vllm.platforms import current_platform

        if current_platform.device_type != self.platform:
            raise RuntimeError(
                f"Expected {self.platform}, vLLM selected "
                f"{current_platform.device_type}"
            )


class CudaSimulator(PlatformSimulator):
    """A CUDA device of one compute capability, without a driver."""

    platform = "cuda"

    def declare(self) -> None:
        import torch
        import wrapt

        major, minor = map(int, self.identity.split("."))
        if not torch.version.cuda:
            raise RuntimeError("cuda-sim requires a CUDA build of PyTorch and vLLM")
        torch.cuda._lazy_init = self.refuse_device_init
        name = f"cuda-sim SM{major}{minor}"
        properties = SimpleNamespace(
            major=major,
            minor=minor,
            name=name,
            multi_processor_count=1,
            total_memory=1 << 40,
            is_integrated=False,
            warp_size=32,
        )
        torch.cuda.get_device_properties = lambda *args, **kwargs: properties
        torch.cuda.get_device_name = lambda *args, **kwargs: name
        torch.cuda.current_device = self.local_rank
        torch.cuda.device_count = lambda: self.world_size
        torch.cuda.get_device_capability = lambda *args, **kwargs: (major, minor)
        torch.cuda.is_available = lambda: True
        torch.cuda.is_bf16_supported = lambda *args, **kwargs: major >= 8

        @wrapt.when_imported("vllm.platforms")
        def select_cuda(module):
            module.builtin_platform_plugins.clear()
            module.builtin_platform_plugins["cuda"] = (
                lambda: "vllm.platforms.cuda.CudaPlatform"
            )

        @wrapt.when_imported("vllm.platforms.cuda")
        def declare_cuda(module):
            from vllm.platforms.interface import DeviceCapability

            cls = module.CudaPlatform
            cls.get_device_capability = classmethod(
                lambda cls, device_id=0: DeviceCapability(major, minor)
            )
            cls.get_device_name = classmethod(lambda cls, device_id=0: name)
            cls.get_device_total_memory = classmethod(
                lambda cls, device_id=0: properties.total_memory
            )
            cls.device_count = classmethod(lambda cls: self.world_size)
            cls.logical_device_id_to_visible_device_id = classmethod(
                lambda cls, device_id: device_id
            )
            cls.is_pin_memory_available = classmethod(lambda cls: False)


class AscendSimulator(PlatformSimulator):
    """One Ascend SoC, declared through Triton and the vllm-ascend platform."""

    platform = "npu"

    def declare(self) -> None:
        import importlib

        import torch
        import wrapt

        arch = os.environ.get("TRITON_ASCEND_ARCH") or os.environ.get("SOC_VERSION")
        if not arch or not arch.lower().startswith("ascend"):
            raise ValueError(
                "Set TRITON_ASCEND_ARCH to the target chip, e.g. Ascend910B3"
            )
        arch = "Ascend" + arch[6:].upper()
        os.environ["TRITON_ASCEND_ARCH"] = arch
        self.arch = arch
        driver = importlib.import_module("triton.backends.ascend.driver")
        for owner in vars(driver).values():
            if isinstance(owner, type) and hasattr(owner, "get_arch"):
                owner.get_arch = lambda self: arch
                if hasattr(owner, "get_aicore_num"):
                    owner.get_aicore_num = lambda self: 1

        import torch_npu  # noqa: F401

        if not torch.npu.device_count():
            # Without a device, vllm_ascend_C loads a kernel library whose
            # static initializers query the driver HAL and abort the process,
            # and torch-npu initializes the runtime for every property query.
            sys.modules["vllm_ascend.vllm_ascend_C"] = None
            torch.npu.is_available = lambda: True
            properties = SimpleNamespace(
                name=arch,
                total_memory=1 << 40,
                cube_core_num=1,
                vector_core_num=2,
                multi_processor_count=1,
                L2_cache_size=0,
                uuid="00000000-0000-0000-0000-000000000000",
                gcnArchName=None,
                is_integrated=None,
                is_multi_gpu_board=None,
                major=None,
                minor=None,
                max_threads_per_multi_processor=None,
                regs_per_multiprocessor=None,
                warp_size=None,
            )
            torch.npu.get_device_properties = lambda *args, **kwargs: properties

        torch.npu._lazy_init = self.refuse_device_init
        torch.npu.get_device_name = lambda *args, **kwargs: arch
        torch.npu.current_device = self.local_rank
        torch.npu.device_count = lambda: self.world_size

        @wrapt.when_imported("vllm_ascend.utils")
        def disable_device_kernels(module):
            module._CUSTOM_OP_ENABLED = False

        @wrapt.when_imported("vllm_ascend.platform")
        def disable_pinning(module):
            module.NPUPlatform.device_count = classmethod(lambda cls: self.world_size)
            module.NPUPlatform.is_pin_memory_available = classmethod(lambda cls: False)

    def verify(self) -> None:
        super().verify()
        from vllm_ascend.device.device_config import get_ascend_device_type
        from vllm_ascend.device.hardware import device_type_from_soc_version

        if device_type_from_soc_version(self.arch).name != self.identity:
            raise ValueError(
                f"Triton arch {self.arch} does not match --ascend-soc {self.identity}"
            )
        if get_ascend_device_type().name != self.identity:
            raise ValueError(
                f"Installed vllm-ascend is built for {get_ascend_device_type().name}, "
                f"requested {self.identity}"
            )


SIMULATORS = {"cuda": CudaSimulator, "npu": AscendSimulator}


def declare(platform: str, identity: str) -> None:
    if "vllm.platforms" in sys.modules:
        raise RuntimeError(
            "Start model-check in a fresh interpreter, before importing vLLM"
        )
    simulator_cls = SIMULATORS.get(platform)
    if simulator_cls is None:
        raise ValueError(f"Unsupported simulated platform: {platform}")
    simulator = simulator_cls(identity, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    simulator.declare()
    simulator.verify()


def install(platform: str, identity: str) -> None:
    declare(platform, identity)
    from vllm.model_executor.models import registry

    registry._SUBPROCESS_COMMAND = [
        sys.executable,
        "-m",
        __name__,
        platform,
        identity,
    ]


class VllmPlatformAdapter:
    def bootstrap(self, args) -> None:
        if args.platform in ("cuda-sim", "ascend-sim"):
            if args.platform == "ascend-sim":
                install("npu", args.ascend_soc.upper())
            else:
                install("cuda", args.cuda_capability)
        else:
            if args.platform == "ascend":
                import torch_npu  # noqa: F401
            from vllm.platforms import current_platform

            if current_platform.device_type != args.kv_device:
                raise RuntimeError(
                    f"Expected {args.kv_device}, got {current_platform.device_type}"
                )
        if args.platform.startswith("ascend"):
            from vllm_ascend.utils import adapt_patch

            adapt_patch(is_global_patch=True)

    def validate_devices(self, config, args) -> None:
        if args.platform.startswith("ascend"):
            from vllm_ascend.ascend_config import init_ascend_config

            init_ascend_config(config)
        if args.kv_device == "cpu":
            return
        import torch

        workers = config.parallel_config.world_size
        count = torch.get_device_module(args.kv_device).device_count()
        if count < workers:
            raise ValueError(
                f"Need {workers} visible {args.kv_device} devices, got {count}"
            )
        if args.ascend_soc:
            from vllm_ascend.device.device_config import get_ascend_device_type

            soc = get_ascend_device_type().name
            if args.ascend_soc.upper() != soc:
                raise ValueError(
                    f"Requested {args.ascend_soc}, installed Ascend build is {soc}"
                )
        if args.cuda_capability:
            for rank in range(workers):
                major, minor = torch.cuda.get_device_capability(rank)
                actual = f"{major}.{minor}"
                if actual != args.cuda_capability:
                    raise ValueError(
                        f"CUDA device {rank} has capability {actual}, "
                        f"expected {args.cuda_capability}"
                    )

    def install_connector_device(self, cleanup) -> None:
        install_connector_device(cleanup)

    def synchronize(self, device) -> None:
        import torch

        torch.get_device_module(device).synchronize(device)


if __name__ == "__main__":
    declare(*sys.argv[1:])
    from vllm.model_executor.models import registry

    registry._run()
