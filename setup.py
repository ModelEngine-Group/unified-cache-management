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

import atexit
import os
import subprocess
import sys
import sysconfig
from collections.abc import Callable

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
PLATFORM = os.getenv("PLATFORM")
ENABLE_SPARSE = os.getenv("ENABLE_SPARSE")
BUILD_UCM_ASU = os.getenv("BUILD_UCM_ASU", "0") not in ("", "0", "false", "False")
BUILD_KV_CLIENT_PROVIDER_AIV = os.getenv("BUILD_KV_CLIENT_PROVIDER_AIV", "0") not in (
    "",
    "0",
    "false",
    "False",
)
BUILD_KV_CLIENT_PROVIDER_AICPU = os.getenv(
    "BUILD_KV_CLIENT_PROVIDER_AICPU", "0"
) not in ("", "0", "false", "False")
ENABLE_MINDIE = os.getenv("UCM_ENABLE_MINDIE", "0") not in ("", "0", "false", "False")
ENABLE_GDR = os.getenv("ENABLE_GDR", "0") not in ("", "0", "false", "False")
ASCEND_ROOT = os.getenv("ASCEND_ROOT")


def get_package_version() -> str:
    version_path = os.path.join(ROOT_DIR, "version.ini")
    try:
        with open(version_path, encoding="utf-8") as version_file:
            for line in version_file:
                key, separator, value = line.strip().partition("=")
                if separator and key == "UCM_VERSION" and value:
                    return value
    except OSError as error:
        raise RuntimeError(
            f"cannot read package version from {version_path}"
        ) from error
    raise RuntimeError(f"UCM_VERSION is missing from {version_path}")


def get_abi_flag_from_env() -> str:
    v = os.environ.get("UCM_CXX11_ABI")
    if v is None:
        raise RuntimeError(
            "You must set env UCM_CXX11_ABI=0 or 1 to build with MindIE.\n"
            "Example:\n"
            "  UCM_ENABLE_MINDIE=1 UCM_CXX11_ABI=0 python -m build -w\n"
            "  UCM_ENABLE_MINDIE=1 UCM_CXX11_ABI=1 python -m build -w"
        )
    if v not in ("0", "1"):
        raise RuntimeError(f"Invalid UCM_CXX11_ABI={v}, expected 0 or 1")
    return v


UCM_CXX11_ABI = get_abi_flag_from_env() if ENABLE_MINDIE else None
_warning_printed = False


def print_platform_warning():
    global _warning_printed
    if not PLATFORM and not _warning_printed:
        _warning_printed = True
        RED = "\033[91m"
        YELLOW = "\033[93m"
        BOLD = "\033[1m"
        RESET = "\033[0m"

        warning_msg = f"""
{RED}{'=' * 80}
{BOLD}⚠️  WARNING: PLATFORM environment variable is not set! ⚠️{RESET}
{RED}{'=' * 80}{RESET}
{YELLOW}Please set PLATFORM to one of: cuda, ascend, ascend-a3, ascend-a5, musa, maca{RESET}
Example:
  {BOLD}export PLATFORM=cuda{RESET}    # For CUDA platform
{YELLOW}In CI scenarios only, you don't need to specify PLATFORM. If it's not a CI scenario, please uninstall and then reinstall with PLATFORM specified.{RESET}
{RED}{'=' * 80}{RESET}
"""
        # Use write and flush to ensure output even without -v flag
        sys.stderr.write(warning_msg)
        sys.stderr.flush()


if not PLATFORM:
    atexit.register(print_platform_warning)


def is_ascend() -> bool:
    return PLATFORM is not None and PLATFORM.startswith("ascend")


def enable_sparse() -> bool:
    return ENABLE_SPARSE is not None and ENABLE_SPARSE.lower() == "true"


def is_only_build_mode() -> bool:
    return "bdist_wheel" in sys.argv


def is_editable_mode() -> bool:
    commands = [arg.lower() for arg in sys.argv]
    return (
        "develop" in commands
        or "--editable" in commands
        or "-e" in commands
        or "editable_wheel" in commands
    )


_KNOWN_PLATFORMS = ("cuda", "ascend", "ascend-a3", "ascend-a5", "musa", "maca")


def get_runtime_environment() -> str:
    """Return the CMake RUNTIME_ENVIRONMENT for PLATFORM.

    PLATFORM is the user-facing env var, RUNTIME_ENVIRONMENT the CMake cache
    variable; unset or unknown values fall back to the simulation runtime.
    """
    return PLATFORM if PLATFORM in _KNOWN_PLATFORMS else "simu"


def get_base_cmake_args(install_dir: str) -> list[str]:
    """CMake arguments shared by every major-version build pass."""
    return [
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPYTHON_EXECUTABLE={sys.executable}",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-DPython_INCLUDE_DIR={sysconfig.get_path('include')}",
        f"-DPython_ROOT_DIR={sys.prefix}",
        f"-DCMAKE_INSTALL_PREFIX={install_dir}",
    ]


def get_v1_cmake_args(install_dir: str) -> list[str]:
    """Legacy v1 flow: no UCM_MAJOR_VERSION, keeps all v1-only build knobs."""
    cmake_args = get_base_cmake_args(install_dir)

    if ENABLE_MINDIE:
        cmake_args += ["-DBUILD_UCM_MINDIE=ON"]
        cmake_args += [f"-DUCM_CXX11_ABI={UCM_CXX11_ABI}"]

    if enable_sparse():
        cmake_args += ["-DBUILD_UCM_SPARSE=ON"]

    if BUILD_UCM_ASU:
        cmake_args += ["-DBUILD_UCM_ASU=ON"]
    if BUILD_KV_CLIENT_PROVIDER_AIV:
        cmake_args += ["-DBUILD_KV_CLIENT_PROVIDER_AIV=ON"]
    if BUILD_KV_CLIENT_PROVIDER_AICPU:
        cmake_args += ["-DBUILD_KV_CLIENT_PROVIDER_AICPU=ON"]

    if ENABLE_GDR:
        cmake_args += ["-DUCM_ENABLE_GDR_STREAM=ON"]

    if ASCEND_ROOT:
        cmake_args += [f"-DASCEND_ROOT={ASCEND_ROOT}"]

    build_cpu_arch = os.getenv("UCM_BUILD_CPU_ARCH")
    if is_ascend() and build_cpu_arch:
        ascend_subdirectory = {
            "amd64": "x86_64-linux",
            "arm64": "aarch64-linux",
        }.get(build_cpu_arch)
        if ascend_subdirectory is None:
            raise RuntimeError(f"unsupported build CPU architecture: {build_cpu_arch}")
        cmake_args += [
            "-DASCEND_ARCH_DIR="
            f"/usr/local/Ascend/ascend-toolkit/latest/{ascend_subdirectory}"
        ]

    runtime_environment = get_runtime_environment()
    cmake_args += [f"-DRUNTIME_ENVIRONMENT={runtime_environment}"]
    if runtime_environment in ("maca", "simu"):
        cmake_args += ["-DBUILD_UCM_SPARSE=OFF"]

    return cmake_args


def get_v2_cmake_args(install_dir: str) -> list[str]:
    """v2 flow: only ucm/v2 and its shared dependencies."""
    cmake_args = get_base_cmake_args(install_dir)
    cmake_args += ["-DUCM_MAJOR_VERSION=2"]
    cmake_args += [f"-DRUNTIME_ENVIRONMENT={get_runtime_environment()}"]
    return cmake_args


# Coexisting major-version build passes. Adding a new major version means
# writing its cmake-args function and registering it here; the selection
# parsing and the build loop below stay untouched.
MAJOR_VERSION_PASSES: dict[str, Callable[[str], list[str]]] = {
    "1": get_v1_cmake_args,
    "2": get_v2_cmake_args,
}

# While major versions coexist, an unset UCM_MAJOR_VERSION builds all
# registered versions. Remove a version once it is retired.
DEFAULT_MAJOR_VERSIONS = tuple(MAJOR_VERSION_PASSES)


def parse_selected_major_versions() -> tuple[str, ...]:
    """UCM_MAJOR_VERSION selects which major-version passes to build.

    Unset or empty builds every coexisting version; otherwise a
    comma-separated subset of the registered versions, e.g. "1", "2" or "1,2".
    Selection is always normalized to the registry order.
    """
    raw = os.getenv("UCM_MAJOR_VERSION", "").strip()
    if not raw:
        return DEFAULT_MAJOR_VERSIONS
    requested = {item.strip() for item in raw.split(",")}
    unknown = sorted(requested - set(MAJOR_VERSION_PASSES))
    if not requested or unknown:
        raise RuntimeError(
            f"Invalid UCM_MAJOR_VERSION={raw!r}: expected a comma-separated subset "
            f"of {sorted(MAJOR_VERSION_PASSES)}, or unset to build all versions"
        )
    return tuple(version for version in MAJOR_VERSION_PASSES if version in requested)


def check_v1_only_build_options(selected_versions: tuple[str, ...]) -> None:
    """Fail fast when v1-only knobs are set but the v1 pass is not selected."""
    if "1" in selected_versions:
        return
    conflicts = []
    if enable_sparse():
        conflicts.append("ENABLE_SPARSE")
    if BUILD_UCM_ASU:
        conflicts.append("BUILD_UCM_ASU")
    if BUILD_KV_CLIENT_PROVIDER_AIV:
        conflicts.append("BUILD_KV_CLIENT_PROVIDER_AIV")
    if BUILD_KV_CLIENT_PROVIDER_AICPU:
        conflicts.append("BUILD_KV_CLIENT_PROVIDER_AICPU")
    if ENABLE_MINDIE:
        conflicts.append("UCM_ENABLE_MINDIE")
    if ENABLE_GDR:
        conflicts.append("ENABLE_GDR")
    if conflicts:
        raise RuntimeError(
            "These options only affect the v1 build pass, but v1 is not selected "
            f"(UCM_MAJOR_VERSION={os.getenv('UCM_MAJOR_VERSION', '')!r}): "
            f"{', '.join(conflicts)}"
        )


SELECTED_MAJOR_VERSIONS = parse_selected_major_versions()
check_v1_only_build_options(SELECTED_MAJOR_VERSIONS)


class CMakeExtension(Extension):
    def __init__(self, name: str, source_dir: str = ""):
        super().__init__(name, sources=[])
        self.cmake_file_path = os.path.abspath(source_dir)


class CMakeBuild(build_ext):
    def run(self):
        cmake_exts = [ext for ext in self.extensions if isinstance(ext, CMakeExtension)]
        other_exts = [
            ext for ext in self.extensions if not isinstance(ext, CMakeExtension)
        ]

        build_dir = os.path.abspath(self.build_temp)
        os.makedirs(build_dir, exist_ok=True)

        for ext in cmake_exts:
            self.build_cmake(ext)

        if other_exts:
            original_exts = self.extensions
            try:
                self.extensions = other_exts
                super().run()
            finally:
                self.extensions = original_exts

        if "1" in SELECTED_MAJOR_VERSIONS and enable_sparse() and is_ascend():
            gsa_build_script = "ucm/sparse/gsa_on_device/csrc/ascend/build.sh"
            args = []
            if PLATFORM == "ascend-a3":
                args.append("a3")
            if not is_only_build_mode():
                args.append("install")
            try:
                print(
                    f"Running {gsa_build_script} to compiling NPU custom ops for UCM..."
                )
                subprocess.check_call(["bash", gsa_build_script] + args)
                print(f"{gsa_build_script} executed successfully!")
            except subprocess.CalledProcessError as e:
                print("Error running {gsa_build_script}: {e}")
                raise SystemExit(e.returncode)

    def build_cmake(self, ext: CMakeExtension):
        build_root = os.path.abspath(self.build_temp)
        install_dir = os.path.abspath(self.build_lib)
        if is_editable_mode():
            install_dir = ext.cmake_file_path

        for version in SELECTED_MAJOR_VERSIONS:
            self.build_cmake_pass(
                ext, MAJOR_VERSION_PASSES[version], version, install_dir, build_root
            )

    def build_cmake_pass(
        self,
        ext: CMakeExtension,
        cmake_args_fn: Callable[[str], list[str]],
        version: str,
        install_dir: str,
        build_root: str,
    ):
        """Configure, build and install one major-version pass under its own
        build directory (build_root/v<version>)."""
        pass_dir = os.path.join(build_root, f"v{version}")
        os.makedirs(pass_dir, exist_ok=True)

        subprocess.check_call(
            ["cmake", *cmake_args_fn(install_dir), ext.cmake_file_path],
            cwd=pass_dir,
        )
        subprocess.check_call(
            ["cmake", "--build", ".", "--config", "Release", "--", "-j8"],
            cwd=pass_dir,
        )

        subprocess.check_call(
            ["cmake", "--install", ".", "--config", "Release", "--component", "ucm"],
            cwd=pass_dir,
        )


def inject_pth():
    if not ("-e" in sys.argv or "develop" in sys.argv or "editable_wheel" in sys.argv):
        return

    import site

    pth_name = "ucm_patch.pth"
    source = os.path.abspath(pth_name)

    if not os.path.exists(source):
        print(f"Error: {pth_name} not found in root directory.")
        return

    try:
        try:
            site_packages = site.getsitepackages()[0]
        except AttributeError:
            from distutils.sysconfig import get_python_lib

            site_packages = get_python_lib()

        target = os.path.join(site_packages, pth_name)

        # Always replace: a stale/dangling .pth must not survive a
        # reinstall from a new source directory.
        if os.path.lexists(target):
            os.remove(target)
        if sys.platform == "win32":
            import shutil

            shutil.copy(source, target)
        else:
            os.symlink(source, target)
        print("Injection successful.")

    except Exception as e:
        print(f"\033[93mWarning: Failed to inject .pth for editable mode: {e}\033[0m")


setup(
    name="uc-manager",
    version=get_package_version(),
    description="Unified Cache Management",
    author="Unified Cache Team",
    packages=[
        pkg
        for pkg in (find_packages() + [""])
        if ENABLE_MINDIE or not pkg.startswith("ucm.integration.mindie")
    ],
    package_dir={"": "."},
    python_requires=">=3.10",
    ext_modules=[CMakeExtension(name="ucm", source_dir=ROOT_DIR)],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
    include_package_data=False,
    package_data={
        "ucm": ["sparse/gsa_on_device/configs/**/*.json"],
        **({"ucm.integration.mindie": ["ucm_config.json"]} if ENABLE_MINDIE else {}),
        "": [
            "ucm_patch.pth",
            "ucm/integration/vllm/patch/**/*.patch",
        ],
    },
)
if any(arg in sys.argv for arg in ["-e", "develop", "editable_wheel"]):
    inject_pth()
