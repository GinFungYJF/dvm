# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Build the PyTorch fusion extension with the DVM CUDA runtime linked in."""

import hashlib
import os
import platform
import re
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from packaging.version import Version
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DVM_VERSION = Version((ROOT / "version.txt").read_text().strip())
TORCH_DIST = distribution("torch")
TORCH_VERSION = Version(TORCH_DIST.version)
TORCH_CUDA = torch.version.cuda
if CUDA_HOME is None or TORCH_CUDA is None:
    raise RuntimeError("Building torch_dvm requires CUDA-enabled PyTorch and a CUDA toolkit.")
NVCC = os.environ.get("NVCC") or str(Path(CUDA_HOME) / "bin" / "nvcc")
TARGET_CUDA, WHEEL_KIND, CUDA_ARCH = subprocess.check_output(
    [sys.executable, str(ROOT / "scripts/check_cuda.py"), NVCC, "--wheel-profile"], text=True,
).strip().split(maxsplit=2)
if TORCH_CUDA != TARGET_CUDA:
    raise RuntimeError(
        f"Requested cu{TARGET_CUDA.replace('.', '')} requires PyTorch with CUDA {TARGET_CUDA}. "
        f"{sys.executable} has torch {TORCH_VERSION} with CUDA {TORCH_CUDA}. "
        "Set PYTHON to a matching environment or select the target with build.sh -c and CUDA_HOME."
    )

SOURCES = [
    "torch/csrc/bindings.cpp",
    "torch/csrc/flags.cpp",
    "torch/csrc/adapter/cuda_adapter.cpp",
    "torch/csrc/fusion/core/graph.cpp",
    "torch/csrc/fusion/core/side_table.cpp",
    "torch/csrc/fusion/core/tensor_meta.cpp",
    "torch/csrc/fusion/emit/emit.cpp",
    "torch/csrc/dispatch/overrides.cpp",
    "torch/csrc/dispatch/registry.cpp",
]


def wheel_version():
    """Include the PyTorch and CUDA variant in the PEP 440 local version."""
    torch_tag = "pt" + TORCH_VERSION.public.replace("!", "e")
    cuda_tag = "cu" + TORCH_CUDA.replace(".", "")
    separator = "." if DVM_VERSION.local else "+"
    parts = [f"{DVM_VERSION}{separator}{torch_tag}", cuda_tag]
    if TORCH_VERSION.local != cuda_tag:
        parts.append("local" + TORCH_VERSION.local if TORCH_VERSION.local else "public")
    if WHEEL_KIND == "release":
        return ".".join(parts)

    # Keep custom builds distinguishable even when built directly with pip wheel.
    prepend = os.environ.get("NVCC_PREPEND_FLAGS", "")
    append = os.environ.get("NVCC_APPEND_FLAGS", "")
    settings = "\0".join((prepend, CUDA_ARCH, append))
    targets = re.findall(r"\bsm_([0-9]+[a-z]?)\b", settings)
    if re.search(r"\bnative\b", settings):
        for device in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(device)
            targets.append(f"{major}{minor}")
    parts.extend("sm" + target for target in dict.fromkeys(targets))
    if prepend or append or not all(re.fullmatch(r"sm_\d+[a-z]?", sm) for sm in CUDA_ARCH.split()):
        # Preserve the distinction between custom options, including SASS versus PTX.
        parts.append("flags" + hashlib.sha256(settings.encode()).hexdigest()[:16])
    return ".".join(parts)


class FusionBuild(BuildExtension):
    def build_extension(self, ext):
        # Run the archive target in its own directory to keep the checkout's
        # native build (which may target Ascend) independent of the wheel.
        with TemporaryDirectory() as tmp:
            native = Path(tmp)
            for name in ("src", "include", "scripts"):
                (native / name).symlink_to(ROOT / name, target_is_directory=True)
            jobs = os.environ.get("DVM_BUILD_JOBS", "8")
            make = ["make", "-f", str(ROOT / "Makefile"), f"-j{jobs}", "DVM_ARCH=gpu",
                    f"CUDA_HOME={CUDA_HOME}", f"CUDA_ARCH={CUDA_ARCH}", f"PYTHON={sys.executable}"]
            if TARGET_CUDA == "13.2" and WHEEL_KIND == "release":
                # Explicit code targets keep both the native images and optional PTX in sync with PyTorch.
                flags = [f"-gencode=arch=compute_{code.split('_', 1)[1]},code={code}"
                         for code in torch.cuda.get_arch_list()]
                make.append("CUDA_ARCH_FLAGS=" + " ".join(flags))
            subprocess.run([*make, "libdvm.a"], cwd=native, check=True)
            archive = str(native / "libdvm.a")
            ext.extra_objects.append(archive)
            ext.depends.append(archive)
            super().build_extension(ext)
            package = Path(self.get_ext_fullpath(ext.name)).parent
            (package / "_wheel.py").write_text(
                f"__version__ = {self.distribution.get_version()!r}\n"
                f"torch_cuda = {TORCH_CUDA!r}\ncuda_arch = {CUDA_ARCH!r}\n"
            )


def fusion_extension():
    # Some toolkits keep their development files under targets/<arch>-linux.
    target = Path(CUDA_HOME) / "targets" / f"{platform.machine()}-linux"
    # Keep the embedded runtime private when another DVM build shares this process.
    extra_link = ["-Wl,--exclude-libs,libdvm.a"]
    if os.environ.get("asan"):
        extra_link.append("-fsanitize=address")
    return CUDAExtension(
        name="torch_dvm._C",
        sources=[str(ROOT / s) for s in SOURCES],
        include_dirs=[str(ROOT / "torch/csrc"), str(ROOT / "include"),
                      os.environ.get("CUDA_INCLUDE_DIR") or str(target / "include")],
        library_dirs=[os.environ.get("CUDA_LIB_DIR") or str(target / "lib")],
        extra_compile_args=["-std=c++20", "-O2", "-fvisibility=hidden"],
        extra_link_args=extra_link,
    )


with TemporaryDirectory() as work:
    options = {}
    if "bdist_wheel" in sys.argv[1:]:
        # Parallel wheels must not share objects, staged packages or egg-info.
        options["build"] = {"build_base": str(Path(work) / "build")}
        options["egg_info"] = {"egg_base": work}
    setup(
        name="torch_dvm",
        version=wheel_version(),
        description="Eager operator fusion for native PyTorch on DVM",
        license="Apache-2.0",
        python_requires=TORCH_DIST.metadata.get("Requires-Python") or ">=3.8",
        install_requires=[f"torch=={TORCH_VERSION}"],
        packages=["torch_dvm"],
        package_dir={"torch_dvm": str(ROOT / "torch/python/torch_dvm")},
        ext_modules=[fusion_extension()],
        cmdclass={"build_ext": FusionBuild},
        options=options,
        zip_safe=False,
    )
