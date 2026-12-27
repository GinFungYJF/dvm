# SPDX-License-Identifier: Apache-2.0
"""Check native CUDA build flags without requiring a GPU or a toolkit."""

import subprocess
from pathlib import Path

import pytest


@pytest.mark.platform_gpu
@pytest.mark.parametrize("codes, override, expected", [
    ("sm_60 sm_70 sm_75 sm_80", None, "sm_70"),
    ("sm_75 sm_80 sm_120", None, "sm_75"),
    ("sm_75 sm_80 sm_120", "sm_120", "sm_120"),
])
def test_cuda_arch(monkeypatch, codes, override, expected):
    """Model nvcc --list-gpu-code with echo and inspect the actual vm.o recipe."""
    monkeypatch.delenv("CUDA_ARCH", raising=False)
    args = ["make", "-nB", "vm.o", "DVM_ARCH=gpu", f"NVCC=echo {codes}", "PYBIND11_INCLUDES="]
    if override:
        args.append(f"CUDA_ARCH={override}")
    output = subprocess.check_output(args, cwd=Path(__file__).resolve().parents[2], text=True)
    recipe = next(line for line in output.splitlines() if "vm_gpu.cu" in line and " -c " in line)
    assert f"-arch={expected}" in recipe.split()
