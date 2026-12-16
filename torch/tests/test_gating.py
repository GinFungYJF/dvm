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
"""Activation, native dispatch and host reads of deferred results."""

import os
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
import torch
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import torch_dvm
from conftest import CUDA, assert_same, check_fusion, fused
from tests.mark_utils import arg_mark


def test_installed_fusion_package_works_on_its_own(tmp_path):
    try:
        requirements = metadata.requires("torch_dvm")
    except metadata.PackageNotFoundError:
        pytest.skip("requires an installed torch_dvm distribution")
    assert "dvm-py" not in {canonicalize_name(Requirement(req).name) for req in requirements or ()}

    # Relocate only the fusion package so a sibling SDK cannot satisfy its ELF dependencies.
    shutil.copytree(Path(torch_dvm.__file__).resolve().parent, tmp_path / "torch_dvm")
    code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
sys.modules["dvm_py"] = sys.modules["dvm"] = None
import torch_dvm
assert Path(torch_dvm._C.__file__).parent == Path(sys.argv[1]) / "torch_dvm"
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path)], check=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_import_gate(enabled):
    env = os.environ.copy()
    env.pop("TORCH_DVM_FUSION", None)
    if enabled:
        env["TORCH_DVM_FUSION"] = "True"
    code = """
import os
import torch
def hooks():
    return torch.cuda.Event.record, torch.cuda.Stream.query, torch.cuda.synchronize, torch.Stream, torch.Event
original = hooks()
import torch_dvm
enabled = os.environ.get("TORCH_DVM_FUSION") == "True"
assert torch_dvm.is_enabled() == enabled
assert all((old is not new) == enabled for old, new in zip(original, hooks()))
assert not torch.cuda.is_initialized()
if torch.cuda.is_available():
    x = torch.ones(3, device="cuda")
    out = x * 2
    torch_dvm.flush()
    assert torch_dvm.stats()["graph_sizes"] == ({1: 1} if enabled else {})
    assert out.tolist() == [2., 2., 2.]
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
def test_disable_materializes_and_restores_native_dispatch():
    x = torch.arange(32, device="cuda", dtype=torch.float32)
    for _ in range(2):
        with fused():
            pending = x * 2
        assert torch_dvm.stats()["graph_sizes"] == {1: 1}
        torch_dvm.reset_stats()
        assert_same(pending + 1, x * 2 + 1)
        assert torch_dvm.stats()["emitted"] == torch_dvm.stats()["flushes"] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"disable_ops": "mul"}, id="disable-mul"),
        pytest.param({"enable_ops": "add"}, id="enable-add"),
    ],
)
def test_op_filter(options):
    a = torch.randn(256, device="cuda")
    b = torch.randn(256, device="cuda")
    expected_product = a * b
    expected = (expected_product + 1) + b
    with fused(**options):
        product = a * b
        assert torch_dvm.stats()["emitted"] == 0
        actual = (product + 1) + b
    assert torch_dvm.stats()["graph_sizes"] == {2: 1}
    assert_same(product, expected_product)
    assert_same(actual, expected)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
@pytest.mark.parametrize("native,shape", [
    pytest.param(lambda x: torch.nn.functional.linear(x, x), (5, 5), id="linear"),
    pytest.param(lambda x: torch.nn.functional.conv2d(x, x), (1, 1, 3, 3), id="conv"),
    pytest.param(lambda x: x.softmax(-1), (2, 17), id="softmax"),
    pytest.param(torch.amax, (17,), id="amax"),
])
def test_native_escape_and_resume(native, shape):
    x = torch.randn(shape, device="cuda")
    check_fusion(lambda: native(x * 2) + 1, graphs={1: 2})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
def test_host_reads_submit_pending_work():
    x = torch.tensor(2.5, device="cuda")
    with fused():
        assert (x * 2).item() == 5
        assert torch_dvm.stats()["flushes"] == 1
        actual = (x * 3).cpu()
        assert torch_dvm.stats()["flushes"] == 2
    assert actual.device.type == "cpu" and actual.item() == 7.5
