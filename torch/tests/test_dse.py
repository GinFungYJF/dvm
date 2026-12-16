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
"""Store liveness, empty flushes and the lifetime of deferred storage."""

import gc

import pytest
import torch

import torch_dvm
from conftest import CUDA, assert_same, fused
from tests.mark_utils import arg_mark

pytestmark = CUDA


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_large_outputs_stay_in_one_graph():
    x = torch.ones(1 << 25, device="cuda", dtype=torch.float32)
    with fused():
        actual = (x + 1) * 2 + 3
    stats = torch_dvm.stats()
    assert stats["flushes"] == 1
    assert stats["by_reason"].get("GraphTooLarge", 0) == 0
    assert stats["stores_skipped"] == 2
    torch.testing.assert_close(actual, torch.full_like(x, 7))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_empty_flush_discards_dead_outputs_and_allows_new_graphs():
    x, y = [torch.randn(1024, device="cuda") for _ in range(2)]
    expected = x * y
    with fused():
        unused = x * y
        del unused
        torch_dvm.flush()
        assert torch_dvm.stats()["stores_skipped"] == 1
        assert torch_dvm.stats()["flushes"] == 0
        first = x * y
        torch_dvm.flush()
        torch_dvm.flush()
        assert torch_dvm.stats()["graph_sizes"] == {1: 1}
        x.fill_(7)
        second = x * y
    assert torch_dvm.stats()["graph_sizes"] == {1: 2}
    assert_same((first, second), (expected, 7 * y))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_preserves_detached_storage_alias():
    base = torch.randn(1024, device="cuda")
    other = torch.randn_like(base)
    alias = base.detach()
    expected = base * other
    with fused():
        base.mul_(other)
        del base
    assert torch_dvm.stats()["stores_skipped"] == 0
    torch.testing.assert_close(alias, expected)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_preserves_autograd_saved_intermediate():
    x = torch.randn(1024, device="cuda", requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    expected = (x * y).square().sum()
    expected_grads = torch.autograd.grad(expected, (x, y))
    with fused(disable_ops="sum"):
        actual = (x * y).square().sum()
        # The product is saved for square's backward even without a Python owner.
        assert torch_dvm.stats()["stores_skipped"] == 0
        actual_grads = torch.autograd.grad(actual, (x, y))
    torch.testing.assert_close((actual, actual_grads), (expected, expected_grads))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_empty_flush_releases_loads_from_failed_emitter():
    """A failed scalar conversion leaves a load but no output to materialise."""
    gc.collect()
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    x = torch.ones(1 << 20, device="cuda")
    input_bytes = x.nbytes
    with fused():
        with pytest.raises(RuntimeError, match="cannot be converted"):
            torch.clamp(x, min=1 + 2j)
        del x
        gc.collect()
        assert torch.cuda.memory_allocated() >= allocated_before + input_bytes
        torch_dvm.flush()
        assert torch.cuda.memory_allocated() == allocated_before
        # A second empty flush must also allow a fresh graph to execute.
        torch_dvm.flush()
        actual = torch.ones(32, device="cuda") * 3
    assert_same(actual, torch.full_like(actual, 3))
