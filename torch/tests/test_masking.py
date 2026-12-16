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
"""Equality, boolean predicates and masking across materialization and backward."""

import pytest
import torch

import torch_dvm
from conftest import CUDA, assert_signed_close, check_fusion, fused, run_eager_and_fused
from tests.mark_utils import arg_mark

pytestmark = CUDA


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype,scalar,save_mask", [
    (torch.float32, 0, True), (torch.bfloat16, 1, False), (torch.float16, 0, False),
])
def test_attention_mask_chain(dtype, scalar, save_mask):
    x = torch.randn(2, 3, 17, 17, device="cuda", dtype=dtype)
    keep = torch.rand(2, 1, 17, 17, device="cuda") > .3

    def run():
        scaled = x / 8
        mask = keep == scalar
        out = scaled.masked_fill(mask, -10000)
        return (out, mask) if save_mask else out

    stats = check_fusion(run, graphs={3: 1})
    assert stats["stores_skipped"] == (1 if save_mask else 2)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype", [torch.float16, torch.bool])
def test_eq_tensor_broadcast(dtype):
    x = torch.tensor([[0], [1], [0]], device="cuda", dtype=dtype)
    y = torch.tensor([[0, 1, 0, 1]], device="cuda", dtype=dtype)
    values = torch.randn(3, 4, device="cuda")

    def run():
        mask = x == y
        return mask, values.masked_fill(mask, 2)

    check_fusion(run, graphs={2: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype,scalar", [
    (torch.bool, 2), (torch.bool, .5), (torch.bool, float("nan")),
    (torch.float16, 1e9), (torch.float32, 1e300), (torch.bfloat16, -1e300),
])
def test_eq_scalar_conversion(dtype, scalar):
    values = [False, True] if dtype == torch.bool else [0., 1., float("inf"), -float("inf")]
    x = torch.tensor(values, device="cuda", dtype=dtype)
    check_fusion(lambda: x == scalar)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("source_dtype,first,second", [
    (torch.bool, 0, 0), (torch.bool, 1, 0), (torch.float32, 0, 1), (torch.float32, 1, 1),
])
def test_nested_predicates_keep_both_masks(source_dtype, first, second):
    source = torch.tensor([0, 2, -1, float("nan")], device="cuda", dtype=source_dtype)
    x = torch.arange(12, device="cuda", dtype=torch.float32).reshape(3, 4)

    def run():
        outer = source == first
        inner = outer == second
        return x.masked_fill(inner, -7), outer, inner

    check_fusion(run)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("scalar,fill", [(False, -0.), (True, float("inf")), (-0., float("nan"))])
def test_masked_fill_special_values(scalar, fill):
    x = torch.tensor([float("nan"), float("inf"), -float("inf"), -0., 0., 1.], device="cuda")
    keep = torch.tensor([True, False] * 3, device="cuda")
    actual, expected = run_eager_and_fused(lambda: x.masked_fill(keep == scalar, fill))
    assert_signed_close(actual, expected)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("mutation", ["source", "mask", "flush"])
def test_predicate_provenance_expires_at_materialization(mutation):
    x = torch.arange(8, device="cuda", dtype=torch.float32)
    keep = torch.tensor([True, False] * 4, device="cuda")
    replacement = torch.tensor([True] * 4 + [False] * 4, device="cuda")

    def run(source):
        mask = source == 0
        if mutation == "source":
            source.detach().logical_not_()
        elif mutation == "mask":
            mask.detach().copy_(replacement)
        else:
            torch_dvm.flush()
        return x.masked_fill(mask, -3), mask

    check_fusion(lambda: run(keep.clone()))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("alias_kind", ["detach", "view", "offset"])
def test_predicate_aliases_use_the_correct_shape_and_offset(alias_kind):
    x = torch.arange(8, device="cuda", dtype=torch.float32)
    keep = torch.tensor([True, False, False, True, True, False, True, False], device="cuda")
    view, tail = x.view(2, 4), x[1:]

    def run():
        mask = keep == 0
        if alias_kind == "detach":
            return x.masked_fill(mask.detach(), -5)
        if alias_kind == "view":
            return view.masked_fill(mask.view(2, 4), -5)
        return tail.masked_fill(mask[1:], -5)

    check_fusion(run)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_predicate_backward_after_source_mutation():
    x = torch.randn(2, 3, 17, 17, device="cuda", requires_grad=True)
    keep = torch.rand(2, 1, 17, 17, device="cuda") > .3
    upstream = torch.randn_like(x)

    def run(source):
        mask = source == 0
        out = (x / 8).masked_fill(mask, -10000)
        source.logical_not_()
        grad = torch.autograd.grad(out, x, upstream)[0]
        return out, mask, grad

    check_fusion(lambda: run(keep.clone()))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_saved_predicate_mutation_still_checks_autograd_version():
    x = torch.randn(2, 3, 17, 17, device="cuda", requires_grad=True)
    keep = torch.rand(2, 1, 17, 17, device="cuda") > .3
    with fused():
        mask = keep == 0
        out = (x / 8).masked_fill(mask, -10000)
        mask.logical_not_()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            out.sum().backward()


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_predicate_metadata_does_not_leak_to_later_graphs():
    x = torch.arange(8, device="cuda", dtype=torch.float32)
    keep = torch.tensor([True, False] * 4, device="cuda")
    expected = [x.masked_fill(keep == scalar, -9) for scalar in (0, 1)]
    with fused():
        for iteration in range(4):
            scalar = iteration % 2
            actual = x.masked_fill(keep == scalar, -9)
            torch_dvm.flush()
            torch.testing.assert_close(actual, expected[scalar], rtol=0, atol=0)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("layout", [
    pytest.param(lambda x: x.long(), id="int64"), pytest.param(lambda x: x.double(), id="float64"),
    pytest.param(lambda x: x.t(), id="strided"), pytest.param(lambda x: x[:0], id="empty"),
])
def test_masking_native_inputs(layout):
    x = layout(torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4))
    check_fusion(lambda: (x + 1).masked_fill(x == 0, 9), graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_masking_native_overloads():
    x = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
    y = x.double() + .5
    value = x.new_tensor(9.)
    check_fusion(lambda: x == y, graphs={})
    check_fusion(lambda: (x + 1).masked_fill(x == 0, value), graphs={2: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_masked_fill_broadcast_self_and_inplace_shape_error():
    x = torch.tensor([[1., 2., 3.]], device="cuda")
    mask = torch.tensor([[True, False, True], [False, True, False]], device="cuda")
    expected = x.masked_fill(mask, 9)
    with fused():
        actual = x.masked_fill(mask, 9)
        with pytest.raises(RuntimeError):
            x.masked_fill_(mask, 9)
    torch.testing.assert_close(actual, expected)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_masked_fill_overflow_does_not_leave_partial_ir():
    x = torch.randn(32, device="cuda", dtype=torch.float16)
    with fused():
        mask = x == 0
        with pytest.raises(RuntimeError, match="overflow"):
            x.masked_fill(mask, 1e9)
        actual = (x + 1).masked_fill(mask, -3)
    expected = (x + 1).masked_fill(x == 0, -3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
