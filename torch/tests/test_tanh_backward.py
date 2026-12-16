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
"""Tanh forward/backward capture, CUDA rounding, and saved gradients."""

import pytest
import torch

import torch_dvm
from conftest import CUDA, assert_signed_close, check_fusion, fused, run_eager_and_fused
from tests.mark_utils import arg_mark

pytestmark = CUDA
tanh_backward = torch.ops.aten.tanh_backward.default


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_tanh_fuses_with_its_producer_and_preserves_fp32_bits():
    edges = torch.tensor([-0.0, 0.0, -1e-40, 1e-40, -1e-8, 1e-8,
                          -float("inf"), float("inf"), float("nan")], device="cuda")
    x = torch.cat((edges, torch.linspace(-12, 12, 4097, device="cuda")))
    actual, expected = run_eager_and_fused(lambda: (x * 1.0).tanh())
    assert torch_dvm.stats()["graph_sizes"] == {2: 1}
    assert_signed_close(actual, expected)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype,width", [(torch.float16, 253), (torch.bfloat16, 256)])
def test_tanh_rounds_before_continuing(dtype, width):
    x = torch.linspace(-3, 3, 32 * width, device="cuda", dtype=dtype).view(32, width)
    y = torch.linspace(-1, 1, width, device="cuda", dtype=dtype)
    check_fusion(lambda: ((x * y).tanh() + y) * .125, graphs={4: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype,graphs", [(torch.int32, {1: 1}), (torch.float64, {})])
def test_tanh_native_dtype_fallback(dtype, graphs):
    x = torch.arange(-17, 18, device="cuda", dtype=dtype)
    check_fusion(lambda: (x * x).tanh(), graphs=graphs)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_tanh_backward_matches_cuda_rounding_and_special_values():
    saved = torch.tensor(
        [-float("inf"), -2., -1., -.9999, -.75, -0., 0., .75, .9999, 1., 2.,
         float("inf"), float("nan")], device="cuda", dtype=torch.float32
    )
    grad = saved.repeat_interleave(saved.numel())
    saved = saved.repeat(saved.numel())
    actual, expected = run_eager_and_fused(lambda: tanh_backward(grad * 1., saved))
    assert torch_dvm.stats()["graph_sizes"] == {2: 1}
    assert_signed_close(actual, expected)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_explicit_mul_and_sub_keep_separate_rounding():
    saved = torch.tensor([0.9, -0.9, 0.9999, -0.9999], device="cuda", dtype=torch.float32)
    ones = torch.ones_like(saved)

    def run():
        explicit = ones - saved * saved
        backward = tanh_backward(ones * 1., saved)
        return explicit, backward

    actual, expected = run_eager_and_fused(run)
    assert torch.all(expected[0] != expected[1])
    for got, want in zip(actual, expected):
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("pending_saved", [False, True])
def test_tanh_backward_requires_pending_gradient(pending_saved):
    grad = torch.randn(5, 17, device="cuda")
    saved = torch.randn_like(grad).tanh()
    check_fusion(lambda: tanh_backward(grad, saved * .5 if pending_saved else saved),
                 graphs={1: 1} if pending_saved else {})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("case", ["half", "mixed", "broadcast", "strided", "empty", "disabled"])
def test_tanh_backward_native_fallback(case):
    dtype = torch.float16 if case == "half" else torch.float32
    grad = torch.randn(0 if case == "empty" else 8, 17, device="cuda", dtype=dtype)
    saved = torch.randn_like(grad).tanh()
    if case == "mixed":
        saved = saved.half()
    elif case == "broadcast":
        saved = saved[0]
    elif case == "strided":
        saved = torch.randn(17, 8, device="cuda").t()
    options = {"disable_ops": "tanh_backward"} if case == "disabled" else {}
    stats = check_fusion(lambda: tanh_backward(grad * .5, saved), **options)
    assert 2 not in stats["graph_sizes"]


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("retain", [False, True])
def test_tanh_backward_stores_observable_intermediates(retain):
    grad = torch.randn(3, 7, 11, device="cuda")
    saved = torch.randn_like(grad).tanh()

    def run():
        pending = grad * .5
        derivative = tanh_backward(pending, saved)
        tail = derivative * 2.
        return (pending, derivative, tail) if retain else (tail,)

    stats = check_fusion(run, graphs={3: 1})
    assert stats["stores_skipped"] == (0 if retain else 2)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_tanh_backward_out_materializes_pending_grad_and_writes_original_storage():
    grad = torch.randn(5, 17, device="cuda")
    saved = torch.randn_like(grad).tanh()
    buffer = torch.empty(17, 5, device="cuda").t()
    expected = tanh_backward(grad * .5, saved)
    with fused():
        actual = torch.ops.aten.tanh_backward.grad_input(grad * .5, saved, grad_input=buffer)
    assert actual is buffer
    assert torch_dvm.stats()["graph_sizes"] == {1: 1}
    torch.testing.assert_close(buffer, expected, rtol=0, atol=0)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='twocard', essential_mark='essential')
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_tanh_backward_rejects_mixed_devices_after_materializing_grad():
    grad = torch.randn(17, device="cuda:0")
    saved = torch.randn(17, device="cuda:1").tanh()
    expected_grad = grad * .5
    with pytest.raises(RuntimeError) as native:
        tanh_backward(expected_grad, saved)
    with fused():
        pending = grad * .5
        with pytest.raises(RuntimeError) as captured:
            tanh_backward(pending, saved)
    assert str(captured.value) == str(native.value)
    assert torch_dvm.stats()["graph_sizes"] == {1: 1}
    torch.testing.assert_close(pending, expected_grad, rtol=0, atol=0)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_higher_order_autograd_through_fused_tanh():
    grad = torch.linspace(-2., 2., 257, device="cuda", requires_grad=True)
    x = torch.linspace(2., -2., 257, device="cuda", requires_grad=True)

    def run():
        saved = (x * .5).tanh()
        out = tanh_backward(grad * .5, saved)
        first = torch.autograd.grad(out.sum(), (grad, x), create_graph=True)
        second = torch.autograd.grad(first[0].sum() + first[1].sum(), (grad, x))
        return saved, out, first, second

    check_fusion(run, rtol=1e-5, atol=1e-6)
