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
"""Pointwise dispatch, broadcasting, scalar conversion and numerical boundaries."""

import pytest
import torch

import torch_dvm
from conftest import CUDA, assert_signed_close, check_fusion, fused, run_eager_and_fused
from tests.mark_utils import arg_mark

pytestmark = CUDA


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op", [
    "abs", "relu", "neg", "sqrt", "exp", "log", "reciprocal", "rsqrt", "sigmoid", "round", "floor", "ceil", "trunc",
])
def test_unary_dtype_dispatch(op):
    fn = getattr(torch, op)
    x = torch.linspace(-2.5, 2.5, 3 * 5 * 7, device="cuda").reshape(3, 5, 7)
    check_fusion(fn, x, graphs={1: 1}, rtol=1e-6 if op in ("rsqrt", "sigmoid") else 0)
    info = torch.iinfo(torch.int32)
    integers = torch.tensor([info.min, info.max, -(2**24 + 1), 0, 4, 9], dtype=torch.int32, device="cuda")
    check_fusion(fn, integers, graphs={1: 1} if op in ("relu", "abs", "neg") else {})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sigmoid_rounds_before_consumer(dtype):
    x = torch.tensor([-12., -1., 0., 1., 2.], device="cuda", dtype=dtype)
    check_fusion(lambda a: a.sigmoid() * a, x, graphs={2: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,shapes,dtype", [
    ("add", ((4, 1), (1, 5)), torch.float32), ("sub", ((1,), (1,)), torch.float16),
    ("mul", ((3,), (2, 4, 3)), torch.bfloat16), ("div", ((4097,), (1,)), torch.float32),
    ("mul", ((2, 1, 6), (1, 4, 1)), torch.int32),
])
def test_binary_broadcast(op, shapes, dtype):
    a, b = [torch.randint(1, 9, s, device="cuda").to(dtype) for s in shapes]
    check_fusion(lambda: getattr(torch, op)(a * 1 if op == "add" else a, b), graphs={2 if op == "add" else 1: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,alpha", [("add", 1), ("add", .375), ("mul", None)])
@pytest.mark.parametrize("left_dtype", [torch.float16, torch.float32])
def test_mixed_binary_and_cast(op, alpha, left_dtype):
    right_dtype = torch.float32 if left_dtype == torch.float16 else torch.float16
    a = torch.randn(5, 1, device="cuda", dtype=left_dtype)
    b = torch.randn(1, 17, device="cuda", dtype=right_dtype)

    def run():
        left = a * .5
        value = torch.add(left, b, alpha=alpha) if op == "add" else left * b
        rounded = value.half()
        return left, value, rounded, rounded.float()

    check_fusion(run, graphs={4: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_mixed_binary_scalar_promotion_and_inplace():
    half = torch.randn(17, device="cuda", dtype=torch.float16)
    scalar = torch.tensor(.123456, device="cuda")
    single = torch.randn_like(half, dtype=torch.float32)

    def run():
        target = half.clone()
        target.add_(single * .5)
        return target, (half * .5) + scalar, scalar * half

    check_fusion(run, graphs={1: 2})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_mixed_binary_promotion_limits():
    half = torch.randn(17, device="cuda", dtype=torch.float16)
    single = torch.tensor([.123456], device="cuda", dtype=torch.float32)
    check_fusion(torch.mul, half, single, graphs={1: 1})
    check_fusion(torch.mul, half, single[0], graphs={})
    check_fusion(torch.mul, half[:0], single, graphs={})
    check_fusion(torch.mul, half, single.bfloat16(), graphs={})
    check_fusion(torch.sub, half, single, graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_mixed_binary_cast_backward():
    x = torch.randn(3, 17, device="cuda", dtype=torch.float16, requires_grad=True)
    y = torch.randn(3, 17, device="cuda", requires_grad=True)
    grad = torch.randn_like(x)

    def run():
        z = ((x * .5 + y) * x).half()
        return z, *torch.autograd.grad(z, (x, y), grad)

    check_fusion(run)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_cast_rounding_and_producer_gate():
    x = torch.tensor([-0., 2.**-25, 2.**-24, 1. + 2.**-11, 1. + 3 * 2.**-11, 65520., -65520., 1.1],
                     device="cuda")
    check_fusion(lambda: x.half(), graphs={})

    def run():
        rounded = (x * 1.).half()
        return rounded, rounded.float()

    check_fusion(run, graphs={3: 1})
    check_fusion(run, graphs={1: 1}, disable_ops="_to_copy")


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_bfloat16_cast_round_trip(dtype):
    x = torch.linspace(-3, 3, 513, device="cuda", dtype=dtype)
    check_fusion(lambda: x.bfloat16(), graphs={})

    def run():
        rounded = (x * .5).bfloat16()
        return rounded, rounded.to(dtype)

    check_fusion(run, graphs={3: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_bfloat16_cast_preserves_view_strides():
    x = torch.randn(2, 1, 7, device="cuda")

    def run():
        view = (x * .5).as_strided(x.shape, (7, 91, 1))
        return view.bfloat16()

    actual, expected = run_eager_and_fused(run)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_relu_preserves_nan(dtype):
    x = torch.tensor([float("nan"), -2., 0., float("nan"), 2.], device="cuda", dtype=dtype)
    check_fusion(torch.relu, x, graphs={1: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("lower,upper", [(-1., None), (None, 1.), (-1., 1.)])
def test_clamp_preserves_nan(lower, upper):
    x = torch.tensor([float("nan"), -2., 0., 2., float("inf")], device="cuda", dtype=torch.float32)
    check_fusion(lambda t: torch.clamp(t, min=lower, max=upper), x, graphs={1: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op", ["minimum", "maximum"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int32])
def test_minmax(op, dtype):
    if dtype == torch.int32:
        a, b = [-3, 1, 0], [2, -1, 0]
    else:
        a, b = [float("nan"), 1, -2], [1, float("nan"), float("inf")]
    check_fusion(getattr(torch, op), torch.tensor(a, device="cuda", dtype=dtype),
                 torch.tensor(b, device="cuda", dtype=dtype), graphs={1: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("tensor_rhs", [True, False], ids=["tensor", "scalar"])
def test_integer_true_division_promotes(tensor_rhs):
    x = torch.tensor([5, 7, 9], device="cuda", dtype=torch.int32)
    rhs = x.new_tensor([2, 3, 4]) if tensor_rhs else 2
    check_fusion(lambda: x / rhs, graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype,scalar,graphs", [
    (torch.bfloat16, 2., {3: 1}), (torch.int32, .5, {}), (torch.float32, 2 + 3j, {}),
])
def test_aten_mul_scalar(dtype, scalar, graphs):
    x = torch.arange(17, device="cuda", dtype=dtype)
    op = torch.ops.aten.mul.Scalar
    if graphs:
        check_fusion(lambda: op(x + 1, scalar) - 3, graphs=graphs)
    else:
        check_fusion(op, x, scalar, graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scalar_mul_preserves_opmath_precision(dtype):
    # Rounding 0.2 before multiplication changes 3 * 0.2 in FP16 and 9 * 0.2 in BF16.
    x = torch.tensor([3., 9.], device="cuda", dtype=dtype)
    scalar = torch.tensor(0.2)
    check_fusion(lambda: (x * 0.2, scalar * x, torch.ops.aten.mul.Scalar(x, 0.2) - 1), graphs={4: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("cpu_dtype", [torch.bfloat16, torch.float64])
def test_mul_zero_dim_promotion(cpu_dtype):
    x = torch.tensor(4.578125, device="cuda", dtype=torch.float16)
    scalar = torch.tensor(0.2, dtype=cpu_dtype)
    check_fusion(lambda: (x * scalar, scalar * x), graphs={})

    # A Python number or a dimensioned CUDA input keeps the CUDA dtype.
    vector = x.reshape(1).clone()
    check_fusion(lambda: (x * 0.2, vector * scalar), graphs={2: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_scalar_mul_overflow():
    x = torch.tensor([0., 1., -1., float("inf")], device="cuda")
    check_fusion(torch.ops.aten.mul.Scalar, x, 1e300)
    check_fusion(torch.mul, torch.tensor(1e300, dtype=torch.float64), x, graphs={1: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_neg_preserves_special_values(dtype):
    info = torch.finfo(dtype)
    x = torch.tensor([0., -0., 1., -1., info.tiny, -info.tiny, info.tiny * info.eps,
                      -info.tiny * info.eps, info.max, -info.max, float("inf"), -float("inf"), float("nan")],
                     device="cuda", dtype=dtype)
    actual, expected = run_eager_and_fused(torch.neg, x)
    assert torch_dvm.stats()["graph_sizes"] == {1: 1}
    assert_signed_close(actual, expected)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype,divisor,inplace", [
    (torch.float32, 2.**126, False), (torch.float32, 2.**-126, True), (torch.float32, -1., True),
    (torch.float16, -8., False), (torch.bfloat16, .5, True),
])
def test_power_of_two_division(dtype, divisor, inplace):
    info = torch.finfo(dtype)
    x = torch.tensor([0., -0., 7., -9., info.tiny, -info.tiny * info.eps, info.max,
                      float("inf"), -float("inf"), float("nan")], device="cuda", dtype=dtype)
    expected = x / divisor
    target = x.clone()
    alias = target.detach()
    with fused():
        actual = target.div_(divisor) if inplace else target / divisor
    assert torch_dvm.stats()["emitted"] == (0 if inplace else 1)
    assert_signed_close(actual, expected)
    if inplace:
        assert actual is target
        assert_signed_close(alias, expected)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("operation", ["add", "eq", "masked_fill", "add_"])
def test_invalid_broadcast_preserves_pending_graph(operation):
    x = torch.arange(6, device="cuda", dtype=torch.float32).reshape(2, 3)
    other = torch.ones(4, 3, device="cuda")
    if operation == "masked_fill":
        other = other.bool()

    def invalid(pending):
        if operation == "masked_fill":
            return pending.masked_fill(other, 0.)
        return getattr(pending, operation)(other)

    expected = x * 2 + 1
    with pytest.raises(RuntimeError):
        invalid(x)
    with fused():
        pending = x * 2
        with pytest.raises(RuntimeError):
            invalid(pending)
        actual = pending + 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
