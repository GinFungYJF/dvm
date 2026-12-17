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
"""Autograd across captured operators, native kernels and checkpoint recomputation."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import torch_dvm
from conftest import CUDA, check_fusion, fused
from tests.mark_utils import arg_mark

pytestmark = CUDA


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("shape,dim,dtype", [
    ((4, 128), -1, torch.float16), ((2, 3, 7), 1, torch.bfloat16), ((2, 2049), -1, torch.float32),
])
def test_softmax_backward_with_pending_gradient(shape, dim, dtype):
    x = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    upstream = torch.randn_like(x)
    y = x.softmax(dim)

    def run():
        dx, = torch.autograd.grad(y, x, upstream * 1.25 + .5, retain_graph=True)
        return dx, dx * 1.5 + .25

    stats = check_fusion(run)
    assert stats["emitted"] == 4


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("fuse_forward", [False, True])
def test_attention_forward_and_backward(fuse_forward):
    """Check query, key and value gradients with dropout and transposed heads."""
    torch.manual_seed(123)
    inputs = [torch.randn(2, 17, 4, 16, device="cuda") for _ in range(3)]
    upstream = torch.randn(2, 4, 17, 16, device="cuda")
    rng = torch.cuda.get_rng_state()

    def attention(tensors):
        query, key, value = [x.transpose(1, 2) for x in tensors]
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(query.size(-1))
        probabilities = F.dropout(scores.softmax(-1), p=0.1, training=True)
        return probabilities @ value

    reference_inputs = [x.clone().requires_grad_() for x in inputs]
    torch.cuda.set_rng_state(rng)
    expected = attention(reference_inputs)
    expected.backward(upstream)

    actual_inputs = [x.clone().requires_grad_() for x in inputs]
    torch.cuda.set_rng_state(rng)
    if fuse_forward:
        with fused():
            actual = attention(actual_inputs)
            actual.backward(upstream)
    else:
        actual = attention(actual_inputs)
        with fused():
            actual.backward(upstream)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    for actual_input, reference_input in zip(actual_inputs, reference_inputs):
        torch.testing.assert_close(actual_input.grad, reference_input.grad, rtol=1e-4, atol=1e-5)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_masked_attention_backward():
    x = torch.randn(2, 3, 17, 17, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    keep = torch.rand(2, 1, 17, 17, device="cuda") > .3
    upstream = torch.randn_like(x)

    def run():
        y = (x / 8).masked_fill(keep == 0, -10000).softmax(-1)
        return y, torch.autograd.grad(y, x, upstream)[0]

    check_fusion(run)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("checkpointed", [False, True])
def test_layernorm_saved_values_and_scalar_backward(checkpointed):
    torch.manual_seed(17)
    base = [torch.randn(4, 17, 32, device="cuda"),
            torch.randn(32, device="cuda"), torch.randn(32, device="cuda")]
    upstream = torch.randn_like(base[0])

    def norm(x, weight, bias):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return weight * (x - mean) / (std + 1e-6) + bias

    def run():
        values = [t.clone().requires_grad_() for t in base]
        result = checkpoint(norm, *values, use_reentrant=False) if checkpointed else norm(*values)
        grads = torch.autograd.grad(result, values, upstream)
        return result, grads

    check_fusion(run, rtol=1e-4, atol=1e-5)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_neg_and_scalar_division_backward():
    x = torch.randn(5, 37, device="cuda", requires_grad=True)
    weight = torch.randn_like(x)
    gradient = torch.randn(5, device="cuda")

    def run():
        y = (-(x / 8.) * weight).sum(-1)
        return y, torch.autograd.grad(y, x, gradient)[0]

    check_fusion(run, rtol=1e-5, atol=1e-6)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_fusion_resumes_after_native_exception():
    x = torch.randn(4, 8, device="cuda")
    expected = x * 2 + 1
    with fused():
        with pytest.raises((IndexError, RuntimeError)):
            torch.softmax(x, dim=5)
        torch_dvm.reset_stats()
        actual = x * 2 + 1
    torch.testing.assert_close(actual, expected)
    assert torch_dvm.stats()["emitted"] == 2
