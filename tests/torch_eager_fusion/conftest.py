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
"""Shared helpers for comparing eager CUDA execution with fusion."""

from contextlib import contextmanager

import pytest
import torch

torch_dvm = pytest.importorskip("torch_dvm")
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture(autouse=True)
def reset_fusion():
    torch_dvm.disable()
    yield
    torch_dvm.disable()


@contextmanager
def fused(**options):
    torch_dvm.enable(**options)
    try:
        torch_dvm.reset_stats()
        yield
    finally:
        torch_dvm.disable()


def run_eager_and_fused(fn, *args, **options):
    """Functions that mutate inputs must create fresh copies for each call."""
    expected = fn(*args)
    with fused(**options):
        actual = fn(*args)
    return actual, expected


def check_fusion(fn, *args, graphs=None, rtol=0, atol=0, **options):
    """Compare native values, shapes and dtypes, and optionally the captured graphs."""
    actual, expected = run_eager_and_fused(fn, *args, **options)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
    stats = torch_dvm.stats()
    if graphs is not None:
        assert stats["graph_sizes"] == graphs
    return stats


def assert_same(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def assert_signed_close(actual, expected, *, rtol=0, atol=0):
    """Match NaNs by position and distinguish positive and negative zero."""
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]))
