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
# ============================================================================

import numpy as np
import pytest

import dvm
from dvm.tester import Tester
from tests.mark_utils import arg_mark


def _round_grid(k, x, mantissa, min_exp, bounded=False):
    """Nearest-even rounding on a binary floating-point grid, preserving -0."""
    magnitude = k.abs(x)
    exponent = k.bitwise_and(k.bitcast(magnitude, dvm.int32), 0x7f800000)
    exponent = k.maximum(exponent, (127 + min_exp) << 23)
    if bounded:
        # At this bias the FP32 spacing equals one target step. Adding and
        # subtracting it rounds to nearest-even. The normalized input is bounded.
        bias = k.bitcast(k.add(exponent, (23 - mantissa) << 23), dvm.float32)
        rounded = k.sub(k.add(magnitude, bias), bias)
    else:
        # An E4M3 scale can be arbitrarily large before its overflow check.
        step = k.bitcast(k.sub(exponent, mantissa << 23), dvm.float32)
        rounded = k.mul(k.round(k.div(magnitude, step)), step)
    sign = k.bitwise_and(k.bitcast(x, dvm.int32), -(1 << 31))
    return k.bitcast(k.bitwise_or(k.bitcast(rounded, dvm.int32), sign), dvm.float32)


def _e8m0(k, peak, floor, limit):
    scaled = k.mul(k.maximum(peak, floor), 1.0 / limit)
    # Mantissa carry rounds a positive finite scale up to a power of two.
    bits = k.add(k.bitcast(scaled, dvm.int32), 0x7fffff)
    return k.bitcast(k.bitwise_and(bits, -0x800000), dvm.float32)


def quant_dequant(k, x, kind):
    limit, mantissa, min_exp = (448.0, 3, -6) if kind == "fp8" else (6.0, 1, 0)
    storage = x.dtype()
    x = k.cast(x, dvm.float32)
    peak = k.max(k.abs(x), [1], True)
    if kind == "fp4_e4m3":
        base = k.div(k.maximum(peak, 6.0 * 2**-9), 6.0)
        scale = _round_grid(k, base, 3, -6)
        nan = k.full(float("nan"), [1], dvm.float32)
        scale = k.select(k.greater(scale, 448.0), nan, scale)
    else:
        scale = _e8m0(k, peak, 1e-4 if limit == 448.0 else 6.0 * 2**-126, limit)
    normalized = k.maximum(k.minimum(k.div(x, scale), limit), -limit)
    rounded = _round_grid(k, normalized, mantissa, min_exp, bounded=True)
    return k.cast(k.mul(rounded, scale), storage)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="block quantization uses C310 int32 bit operations")
@pytest.mark.parametrize("kind,dtype,peaks,probe", [
    ("fp8", "bfloat16", [448, 28], 2**-10),
    ("fp4_e8m0", "float32", [6, 3], 0.25),
    ("fp4_e4m3", "float16", [9, 4.5], 0.375),
])
def test_block_qdq(kind, dtype, peaks, probe):
    k = Tester("vector", use_pass_opt=True)
    block = 16 if kind == "fp4_e4m3" else 32
    values = np.full((2, block), probe, np.float16 if dtype == "float16" else np.float32)
    values[:, 0] = peaks
    values[:, 1] = -0.0
    x = k.load(values, dtype)
    y = quant_dequant(k, x, kind)
    assert y.dtype() == x.dtype()
    out = k.store(y)
    k.run()
    # The probe rounds to zero in the first block and exactly to itself in the second.
    expected = values.copy()
    expected[0, 2:] = 0
    if dtype == "bfloat16":
        bits = (expected.view(np.uint32) >> 16).astype(np.uint16)
    else:
        bits = expected.view(np.uint16 if dtype == "float16" else np.uint32)
    np.testing.assert_array_equal(k.output(out).view(bits.dtype), bits)
