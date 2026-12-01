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

"""Bit-exact contracts, including payloads that numeric allclose cannot check."""

import numpy as np
import pytest

import dvm
from dvm.tester import Tester
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="bitcast requires C310")
def test_bitcast():
    for host_type, target, patterns in [
        (np.float32, dvm.int32, np.array([0x80000000, 0x7fc01234], np.uint32)),
        (np.float16, dvm.bfloat16, np.array([0x8000, 0x7e12], np.uint16)),
    ]:
        k = Tester()
        x = k.load(patterns.view(host_type))
        y = k.store(k.bitcast(x, target))
        k.run()
        np.testing.assert_array_equal(k.output(y).view(patterns.dtype), patterns)
    k = Tester()
    with pytest.raises(RuntimeError, match="equal-width"):
        k.bitcast(k.load([2], dvm.float16), dvm.int32)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="int32 bit operations require C310")
def test_int32_bit_operations():
    k = Tester()
    values = np.array([-1, 0, 0x40000000], np.int32)
    x = k.load(values)
    for shift in (k.shift_left, k.shift_right):
        for count in (-1, 32):
            with pytest.raises(RuntimeError, match="shift count"):
                shift(x, count)
        k.store_expect(shift(x, 0), values)
    k.store_expect(k.shift_left(x, 31), values << 31)
    masks = np.array([7, -1, 15], np.int32)
    masked = k.bitwise_or(k.bitwise_and(x, k.load(masks)), 8)
    k.store_expect(k.shift_left(masked, 1), ((values & masks) | 8) << 1)
    k.store_expect(k.shift_right(x, 31), values >> 31)
    assert k.run_check()


@pytest.mark.parametrize("remap", [True, False])
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="int32 bit operations require C310")
def test_dynamic_mask_clone(remap):
    t = Tester("vector:dyn")
    x = t.load([-1], dvm.int32)
    mask = t.scalar()
    mask.update(7)
    out = t.store(t.bitwise_and(x, mask))
    cloned = Tester("vector:dyn")
    if remap:
        xx, yy, new_mask = cloned.clone(t, [x, out, mask])
        new_mask.update(15)
    else:
        xx, yy = cloned.clone(t, [x, out])
    values = np.arange(32, dtype=np.int32)
    cloned.input(xx, values)
    cloned.run()
    np.testing.assert_array_equal(cloned.output(yy), values & (15 if remap else 7))
