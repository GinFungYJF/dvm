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


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad currently only supports C310")
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32])
@pytest.mark.parametrize("src_shape, index_shape, axis", [
    ((256, 512), (129,), 0),
    ((16, 128, 256), (9, 33), 1),
    ((8, 64, 64), (65,), -1),
    ((4, 16, 64, 32), (5, 7), 2),
    ((4, 8, 16, 128), (3, 4, 9), -2),
])
def test_gather_load_take_add(src_shape, index_shape, axis, dtype):
    t = Tester()
    if np.issubdtype(dtype, np.integer):
        x_np = np.random.randint(-7, 8, src_shape).astype(dtype)
        bias = 2
    else:
        x_np = np.random.normal(0, 1, src_shape).astype(dtype)
        bias = 0.25
    gather_axis = axis if axis >= 0 else len(src_shape) + axis
    index_np = np.random.randint(-src_shape[gather_axis], src_shape[gather_axis], index_shape).astype(np.int32)
    index_op = t.global_access(index_np)
    y = t.gather_load(x_np, index_op, axis=axis, gather_mode=1)
    z = t.add(y, bias)
    t.store_expect(z, np.take(x_np, index_np, axis=axis) + bias)
    assert t.run_check()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad currently only supports C310")
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32])
@pytest.mark.parametrize("src_shape, gather_size, axis", [
    ((256, 512), 129, 0),
    ((16, 128, 256), 33, 1),
    ((8, 64, 64), 65, -1),
    ((4, 16, 64, 32), 7, 2),
    ((4, 8, 16, 128), 9, -2),
])
def test_gather_load_add(src_shape, gather_size, axis, dtype):
    t = Tester()
    if np.issubdtype(dtype, np.integer):
        x_np = np.random.randint(-7, 8, src_shape).astype(dtype)
        bias = 2
    else:
        x_np = np.random.normal(0, 1, src_shape).astype(dtype)
        bias = 0.25
    gather_axis = axis if axis >= 0 else len(src_shape) + axis
    index_shape = list(src_shape)
    index_shape[gather_axis] = gather_size
    index_np = np.random.randint(-src_shape[gather_axis], src_shape[gather_axis], index_shape).astype(np.int32)
    index_op = t.global_access(index_np)
    y = t.gather_load(x_np, index_op, axis=axis)
    z = t.add(y, bias)
    t.store_expect(z, np.take_along_axis(x_np, index_np, axis=axis) + bias)
    assert t.run_check()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad currently only supports C310")
@pytest.mark.parametrize("src_shape, index_np, axis, out_shape, dtype, tiles", [
    ((1, 7, 17), np.array([[1]], dtype=np.int32), 1, (7, 5, 3, 17), np.float16, [(1, 1, 3)]),
    ((1, 6, 64), np.array([0], dtype=np.int32), 1, (6, 5, 64), np.float32, [(1, 1, 3)]),
])
def test_gather_load_take_round_tile(src_shape, index_np, axis, out_shape, dtype, tiles):
    t = Tester()
    x_np = (np.arange(np.prod(src_shape)).reshape(src_shape) % 97).astype(dtype)
    x_np = (x_np / 10).astype(dtype)
    index_op = t.global_access(index_np)
    y = t.gather_load(x_np, index_op, axis=axis, gather_mode=1)
    y = t.broadcast(y, out_shape)
    z = t.add(y, 0.5)
    t.store_expect(z, np.broadcast_to(np.take(x_np, index_np, axis=axis), out_shape) + 0.5)
    for tile in tiles:
        t.tile(*tile)
    t.codegen()
    assert "gather_load" in t.das()
    assert "gather_mode(1)" in t.das()
    assert "rounds(" in t.das()
    assert t.run_check()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad currently only supports C310")
@pytest.mark.parametrize("src_shape, index_np, axis, out_shape, dtype, tiles", [
    ((1, 7, 17), np.full((1, 1, 17), 1, dtype=np.int32), 1, (7, 5, 17), np.float16, [(1, 1, 3)]),
    ((1, 6, 64), np.zeros((1, 1, 64), dtype=np.int32), 1, (6, 5, 64), np.float32, [(1, 1, 3)]),
])
def test_gather_load_round_tile(src_shape, index_np, axis, out_shape, dtype, tiles):
    t = Tester()
    x_np = (np.arange(np.prod(src_shape)).reshape(src_shape) % 97).astype(dtype)
    x_np = (x_np / 10).astype(dtype)
    index_op = t.global_access(index_np)
    y = t.gather_load(x_np, index_op, axis=axis)
    y = t.broadcast(y, out_shape)
    z = t.add(y, 0.5)
    t.store_expect(z, np.broadcast_to(np.take_along_axis(x_np, index_np, axis=axis), out_shape) + 0.5)
    for tile in tiles:
        t.tile(*tile)
    t.codegen()
    assert "gather_load" in t.das()
    assert "rounds(" in t.das()
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("dtype, src_shape, index", [
    (np.float32, (7, 8), np.arange(8192, dtype=np.int32) % 7),
    (np.float32, (7, 2048), np.arange(2048, dtype=np.int32) % 7),
    (np.float16, (3, 7, 25), [0, -1, 7, -8, 2]),
    (np.float32, (3, 7, 512), [0, -1, 7, -8, 2]),
])
def test_gather_slice_shapes(dtype, src_shape, index):
    """Short, padded and aligned rows with automatic tiling."""
    dvm.Kernel.set_vf_fusion(0)
    t = Tester(use_pass_opt=True)
    src = (np.arange(np.prod(src_shape)) % 31).astype(dtype).reshape(src_shape)
    index = np.asarray(index, dtype=np.int32)
    axis = len(src_shape) - 2
    valid = (index >= -7) & (index < 7)
    expected = np.take(src, np.where(valid, index, 0), axis=axis) * valid[:, None]
    y = t.gather_load(src, t.global_access(index), axis=axis, gather_mode=1)
    t.store_expect(t.add(y, 1), expected + 1, 0)
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
def test_gather_slice_index_rebind_bf16():
    t = Tester()
    t.set_passes("ReorderLoad")
    x = (np.arange(7 * 512).reshape(7, 512) % 31).astype(np.float32)
    index = np.arange(5, dtype=np.int32)
    index_op = t.global_access(index)
    y = t.gather_load(x, index_op, axis=0, dtype=dvm.DataType.bfloat16, gather_mode=1)
    out = t.store(t.add(y, 1))
    t.run()
    assert t.check(out, np.take(x, index, axis=0) + 1)
    # Rebinding indices after codegen must not retain a stale UB/GM index cache.
    index = np.array([-1, 3, 3, -7, 2], dtype=np.int32)
    t.input(index_op, index)
    t.run()
    assert t.check(out, np.take(x, index, axis=0) + 1)


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("mode", [0, 1])
def test_gather_shared_workspace_and_index(mode):
    t = Tester(use_pass_opt=True)
    src = (np.arange(7 * 25) % 31).astype(np.float32).reshape(7, 25)
    shape = (11, 25) if mode == 0 else (11,)
    indices = np.resize(np.array([0, -1, 2, -7], np.int32), shape)
    shared = t.global_access(indices)
    first = t.gather_load(src, shared, axis=0, gather_mode=mode)
    second = t.gather_load(src + 1, shared, axis=0, gather_mode=mode)
    out = t.store(t.add(first, second))
    for index in [indices, np.roll(indices, 1).copy()]:
        t.input(shared, index)
        expected = np.take_along_axis(src, index, axis=0) if mode == 0 else np.take(src, index, axis=0)
        t.run()
        assert t.check(out, expected * 2 + 1)


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("mode", [0, 1])
def test_gather_dynamic_source_and_index_shapes(mode):
    t = Tester("vector:dyn", use_pass_opt=True)
    idx = t.global_access([-1], "int32")
    y = t.gather_load([-1], idx, dtype="float32", axis=0, gather_mode=mode)
    output = t.store(t.add(y, 1))
    for gather, count in [(7, 5), (11, 9)]:
        src = np.arange(gather * 3, dtype=np.float32).reshape(gather, 3)
        shape = (count,) if mode else (count, 3)
        index = (np.arange(np.prod(shape), dtype=np.int32) % gather).reshape(shape)
        t.input(y, src)
        t.input(idx, index)
        t.run()
        expected = np.take(src, index, axis=0) if mode else np.take_along_axis(src, index, axis=0)
        assert t.check(output, expected + 1)


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("mode, dtype, src_shape, index_shape", [
    (0, np.float16, (2, 257, 33), (2, 32769, 33)),
    (1, np.float32, (32, 4096, 1), (32769,)),
])
def test_gather_large_index_batches(mode, dtype, src_shape, index_shape):
    t = Tester()
    t.set_passes("ReorderLoad")
    src = (np.arange(np.prod(src_shape)) % 29 - 14).astype(dtype).reshape(src_shape)
    size = src_shape[1]
    index = np.resize(np.array([-size - 1, -size, -1, 0, size - 1, size], np.int32), index_shape)
    valid = (index >= -size) & (index < size)
    safe = np.where(valid, index, 0)
    if mode:
        expected = np.take(src, safe, axis=1) * valid[:, None]
    else:
        expected = np.take_along_axis(src, safe, axis=1) * valid
    y = t.gather_load(src, t.global_access(index), axis=1, gather_mode=mode)
    t.store_expect(t.add(y, 1), expected + 1, 0)
    for _ in range(2):
        assert t.run_check()
