# torch_dvm · PyTorch Eager 模式下的 CUDA 算子融合

[English](README.md) | **简体中文**

`torch_dvm` 为 NVIDIA GPU 上的 PyTorch Eager 程序提供运行时算子融合。模型代码可以直接使用标准 `torch.Tensor` 和 Python 控制流。
启用后，扩展通过 PyTorch 的 ATen 分派层将可融合的算子组成局部计算图。DVM（Device Virtual Machine）根据张量的实际形状将图编译为字节码，并在当前 CUDA 流上执行。

例如，对形状相同的连续 FP32 CUDA 张量，`(a * b + c).relu()` 中的乘法、加法和 ReLU 可在一个 GPU 内核中完成，减少内核启动次数和中间结果的显存读写。
`sum` 和 `mean` 等归约也可与上游逐元素运算融合，DVM 根据数据依赖决定是否分段执行。

## 安装

在仓库根目录运行 `bash build.sh -t` 默认构建 **cu132**。每个 PyTorch、CUDA、Python ABI 和平台组合
在 `dist/` 下生成一个多架构 wheel，内含 DVM CUDA 后端。构建时，所选 Python 环境的
`torch.version.cuda` 和 `nvcc` 的主、次版本都须与目标一致。可以用 `PYTHON` 和 `CUDA_HOME` 选择环境。

所有 CUDA 版本的 wheel 都以计算能力 7.0（`sm_70`）为下限。默认编入所选 PyTorch 列表中达到该下限的全部原生代码（`sm_*`）和 PTX（`compute_*`）目标。
在构建环境中运行 `python -c "import torch; print(torch.cuda.get_arch_list())"` 即可查看 PyTorch 的列表。构建机可以在没有 GPU 的情况下交叉编译。

| CUDA 目标 | 构建命令 |
| --- | --- |
| cu132（默认） | `bash build.sh -t` |
| cu126 | `bash build.sh -t -c cu126` |
| cu130 | `bash build.sh -t -c cu130` |
| cu134 | `bash build.sh -t -c cu134` |

例如，在 CPython 3.11、`torch==2.15.0+cu132` 和 CUDA Toolkit 13.2 的 Linux x86_64 环境中运行

```bash
bash build.sh -t
python -m pip install dist/torch_dvm-2.11.0+pt2.15.0.cu132-cp311-cp311-linux_x86_64.whl
```

使用上述官方 PyTorch wheel 时，`torch_dvm` 会编入 `sm_75`、`sm_80`、`sm_86`、`sm_90`、`sm_100` 和 `sm_120` 六个原生目标。[PyTorch 2.15.0 官方 wheel 构建配置](https://github.com/pytorch/pytorch/blob/v2.15.0/.ci/wheel/linux/build_env_setup.py#L67-L111)

安装时使用构建日志打印的 wheel 路径。安装后的版本号包含 PyTorch 和 CUDA 版本，例如 `2.11.0+pt2.15.0.cu132`。安装依赖锁定到构建时的 PyTorch 发行版本。

## 使用示例

融合默认关闭。在训练或推理脚本入口导入 `torch_dvm`，启动 Python 时设置 `TORCH_DVM_FUSION=True`。扩展在首次导入时读取这个变量。

将下面的 CUDA 算例保存为 `example.py`。

```python
import torch
import torch_dvm

x = torch.tensor([-2.0, 0.0, 3.0], device="cuda")
y = (x * 2 + 1).relu()
print(y.cpu().tolist())  # [0.0, 1.0, 7.0]
print(torch_dvm.stats()["graph_sizes"])
```

运行示例并启用融合。

```bash
TORCH_DVM_FUSION=True python example.py
```

`y.cpu()` 会触发融合计算。统计结果 `{3: 1}` 表示乘法、加法和 ReLU 组成了一张包含三个算子的图。
若希望 ReLU 使用 PyTorch 原生实现，可在同一变量中设置 `disable_ops=relu`。此时统计结果为 `{2: 1}`，乘法和加法仍在同一张图中。

```bash
TORCH_DVM_FUSION="True disable_ops=relu" python example.py
```

## 架构

| 层 | 位置 | 职责 |
|---|---|---|
| L1 | `include/`、`src/` | 纯 C++：`dvm::Kernel`、codegen、launch。**零 torch 依赖** |
| L2 | `torch/csrc/fusion/` | 设备无关融合核：`SideTable`、`GraphKernel`、`GraphManager`、`OpEmitter`、`TrimPolicy` |
| L3 | `torch/csrc/dispatch/` | aten CUDA key 覆盖、原始 kernel 捕获、全量守卫、环境变量门控 |


## 正确性机制

| 机制 | 覆盖的失败模式 |
|---|---|
| 分派前 flush（命中/未命中注册表都 flush） | Pending 被未覆盖的算子消费 → 静默错数 |
| `need_flush_for_input`（匹配 storage offset、numel、shape、dtype） | view 部分重叠或形状变化 |
| `need_flush_for_writable`（查所有操作数，含只读操作数） | `a.add_(b)` 中 `b` 仍 Pending |
| host-read 算子强制 flush | `.item()` / `.cpu()` 读到 0 |
| Python Event / Stream 同步 API 前 flush | 同步点越过尚未提交的 Pending 计算 |
| capture 期间整体禁用融合 | CUDA Graph replay 重复执行 |
| 死存储消除（weak anchor + storage 引用计数） | 只落地真正活着的值 |
| 无 Store 的退化图直接丢弃 | DVM 无法对空图 codegen |

## 覆盖范围

融合集合（手写 unboxed 包装器）：

`add` `sub` `mul` `div` `maximum` `minimum` `pow(Tensor,Scalar)` `neg` `relu`
`sqrt` `rsqrt` `abs` `exp` `log` `reciprocal` `sigmoid` `tanh` `clamp` `round` `floor`
`ceil` `trunc` `sum` `mean` `native_dropout_backward` `tanh_backward`，以及 `add_` `sub_` `mul_` `div_` `relu_`。

非原地 `add` 和 `mul` 支持同一 CUDA 设备上连续的 FP16 和 FP32 张量混合输入。两个张量均非空且
至少有一个维度时，融合算子按 FP32 计算并返回 FP32。张量 `add` 要求至少一个输入来自当前待执行图。
相邻的 `.half()` 或 `.float()` 可以并入同一张图，并保留 PyTorch 在类型转换处的舍入行为。

对连续的 CUDA FP16 张量，`x.float().softmax(-1)` 可以直接用 PyTorch 原生混合类型
softmax 计算 FP32 概率。反向也可以直接写出 FP16 梯度。两处优化分别要求对应的 FP32
中间结果只作临时使用，张量至少有 4,194,304 个元素，末维长度最大为 1,024。
显式保留的中间结果及其视图仍可读取原值。`torch_dvm.stats()` 中的 `softmax_casts_forward`
和 `softmax_casts_backward` 分别统计前向和反向消除的转换次数。使用 `disable_ops=softmax` 可关闭两处优化。

其余 aten 算子注册一条通用守卫：**先 flush 再转发到注册前捕获的原 kernel**。

将待执行张量的数据指针传给外部 CUDA kernel 前，先调用 `torch_dvm.flush()`。

## 性能

以下列出目前为止几个 TorchBench 模型训练加速情况，测试使用 PyTorch `2.14.1+cu126` 和各模型的默认批大小。每个模型在同一张 Tesla V100 PCIe 32 GB 上分别运行原生 PyTorch 和启用 DVM 融合的 PyTorch。

| 模型 | 默认批大小 | 端到端加速比 | CUDA 内核加速比 |
| --- | ---: | ---: | ---: |
| `hf_Albert` | 8 | 1.095× | 1.096× |
| `hf_GPT2` | 4 | 1.064× | 1.070× |
| `hf_GPT2_large` | 4 | 1.057× | 1.058× |
| `fastNLP_Bert` | 6 | 1.035× | 1.038× |
| `hf_Reformer` | 8 | 1.031× | 1.032× |
| `timm_nfnet` | 128 | 1.017× | 1.007× |
| `timm_efficientdet` | 16 | 1.013× | 1.015× |
| `BERT_pytorch` | 16 | 1.012× | 1.006× |
| `hf_DistilBert` | 8 | 1.011× | 0.997× |


## 调试

用 `torch_dvm.Explorer()` 查看一次模型迭代或一段算子链的成图情况。进入 `with` 块时，
它会清零当前进程的融合计数并启用融合。退出时，它会提交待执行的图，并将统计结果写入 `ex.report`。

```python
import torch
import torch_dvm

x = torch.ones(4, 8, device="cuda")
with torch_dvm.Explorer() as ex:
    y = (x * 2).sum(dim=1)

print(ex.report["graph_sizes"])  # {2: 1}
print(ex.report["by_reason"])    # {'Manual': 1}
```

改用 `torch_dvm.Explorer(disable_ops="sum")` 再运行一次，可以看到 `sum` 走原生实现时的变化。

- `graph_sizes` 从 `{2: 1}` 变为 `{1: 1}`。默认情况下，乘法和求和组成一张双算子图。禁用 `sum` 融合后，图中只剩乘法。
- `by_reason` 多出一次 `NonFusibleOp`，对应执行原生 `sum` 前的 flush 请求。两次运行中的 `Manual` 都来自退出 `with` 块时的 flush 请求。

`ex.report["summary"]` 中的 `emit` 和 `flush` 分别给出已提交的算子总数和图数。
如果用 `torch_dvm.enable()` 手动启用融合，可以调用 `torch_dvm.flush()` 提交当前图，调试结束后用 `torch_dvm.disable()` 恢复原生分派。

## 测试

在仓库根目录运行 Eager 融合测试。

```bash
python -m pytest torch/tests -q
```
