# 调试与性能分析

> 最糟糕的 AI bug 不会崩溃，它们在垃圾数据上悄悄训练，然后报出一条漂亮的 loss 曲线。

**类型：** Build（动手构建）
**语言：** Python
**前置课程：** Lesson 1（开发环境），基本 PyTorch 使用
**预计时间：** ~60 分钟

## 学习目标

- 用条件 `breakpoint()` 和 `debug_print` 在训练中途检查 tensor 的 shape、dtype 和 NaN 值
- 用 `cProfile`、`line_profiler` 和 `tracemalloc` 分析训练循环，找出性能瓶颈
- 识别 AI 常见 bug：shape 不匹配、NaN loss、数据泄漏、tensor 设备错误
- 配置 TensorBoard 可视化 loss 曲线、权重直方图和梯度分布

## 问题背景

AI 代码的出错方式和普通代码不同。Web 应用崩溃会有堆栈跟踪，而一个配置错误的训练循环可以跑满 8 小时、烧掉 200 美元的 GPU 费用，最后产出一个对所有输入都预测均值的模型——代码从来没有报错。bug 可能是 tensor 放在了错误的设备上、忘了 `.detach()`、或者标签泄漏进了特征里。

你需要能在这些静默失败浪费时间和算力之前抓住它们的调试工具。

## 核心概念

AI 调试分三个层次：

```mermaid
graph TD
    L3["3. 训练动态<br/>Loss 曲线、梯度范数、激活值"] --> L2
    L2["2. Tensor 操作<br/>Shape、dtype、设备、NaN/Inf 值"] --> L1
    L1["1. 标准 Python<br/>断点、日志、性能分析、内存"]
```

大多数人直接跳到第 3 层（盯着 TensorBoard 看）。但 80% 的 AI bug 藏在第 1 层和第 2 层。

## 动手实践

### Part 1：打印调试（没错，它很管用）

打印调试经常被轻视，不应该这样。对于 tensor 代码，一条精准的 print 语句比单步调试更高效——因为你需要同时看到 shape、dtype 和值域。

```python
def debug_print(name, tensor):
    print(f"{name}: shape={tensor.shape}, dtype={tensor.dtype}, "
          f"device={tensor.device}, "
          f"min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, "
          f"mean={tensor.mean().item():.4f}, "
          f"has_nan={tensor.isnan().any().item()}")
```

在每个可疑操作后调用这个函数。找到 bug 后把打印语句删掉。就这么简单。

### Part 2：Python 调试器（pdb 和 breakpoint）

内置调试器在 AI 工作中被低估了。在训练循环里插入 `breakpoint()`，交互式检查 tensor。

```python
def training_step(model, batch, criterion, optimizer):
    inputs, labels = batch
    outputs = model(inputs)
    loss = criterion(outputs, labels)

    if loss.item() > 100 or torch.isnan(loss):
        breakpoint()   # 只在异常时触发

    loss.backward()
    optimizer.step()
```

进入调试器后的常用命令：

- `p outputs.shape` — 检查 shape
- `p loss.item()` — 查看 loss 值
- `p torch.isnan(outputs).sum()` — 统计 NaN 数量
- `p model.fc1.weight.grad` — 检查梯度
- `c` — 继续运行，`q` — 退出

这是条件调试：只在出问题时才停下来。对于跑 10000 步的训练，这很重要。

### Part 3：Python logging

调试超出快速检查范围时，用 logging 替代 print。

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info("Starting training: lr=%.4f, batch_size=%d", lr, batch_size)
logger.warning("Loss spike detected: %.4f at step %d", loss.item(), step)
logger.error("NaN loss at step %d, stopping", step)
```

logging 提供时间戳、严重级别和文件输出。凌晨 3 点训练失败时，你需要的是日志文件，而不是已经滚出屏幕的终端输出。

### Part 4：给代码段计时

知道时间花在哪里，是优化的第一步。

```python
import time

class Timer:
    def __init__(self, name=""):
        self.name = name

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        elapsed = time.perf_counter() - self.start
        print(f"[{self.name}] {elapsed:.4f}s")

with Timer("data loading"):
    batch = next(dataloader_iter)

with Timer("forward pass"):
    outputs = model(batch)

with Timer("backward pass"):
    loss.backward()
```

常见发现：数据加载占训练时间的 60%。解决方法是给 DataLoader 设置 `num_workers > 0`，而不是换更快的 GPU。

### Part 5：cProfile 和 line_profiler

需要比手动计时更精细的分析时：

```bash
python -m cProfile -s cumtime train.py
```

这会显示按累计时间排序的所有函数调用。逐行分析：

```bash
pip install line_profiler
```

```python
@profile
def train_step(model, data, target):
    output = model(data)
    loss = F.cross_entropy(output, target)
    loss.backward()
    return loss

# 运行方式：kernprof -l -v train.py
```

### Part 6：内存分析

#### CPU 内存：tracemalloc

```python
import tracemalloc

tracemalloc.start()

# 你的代码
model = build_model()
data = load_dataset()

snapshot = tracemalloc.take_snapshot()
top_stats = snapshot.statistics("lineno")
for stat in top_stats[:10]:
    print(stat)
```

#### CPU 内存：memory_profiler

```bash
pip install memory_profiler
```

```python
from memory_profiler import profile

@profile
def load_data():
    raw = read_csv("data.csv")       # 观察内存在这里跳升
    processed = preprocess(raw)       # 以及这里
    return processed
```

用 `python -m memory_profiler your_script.py` 运行，可以看到逐行内存使用。

#### GPU 内存：PyTorch

```python
import torch

if torch.cuda.is_available():
    print(torch.cuda.memory_summary())
    print(f"已分配: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"已缓存: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

遇到 OOM（显存不足）时的处理顺序：

1. 减小 batch size（永远先试这个）
2. `torch.cuda.empty_cache()` 释放缓存
3. `del tensor` + `torch.cuda.empty_cache()` 清理大型中间变量
4. 混合精度训练（`torch.cuda.amp`），显存减半
5. 梯度检查点（gradient checkpointing），用于极深的模型

### Part 7：常见 AI Bug 及排查方法

#### Shape 不匹配

最常见的 bug。tensor 的 shape 是 `[batch, features]`，但模型期望 `[batch, channels, height, width]`。

```python
def check_shapes(model, sample_input):
    print(f"Input: {sample_input.shape}")
    hooks = []

    def make_hook(name):
        def hook(module, inp, out):
            in_shape = inp[0].shape if isinstance(inp, tuple) else inp.shape
            out_shape = out.shape if hasattr(out, "shape") else type(out)
            print(f"  {name}: {in_shape} -> {out_shape}")
        return hook

    for name, module in model.named_modules():
        hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        model(sample_input)

    for h in hooks:
        h.remove()
```

用一个样本 batch 跑一次，它会打印出模型中每一层的 shape 变化。

#### NaN Loss

NaN loss 意味着某个地方数值爆炸了。常见原因：

- 学习率太高
- 自定义 loss 中有除以零
- log(0) 或 log(负数)
- RNN 中梯度爆炸

```python
def detect_nan(model, loss, step):
    if torch.isnan(loss):
        print(f"第 {step} 步出现 NaN loss")
        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    print(f"  {name} 的梯度中有 NaN")
                if torch.isinf(param.grad).any():
                    print(f"  {name} 的梯度中有 Inf")
        return True
    return False
```

#### 数据泄漏

模型在测试集上达到 99% 准确率，听起来很棒，其实是个 bug。

```python
def check_data_leakage(train_set, test_set, id_column="id"):
    train_ids = set(train_set[id_column].tolist())
    test_ids = set(test_set[id_column].tolist())
    overlap = train_ids & test_ids
    if overlap:
        print(f"数据泄漏：{len(overlap)} 个样本同时出现在训练集和测试集中")
        return True
    return False
```

还要检查时序泄漏：用未来数据预测过去。切分前先按时间戳排序。

#### 设备错误

CPU 和 GPU 上的 tensor 混用会导致运行时错误。但有时 tensor 悄悄留在 CPU 上，训练只是变慢，不会报错。

```python
def check_devices(model, *tensors):
    model_device = next(model.parameters()).device
    print(f"模型设备: {model_device}")
    for i, t in enumerate(tensors):
        if t.device != model_device:
            print(f"  警告：tensor {i} 在 {t.device}，但模型在 {model_device}")
```

### Part 8：TensorBoard 基础

TensorBoard 让你看到训练过程中模型内部发生了什么。

```bash
pip install tensorboard
```

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/experiment_1")

for step in range(num_steps):
    loss = train_step(model, batch)

    writer.add_scalar("loss/train", loss.item(), step)
    writer.add_scalar("lr", optimizer.param_groups[0]["lr"], step)

    if step % 100 == 0:
        for name, param in model.named_parameters():
            writer.add_histogram(f"weights/{name}", param, step)
            if param.grad is not None:
                writer.add_histogram(f"grads/{name}", param.grad, step)

writer.close()
```

启动：

```bash
tensorboard --logdir=runs
```

看什么：

| 现象 | 诊断 |
|------|------|
| Loss 不下降 | 学习率太低，或模型架构有问题 |
| Loss 剧烈震荡 | 学习率太高 |
| Loss 变成 NaN | 数值不稳定（见上方 NaN 部分） |
| 训练 loss 降，验证 loss 升 | 过拟合 |
| 权重直方图坍缩为零 | 梯度消失 |
| 梯度直方图爆炸 | 需要梯度裁剪 |

### Part 9：VS Code / Cursor 调试器

配置 `launch.json` 启用交互式调试：

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Debug Training",
            "type": "debugpy",
            "request": "launch",
            "program": "${file}",
            "console": "integratedTerminal",
            "justMyCode": false
        }
    ]
}
```

点击编辑器左侧边栏设置断点。用 Variables 面板检查 tensor 属性。Debug Console 可以在程序暂停时执行任意 Python 表达式。

对逐步检查数据预处理流水线特别有用。

## 调试工作流总结

抓住大多数 AI bug 的标准流程：

1. **训练前**：用一个样本 batch 运行 `check_shapes`，确认输入输出维度符合预期
2. **前 10 步**：对 loss、outputs 和梯度使用 `debug_print`，确认没有 NaN，值域合理
3. **训练中**：记录 loss、学习率和梯度范数，用 TensorBoard 可视化
4. **出问题时**：在故障点插入 `breakpoint()`，交互式检查 tensor
5. **优化性能**：计时数据加载、前向传播、反向传播各占多少时间，接近 OOM 时分析内存

## 练习

1. 运行 `debug_tools.py`，阅读每个部分的输出。修改 dummy 模型，手动引入一个 NaN（提示：在 forward pass 里除以零），观察检测器如何捕获它。
2. 用 `cProfile` 分析一个训练循环，找出最慢的函数。
3. 用 `tracemalloc` 找出数据加载流水线中分配内存最多的那一行。
4. 为一个简单训练任务配置 TensorBoard，判断模型是否在过拟合。
5. 在训练循环中使用 `breakpoint()`，练习从调试器提示符检查 tensor 的 shape、device 和梯度值。
