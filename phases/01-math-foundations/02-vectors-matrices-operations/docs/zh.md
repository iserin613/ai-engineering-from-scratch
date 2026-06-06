# 向量、矩阵与运算

> 每一个神经网络，不过是矩阵乘法加了些花哨的步骤。

**类型：** Build（动手构建）
**语言：** Python, Julia
**前置课程：** Phase 1，Lesson 01（线性代数直觉）
**预计时间：** ~60 分钟

## 学习目标

- 构建一个 Matrix 类，实现逐元素运算、矩阵乘法、转置、行列式和逆矩阵
- 区分逐元素乘法与矩阵乘法，并说明各自的适用场景
- 仅用自制 Matrix 类实现一个全连接神经网络层（`relu(W @ x + b)`）
- 解释广播规则以及偏置加法在神经网络框架中的工作原理

## 问题背景

你想构建一个神经网络，看到了这行代码：

```
output = activation(weights @ input + bias)
```

`@` 是矩阵乘法。`weights` 是矩阵，`input` 是向量。如果你不知道这些操作在做什么，这行代码就是魔法。如果你知道，它就是一个层的完整前向传播——三个操作而已。

你的模型处理的每张图片都是像素值矩阵，每个词嵌入都是向量，每个神经网络的每一层都是矩阵变换。不熟悉矩阵运算就搭建 AI 系统，就像不懂变量就写代码一样。

这节课从零开始建立这种熟练度。

## 核心概念

### 向量：有序的数字列表

向量是一组有方向和大小的有序数字。在 AI 中，向量表示数据点、特征或参数。

```
v = [3, 4]        -- 二维向量
w = [1, 0, -2]    -- 三维向量
```

二维向量 `[3, 4]` 指向平面上的坐标 (3, 4)，其长度（模）为 5（3-4-5 三角形）。

### 矩阵：数字的网格

矩阵是二维网格，有行和列。m×n 矩阵有 m 行 n 列。

```
A = | 1  2  3 |     -- 2×3 矩阵（2行3列）
    | 4  5  6 |
```

在神经网络中，权重矩阵将输入向量变换为输出向量。一个有 784 个输入、128 个输出的层，使用 128×784 的权重矩阵。

### 为什么 shape 很重要

矩阵乘法有严格规则：`(m×n) @ (n×p) = (m×p)`，内维度必须匹配。

```
(128×784) @ (784×1) = (128×1)
  权重       输入       输出

内维度：784 = 784  ✓ 合法
```

PyTorch 报 shape 不匹配错误，根源就在这里。

### 运算对照表

| 运算 | 做什么 | 神经网络中的用途 |
|------|--------|----------------|
| 加法 | 逐元素相加 | 输出加偏置 |
| 标量乘法 | 每个元素都乘以该标量 | 学习率 × 梯度 |
| 矩阵乘法 | 变换向量 | 层的前向传播 |
| 转置 | 交换行和列 | 反向传播 |
| 行列式 | 一个汇总数字 | 检查可逆性 |
| 逆矩阵 | 撤销变换 | 求解线性方程组 |
| 单位矩阵 | 什么都不做的矩阵 | 初始化、残差连接 |

### 逐元素乘法 vs 矩阵乘法

这个区别经常让初学者摔跟头。

**逐元素乘法**：对应位置相乘，两个矩阵必须形状相同。

```
| 1  2 |   | 5  6 |   | 5   12 |
| 3  4 | * | 7  8 | = | 21  32 |
```

**矩阵乘法**：行与列的点积，内维度必须匹配。

```
| 1  2 |   | 5  6 |   | 1×5+2×7  1×6+2×8 |   | 19  22 |
| 3  4 | @ | 7  8 | = | 3×5+4×7  3×6+4×8 | = | 43  50 |
```

两种运算，不同结果，不同规则。

### 广播（Broadcasting）

把偏置向量加到输出矩阵时，形状不匹配。广播会把较小的数组"拉伸"以适配。

```
| 1  2  3 |   +   [10, 20, 30]
| 4  5  6 |

广播把向量扩展到每一行：

| 1  2  3 |   | 10  20  30 |   | 11  22  33 |
| 4  5  6 | + | 10  20  30 | = | 14  25  36 |
```

所有现代框架都自动处理这个。理解它，可以防止在形状"看起来不对但代码能跑"时感到困惑。

## 动手构建

### Step 1：Vector 类

```python
class Vector:
    def __init__(self, data):
        self.data = list(data)
        self.size = len(self.data)

    def __repr__(self):
        return f"Vector({self.data})"

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.data, other.data)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.data, other.data)])

    def __mul__(self, scalar):
        return Vector([x * scalar for x in self.data])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.data, other.data))

    def magnitude(self):
        return sum(x ** 2 for x in self.data) ** 0.5
```

### Step 2：Matrix 类及核心运算

```python
class Matrix:
    def __init__(self, data):
        self.data = [list(row) for row in data]
        self.rows = len(self.data)
        self.cols = len(self.data[0])
        self.shape = (self.rows, self.cols)

    def __repr__(self):
        rows_str = "\n  ".join(str(row) for row in self.data)
        return f"Matrix({self.shape}):\n  {rows_str}"

    def __add__(self, other):
        return Matrix([
            [self.data[i][j] + other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def __sub__(self, other):
        return Matrix([
            [self.data[i][j] - other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def scalar_multiply(self, scalar):
        return Matrix([
            [self.data[i][j] * scalar for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def element_wise_multiply(self, other):
        return Matrix([
            [self.data[i][j] * other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def matmul(self, other):
        return Matrix([
            [
                sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
                for j in range(other.cols)
            ]
            for i in range(self.rows)
        ])

    def transpose(self):
        return Matrix([
            [self.data[j][i] for j in range(self.rows)]
            for i in range(self.cols)
        ])

    def determinant(self):
        if self.shape == (1, 1):
            return self.data[0][0]
        if self.shape == (2, 2):
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
        det = 0
        for j in range(self.cols):
            minor = Matrix([
                [self.data[i][k] for k in range(self.cols) if k != j]
                for i in range(1, self.rows)
            ])
            det += ((-1) ** j) * self.data[0][j] * minor.determinant()
        return det

    def inverse_2x2(self):
        det = self.determinant()
        if det == 0:
            raise ValueError("奇异矩阵，逆矩阵不存在")
        return Matrix([
            [self.data[1][1] / det, -self.data[0][1] / det],
            [-self.data[1][0] / det, self.data[0][0] / det]
        ])

    @staticmethod
    def identity(n):
        return Matrix([
            [1 if i == j else 0 for j in range(n)]
            for i in range(n)
        ])
```

### Step 3：运行验证

```python
A = Matrix([[1, 2], [3, 4]])
B = Matrix([[5, 6], [7, 8]])

print("A + B =", (A + B).data)
print("A @ B =", A.matmul(B).data)
print("A^T =", A.transpose().data)
print("det(A) =", A.determinant())
print("A^-1 =", A.inverse_2x2().data)

I = Matrix.identity(2)
print("A @ A^-1 =", A.matmul(A.inverse_2x2()).data)  # 应该得到单位矩阵
```

### Step 4：连接到神经网络

```python
import random

inputs = Matrix([[0.5], [0.8], [0.2]])           # 3维输入，列向量
weights = Matrix([
    [random.uniform(-1, 1) for _ in range(3)]
    for _ in range(2)
])                                                 # 2×3 权重矩阵
bias = Matrix([[0.1], [0.1]])                     # 2维偏置

def relu_matrix(m):
    return Matrix([[max(0, val) for val in row] for row in m.data])

pre_activation = weights.matmul(inputs) + bias   # W @ x + b
output = relu_matrix(pre_activation)              # relu(...)

print(f"输入 shape: {inputs.shape}")
print(f"权重 shape: {weights.shape}")
print(f"输出 shape: {output.shape}")
print(f"输出: {output.data}")
```

这就是一个全连接层：`output = relu(W @ x + b)`。每个神经网络的每一个全连接层都在做完全相同的事。

## 用 NumPy 实现

NumPy 用更少的代码完成上述所有操作，速度快几个数量级。

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("A + B =\n", A + B)
print("A * B（逐元素）=\n", A * B)
print("A @ B（矩阵乘法）=\n", A @ B)
print("A^T =\n", A.T)
print("det(A) =", np.linalg.det(A))
print("A^-1 =\n", np.linalg.inv(A))
print("I =\n", np.eye(2))

# 神经网络层
inputs = np.random.randn(3, 1)
weights = np.random.randn(2, 3)
bias = np.array([[0.1], [0.1]])
output = np.maximum(0, weights @ inputs + bias)

print(f"\n神经网络层：{weights.shape} @ {inputs.shape} = {output.shape}")
print(f"输出：\n{output}")
```

Python 的 `@` 运算符调用 `__matmul__`，NumPy 用 C 和 Fortran 编写的优化 BLAS 例程实现它。数学相同，速度快 100 倍。

NumPy 广播：

```python
matrix = np.array([[1, 2, 3], [4, 5, 6]])
bias = np.array([10, 20, 30])
print(matrix + bias)   # bias 自动广播到每一行
```

NumPy 自动把 1D 偏置广播到两行，这就是所有神经网络框架中偏置加法的工作原理。

## 练习

1. **验证逆矩阵。** 计算 `A @ A.inverse_2x2()`，确认得到单位矩阵。用三个不同的 2×2 矩阵测试。行列式为零时会发生什么？

2. **实现 3×3 逆矩阵。** 用伴随矩阵法扩展 Matrix 类，使其支持 3×3 矩阵的逆矩阵计算。用 `np.linalg.inv` 验证结果。

3. **构建两层网络。** 只用你的 Matrix 类（不用 NumPy），创建一个两层神经网络：输入(3) → 隐藏(4) → 输出(2)。初始化随机权重，运行一次前向传播，验证所有 shape 正确。

## 关键术语

| 术语 | 常见说法 | 实际含义 |
|------|---------|---------|
| 向量（Vector） | "一个箭头" | 有序数字列表。在 AI 中：高维空间中的一个点 |
| 矩阵（Matrix） | "一张数字表格" | 一种线性变换，将向量从一个空间映射到另一个空间 |
| 矩阵乘法 | "就是乘乘数字" | 第一个矩阵的每一行与第二个矩阵的每一列做点积。顺序很重要 |
| 转置（Transpose） | "翻转一下" | 交换行和列，把 m×n 矩阵变成 n×m。反向传播中至关重要 |
| 行列式（Determinant） | "矩阵的某个数字" | 衡量矩阵缩放面积（2D）或体积（3D）的倍数。为零意味着变换压缩了某个维度 |
| 逆矩阵（Inverse） | "撤销矩阵" | 能反转变换的矩阵，仅当行列式不为零时存在 |
| 单位矩阵（Identity） | "无聊的矩阵" | 相当于乘以 1 的矩阵，用于残差连接（ResNet） |
| 广播（Broadcasting） | "魔法 shape 修复" | 通过沿缺失维度重复，将较小的数组拉伸以匹配较大的数组 |
| 逐元素（Element-wise） | "普通乘法" | 对应位置相乘，两个数组必须形状相同（或可广播） |
