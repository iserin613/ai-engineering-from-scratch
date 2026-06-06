# 线性代数直觉

> 每一个 AI 模型，不过是穿着花哨帽子的矩阵数学。

**类型：** Learn（学习）
**语言：** Python, Julia
**前置课程：** Phase 0
**预计时间：** ~60 分钟

## 学习目标

- 从零用 Python 实现向量和矩阵运算（加法、点积、矩阵乘法）
- 用几何方式解释点积、投影和 Gram-Schmidt 过程
- 用行化简判断向量组的线性无关性、秩和基
- 把线性代数概念与 AI 应用连接起来：词嵌入、注意力分数、LoRA

## 问题背景

打开任何一篇 ML 论文，第一页就会看到向量、矩阵、点积和变换。没有线性代数直觉，这些只是符号。有了它，你就能看清神经网络实际在做什么——在空间里移动点。

你不需要成为数学家，你需要的是几何上理解这些运算的含义，然后自己把它们写出来。

## 核心概念

### 向量是点（也是方向）

向量只是一列数字，但这些数字有含义——它们是空间中的坐标。

**二维向量 [3, 2]：**

| x | y | 含义 |
|---|---|------|
| 3 | 2 | 向量从原点 (0,0) 指向平面上的 (3, 2) |

该向量的模长为 √(3²+2²) = √13，方向是右上方。

在 AI 中，向量表示一切：
- 一个词 → 768 个数字组成的向量（它在嵌入空间中的"含义"）
- 一张图片 → 数百万像素值组成的向量
- 一个用户 → 偏好组成的向量

### 矩阵是变换

矩阵把一个向量变换成另一个向量，它可以旋转、缩放、拉伸或投影。

```mermaid
graph LR
    subgraph Before["变换前"]
        A["点 A"]
        B["点 B"]
    end
    subgraph Matrix["矩阵乘法"]
        M["M（变换）"]
    end
    subgraph After["变换后"]
        A2["点 A'"]
        B2["点 B'"]
    end
    A --> M
    B --> M
    M --> A2
    M --> B2
```

在 AI 中，矩阵就是模型本身：
- 神经网络权重 → 将输入变换为输出的矩阵
- 注意力分数 → 决定关注什么的矩阵
- 词嵌入 → 将词映射到向量的矩阵

### 点积衡量相似度

两个向量的点积告诉你它们有多相似。

```
a · b = a₁×b₁ + a₂×b₂ + ... + aₙ×bₙ

方向相同：  a · b > 0  （相似）
垂直：      a · b = 0  （无关）
方向相反：  a · b < 0  （不相似）
```

搜索引擎、推荐系统和 RAG 就是这样工作的——找点积大的向量。

### 线性无关

如果一组向量中，没有任何一个可以写成其他向量的线性组合，它们就是线性无关的。若 v1、v2、v3 无关，它们张成一个三维空间；若其中一个是其他向量的组合，它们只张成一个平面。

**为什么对 AI 重要：** 你的特征矩阵的列应当线性无关。如果两个特征完全相关（线性相关），模型就无法区分它们的影响，导致多重共线性——权重矩阵变得不稳定，输入微小变化会引发输出剧烈波动。

**具体例子：**

```
v1 = [1, 0, 0]
v2 = [0, 1, 0]
v3 = [2, 1, 0]   # v3 = 2*v1 + v2
```

v1 和 v2 无关，但 v3 = 2\*v1 + v2，所以 {v1, v2, v3} 是线性相关的。这三个向量都在 xy 平面内，无论怎么组合都到不了 [0, 0, 1]——三个向量，只有两个维度的自由度。

在数据集里：如果 feature_3 = 2\*feature_1 + feature_2，加入 feature_3 不给模型带来任何新信息，还会让法方程组变奇异——权重没有唯一解。

### 基与秩

**基**是能张成整个空间的最小线性无关向量集，基向量的个数就是空间的维度。

三维空间的标准基是 {[1,0,0], [0,1,0], [0,0,1]}，但三维空间里任意三个无关向量都构成一组合法的基。基的选择就是坐标系的选择。

**矩阵的秩** = 线性无关列的数目 = 线性无关行的数目。若秩 < min(行数, 列数)，矩阵是秩亏的，意味着：
- 方程组有无穷多个解（或无解）
- 变换中信息丢失了
- 矩阵不可逆

| 情况 | 秩 | 对 ML 的意义 |
|------|----|-----------| 
| 满秩（秩 = min(m,n)）| 最大值 | 最小二乘解唯一，模型条件良好 |
| 秩亏（秩 < min(m,n)）| 低于最大值 | 特征冗余，权重解无穷多，需要正则化 |
| 秩 1 | 1 | 每列都是同一向量的倍数，所有数据在一条直线上 |
| 近似秩亏（奇异值很小）| 数值上偏低 | 矩阵病态，输入微小噪声引发输出大幅变化，需 SVD 截断或岭回归 |

### 投影

把向量 **a** 投影到向量 **b** 上，得到 **a** 在 **b** 方向上的分量：

```
proj_b(a) = (a · b / b · b) × b
```

残差（a - proj_b(a)）垂直于 b。这种正交分解是最小二乘拟合的基础。

投影在 ML 中无处不在：
- 线性回归最小化观测值到列空间的距离——解本质上就是一个投影
- PCA 将数据投影到方差最大的方向上
- Transformer 中的注意力计算查询（query）在键（key）上的投影

**例子：** a = [3, 4]，b = [1, 0]

proj_b(a) = (3×1 + 4×0) / (1×1 + 0×0) × [1, 0] = 3 × [1, 0] = [3, 0]

投影丢掉了 y 分量——这是最简单形式的降维：扔掉你不关心的方向。

### Gram-Schmidt 过程

把任意一组无关向量转换为标准正交基。标准正交（orthonormal）意味着每个向量长度为 1，且任意两个向量互相垂直。

算法：
1. 取第一个向量，归一化
2. 取第二个向量，减去它在第一个向量上的投影，归一化
3. 取第三个向量，减去它在所有前面向量上的投影，归一化
4. 对剩余向量重复

```
输入：v1, v2, v3, ...（线性无关）

u1 = v1 / |v1|

w2 = v2 - (v2 · u1) × u1
u2 = w2 / |w2|

w3 = v3 - (v3 · u1) × u1 - (v3 · u2) × u2
u3 = w3 / |w3|

输出：u1, u2, u3, ...（标准正交基）
```

这就是 QR 分解的内部实现方式。QR 分解用于：
- 求解线性方程组（比高斯消元更稳定）
- 计算特征值（QR 算法）
- 最小二乘回归（标准数值方法）

## 动手构建

### Step 1：从零实现 Vector（Python）

```python
class Vector:
    def __init__(self, components):
        self.components = list(components)
        self.dim = len(self.components)

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.components, other.components)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.components, other.components)])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.components, other.components))

    def magnitude(self):
        return sum(x**2 for x in self.components) ** 0.5

    def normalize(self):
        mag = self.magnitude()
        return Vector([x / mag for x in self.components])

    def cosine_similarity(self, other):
        return self.dot(other) / (self.magnitude() * other.magnitude())

    def __repr__(self):
        return f"Vector({self.components})"


a = Vector([1, 2, 3])
b = Vector([4, 5, 6])

print(f"a + b = {a + b}")
print(f"a · b = {a.dot(b)}")
print(f"|a| = {a.magnitude():.4f}")
print(f"余弦相似度 = {a.cosine_similarity(b):.4f}")
```

### Step 2：从零实现 Matrix（Python）

```python
class Matrix:
    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]))

    def __matmul__(self, other):
        if isinstance(other, Vector):
            return Vector([
                sum(self.rows[i][j] * other.components[j] for j in range(self.shape[1]))
                for i in range(self.shape[0])
            ])
        rows = []
        for i in range(self.shape[0]):
            row = []
            for j in range(other.shape[1]):
                row.append(sum(
                    self.rows[i][k] * other.rows[k][j]
                    for k in range(self.shape[1])
                ))
            rows.append(row)
        return Matrix(rows)

    def transpose(self):
        return Matrix([
            [self.rows[j][i] for j in range(self.shape[0])]
            for i in range(self.shape[1])
        ])

    def __repr__(self):
        return f"Matrix({self.rows})"


# 旋转矩阵：把向量逆时针旋转 90°
rotation_90 = Matrix([[0, -1], [1, 0]])
point = Vector([3, 1])

rotated = rotation_90 @ point
print(f"原始点: {point}")
print(f"旋转 90° 后: {rotated}")    # 应该得到 [-1, 3]
```

### Step 3：为什么这对 AI 很重要

```python
import random

random.seed(42)
weights = Matrix([[random.gauss(0, 0.1) for _ in range(3)] for _ in range(2)])
input_vector = Vector([1.0, 0.5, -0.3])

output = weights @ input_vector
print(f"输入（3维）: {input_vector}")
print(f"输出（2维）: {output}")
print("这就是神经网络层在做的事——矩阵乘法。")
```

### Step 4：线性无关、投影与 Gram-Schmidt

```python
def project(a, b):
    scalar = a.dot(b) / b.dot(b)
    return Vector([scalar * x for x in b.components])


def gram_schmidt(vectors):
    orthonormal = []
    for v in vectors:
        w = v
        for u in orthonormal:
            proj = project(w, u)
            w = w - proj
        if w.magnitude() < 1e-10:
            continue
        orthonormal.append(w.normalize())
    return orthonormal


v1 = Vector([1, 0, 0])
v2 = Vector([1, 1, 0])
v3 = Vector([1, 1, 1])
basis = gram_schmidt([v1, v2, v3])

for i, u in enumerate(basis):
    print(f"u{i+1} = {[round(x, 4) for x in u.components]}")
    print(f"  |u{i+1}| = {u.magnitude():.6f}")   # 应该都是 1.0

print(f"u1 · u2 = {basis[0].dot(basis[1]):.6f}")  # 应该是 0
print(f"u1 · u3 = {basis[0].dot(basis[2]):.6f}")  # 应该是 0
print(f"u2 · u3 = {basis[1].dot(basis[2]):.6f}")  # 应该是 0
```

## 用 NumPy 实现

```python
import numpy as np

a = np.array([1, 2, 3], dtype=float)
b = np.array([4, 5, 6], dtype=float)

print(f"a + b = {a + b}")
print(f"a · b = {np.dot(a, b)}")
print(f"|a| = {np.linalg.norm(a):.4f}")
print(f"余弦相似度 = {np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)):.4f}")

W = np.random.randn(2, 3) * 0.1
x = np.array([1.0, 0.5, -0.3])
print(f"Wx = {W @ x}")
```

### 秩、投影和 QR 分解

```python
import numpy as np

# 秩
A = np.array([[1, 2], [2, 4]])   # 第2行 = 2 × 第1行，秩亏
print(f"秩: {np.linalg.matrix_rank(A)}")   # 1

# 投影
a = np.array([3, 4])
b = np.array([1, 0])
proj = (np.dot(a, b) / np.dot(b, b)) * b
print(f"{a} 在 {b} 上的投影: {proj}")   # [3, 0]

# QR 分解
Q, R = np.linalg.qr(np.random.randn(3, 3))
print(f"Q 是正交矩阵: {np.allclose(Q @ Q.T, np.eye(3))}")
print(f"R 是上三角矩阵: {np.allclose(R, np.triu(R))}")
```

### PyTorch——带自动微分的向量

```python
import torch

x = torch.randn(3, requires_grad=True)
y = torch.tensor([1.0, 0.0, 0.0])

similarity = torch.dot(x, y)
similarity.backward()

print(f"x = {x.data}")
print(f"y = {y.data}")
print(f"点积 = {similarity.item():.4f}")
print(f"d(点积)/dx = {x.grad}")   # 梯度就是 y
```

点积对 x 的梯度就是 y。PyTorch 自动完成了这个计算。神经网络中的每个操作都由这样的基础运算构成——矩阵乘法、点积、投影——自动微分会跟踪所有这些操作的梯度。

## 概念与 AI 的对应关系

| 概念 | 在 AI 中出现的地方 |
|------|------------------|
| 点积 | Transformer 中的注意力分数，RAG 中的余弦相似度 |
| 矩阵乘法 | 每个神经网络层，每个线性变换 |
| 线性无关 | 特征选择，避免多重共线性 |
| 秩 | 判断方程组是否可解，LoRA（低秩适配） |
| 投影 | 线性回归（投影到列空间），PCA |
| Gram-Schmidt / QR | 数值求解器，特征值计算 |
| 标准正交基 | 稳定的数值计算，白化变换 |

**LoRA 值得特别说明**：它通过将权重更新分解为低秩矩阵来微调大型语言模型。与其更新一个 4096×4096 的权重矩阵（1600 万参数），LoRA 更新两个大小为 4096×16 和 16×4096 的矩阵（13.1 万参数）。秩为 16 的约束意味着 LoRA 假设权重更新存在于完整 4096 维空间的 16 维子空间中——这是线性代数在做真正的工作。

## 练习

1. 实现 `Vector.angle_between(other)`，返回两个向量之间的夹角（度数）
2. 创建一个 2D 缩放矩阵，使 x 坐标翻倍、y 坐标变为三倍，然后作用到向量 [1, 1] 上
3. 给定 5 个随机词向量（50 维），用余弦相似度找出最相似的两个
4. 验证 Gram-Schmidt 的输出确实是标准正交的：检查每对向量点积为 0，每个向量模长为 1
5. 创建一个秩为 2 的 3×3 矩阵，用 NumPy 验证其秩，并解释各列张成什么几何对象
6. 把向量 [1, 2, 3] 投影到 [1, 1, 1] 上，结果的几何含义是什么？

## 关键术语

| 术语 | 常见说法 | 实际含义 |
|------|---------|---------|
| 向量（Vector） | "一个箭头" | 一列数字，表示 n 维空间中的点或方向 |
| 矩阵（Matrix） | "一张数字表格" | 一种变换，将向量从一个空间映射到另一个空间 |
| 点积（Dot product） | "相乘再求和" | 衡量两个向量的对齐程度——相似度搜索的核心 |
| 嵌入（Embedding） | "某种 AI 魔法" | 表示某个东西含义的向量（词、图像、用户） |
| 线性无关 | "它们不重叠" | 集合中没有向量能写成其他向量的组合 |
| 秩（Rank） | "有多少维" | 矩阵中线性无关的列数（或行数） |
| 投影（Projection） | "影子" | 一个向量在另一个向量方向上的分量 |
| 基（Basis） | "坐标轴" | 能张成整个空间的最小无关向量集 |
| 标准正交（Orthonormal） | "互相垂直的单位向量" | 两两垂直且每个长度为 1 的向量组 |
