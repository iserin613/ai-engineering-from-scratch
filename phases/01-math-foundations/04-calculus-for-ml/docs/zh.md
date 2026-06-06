# 机器学习中的微积分

> 导数告诉你哪个方向是下坡。这就是神经网络学习所需要的全部。

**类型：** Learn（学习）
**语言：** Python
**前置课程：** Phase 1，Lessons 01-03
**预计时间：** ~60 分钟

## 学习目标

- 计算常见 ML 函数（x²、sigmoid、交叉熵）的数值导数和解析导数
- 从零实现梯度下降，在一维和二维上最小化损失函数
- 推导线性回归模型的梯度，并通过手动权重更新来训练它
- 解释 Hessian 矩阵、泰勒级数近似及其与优化方法的联系

## 问题背景

你有一个有数百万个权重的神经网络，每个权重都是一个旋钮。你需要弄清楚应该往哪个方向转动每一个旋钮，让模型稍微少出错一点。微积分给你这个方向。

没有微积分，训练神经网络就只能随机尝试变化、祈祷运气好。有了导数，你就能精确知道每个权重如何影响误差，每次都能正确地转动每个旋钮。

## 核心概念

### 什么是导数？

导数衡量变化率。对于函数 y = f(x)，导数 f'(x) 告诉你：如果把 x 微微移动一点，y 会变化多少？

几何上，导数是函数在某点的切线斜率。

**f(x) = x²：**

| x | f(x) | f'(x)（斜率） |
|---|------|-------------|
| 0 | 0 | 0（平坦，在底部） |
| 1 | 1 | 2 |
| 2 | 4 | 4（该点的切线斜率） |
| 3 | 9 | 6 |

在 x=2 处，斜率为 4。如果把 x 向右移动一点点，y 大约增加 4 倍那么多。在 x=0 处，斜率为 0，你在碗底。

形式化定义：

```
f'(x) = lim   f(x + h) - f(x)
        h->0  -----------------
                     h
```

在代码里，你跳过极限，直接用一个很小的 h。这就是数值导数。

### 偏导数：每次只对一个变量求导

真实函数有很多输入。神经网络的损失依赖于成千上万个权重。偏导数是把所有变量都固定不动，只对其中一个求导。

```
f(x, y) = x² + 3xy + y²

∂f/∂x = 2x + 3y     （把 y 当作常数）
∂f/∂y = 3x + 2y     （把 x 当作常数）
```

每个偏导数回答：如果只微微移动这一个权重，损失会如何变化？

### 梯度：所有偏导数组成的向量

梯度把所有偏导数收集成一个向量。对于函数 f(x, y, z)，梯度是：

```
∇f = [ ∂f/∂x, ∂f/∂y, ∂f/∂z ]
```

梯度指向函数值增长最快的方向（最陡上坡）。要最小化函数，就沿反方向走。

**f(x,y) = x² + y² 的等高线图：**

这个函数形成碗状，等高线是同心圆，最小值在 (0, 0)。

| 点 | 梯度 | -梯度（下降方向） |
|----|------|----------------|
| (1, 1) | [2, 2]（指向上坡，远离最小值）| [-2, -2]（指向下坡，朝向最小值）|
| (0, 0) | [0, 0]（平坦，在最小值处）| [0, 0] |

这就是梯度下降的图像：计算梯度，取反，迈出一步。

### 与优化的连接

训练神经网络就是优化。你有一个损失函数 L(w1, w2, ..., wn) 衡量模型有多错，你想最小化它。

```
梯度下降更新规则：

  w_new = w_old - learning_rate × ∂L/∂w

对每个权重：
  1. 计算损失对该权重的偏导数
  2. 从权重中减去它的一小倍数
  3. 重复
```

学习率控制步长。太大会越过最低点，太小会爬得很慢。

### 数值导数 vs 解析导数

有两种计算导数的方式：

**解析法**：手动套用微积分规则。对 f(x) = x²，导数是 f'(x) = 2x。精确、快速。

**数值法**：用定义近似。用很小的 h 计算 f(x+h) 和 f(x-h) 的差。

```
数值法（中心差分）：

f'(x) ≈ f(x + h) - f(x - h)
         -----------------------
                 2h

实践中 h = 0.0001 效果很好
```

数值导数较慢，但对任何函数都有效。解析导数快，但需要你推导公式。神经网络框架用第三种方法：自动微分，机械地计算精确导数（Phase 3 会讲到）。

### 手算常见函数的导数

这些是你在 ML 中会反复见到的导数：

```
函数              导数                  用途
------            ------                ----
f(x) = x²        f'(x) = 2x           损失函数（MSE）
f(x) = wx + b    f'(w) = x            线性层（对权重的梯度）
                 f'(b) = 1            线性层（对偏置的梯度）
                 f'(x) = w            线性层（对输入的梯度）
f(x) = eˣ        f'(x) = eˣ           Softmax、注意力
f(x) = ln(x)     f'(x) = 1/x         交叉熵损失
sigmoid(x)       f'(x) = f(x)(1-f(x)) Sigmoid 激活
```

### 链式法则

函数复合时，链式法则告诉你如何求导：

```
若 y = f(g(x))，则 dy/dx = f'(g(x)) × g'(x)

例：y = (3x + 1)²
  外层：f(u) = u²        f'(u) = 2u
  内层：g(x) = 3x + 1    g'(x) = 3
  dy/dx = 2(3x + 1) × 3 = 6(3x + 1)
```

神经网络是函数链：输入 → 线性 → 激活 → 线性 → 激活 → 损失。反向传播就是从输出到输入反复应用链式法则，这就是整个算法。

### Hessian 矩阵

梯度告诉你斜率，Hessian 告诉你曲率。

Hessian 是二阶偏导数矩阵。对于函数 f(x1, x2, ..., xn)，Hessian 的 (i, j) 元素是：

```
H[i][j] = ∂²f / (∂xi ∂xj)
```

**Hessian 在临界点（梯度=0）处的含义：**

| Hessian 性质 | 含义 | 示例曲面 |
|-------------|------|---------|
| 正定（所有特征值 > 0）| 局部最小值 | 朝上的碗 |
| 负定（所有特征值 < 0）| 局部最大值 | 朝下的碗 |
| 不定（特征值有正有负）| 鞍点 | 马鞍形状 |

**为什么 Hessian 在 ML 中很重要：**

Newton 法用 Hessian 来比梯度下降迈出更好的步子。不只是沿斜率走，还要考虑曲率：

```
Newton 法更新：  w_new = w_old - H⁻¹ × 梯度
梯度下降更新：  w_new = w_old - lr × 梯度
```

问题在于：对于有 N 个参数的神经网络，Hessian 是 N×N 的矩阵。100 万参数的模型需要 1 万亿个元素的矩阵。这就是为什么我们用近似方法。

| 方法 | 使用什么 | 代价 | 收敛速度 |
|------|---------|------|---------|
| 梯度下降 | 一阶导数 | O(N)/步 | 慢（线性）|
| Newton 法 | 完整 Hessian | O(N³)/步 | 快（二次）|
| L-BFGS | 近似 Hessian | O(N)/步 | 中（超线性）|
| Adam | 自适应学习率（对角 Hessian 近似）| O(N)/步 | 中 |

实践中，Adam 是深度学习的默认优化器，通过跟踪每个参数的梯度的均值和方差来廉价地近似二阶信息。

### 泰勒级数近似

任何光滑函数都可以在局部用多项式近似：

```
f(x + h) = f(x) + f'(x)×h + (1/2)×f''(x)×h² + ...
```

**泰勒级数在 ML 中的意义：**

- **一阶泰勒 = 梯度下降**：用 f(x+h) ≈ f(x) + f'(x)×h 做线性近似，梯度下降选择 h = -lr × f'(x)
- **二阶泰勒 = Newton 法**：加上二次项，最小化得到 Newton 步 h = -f'(x)/f''(x)
- **损失函数设计**：MSE 和交叉熵都是光滑的，泰勒展开表现良好——这不是巧合，光滑损失让优化可预测

```
近似阶数          捕捉什么          对应优化方法
------            --------          --------
0阶（常数）       只有函数值         随机搜索
1阶（线性）       斜率              梯度下降
2阶（二次）       曲率              Newton 法
更高阶            更精细的结构       ML 中很少用
```

### ML 中的积分

导数告诉你变化率，积分计算累积——曲线下的面积。

在 ML 中你几乎不会手算积分，但这个概念无处不在：

| 积分概念 | 在 ML 中出现的地方 |
|---------|----------------|
| 曲线下面积 | 从密度函数得到概率 |
| 期望值 | 损失函数、风险最小化 |
| KL 散度 | VAE、策略优化、知识蒸馏 |
| 归一化 | 贝叶斯后验、softmax 分母 |
| 边际似然 | 模型比较、ELBO |

## 动手构建

### Step 1：从零实现数值导数

```python
def numerical_derivative(f, x, h=1e-7):
    return (f(x + h) - f(x - h)) / (2 * h)

def f(x):
    return x ** 2

for x in [-2, -1, 0, 1, 2]:
    numerical = numerical_derivative(f, x)
    analytical = 2 * x
    print(f"x={x:2d}  数值导数={numerical:.6f}  解析导数={analytical:.1f}")
```

### Step 2：偏导数与梯度

```python
def numerical_gradient(f, point, h=1e-7):
    gradient = []
    for i in range(len(point)):
        point_plus = list(point)
        point_minus = list(point)
        point_plus[i] += h
        point_minus[i] -= h
        partial = (f(point_plus) - f(point_minus)) / (2 * h)
        gradient.append(partial)
    return gradient

def f_multi(point):
    x, y = point
    return x**2 + 3*x*y + y**2

grad = numerical_gradient(f_multi, [1.0, 2.0])
print(f"(1,2) 处的数值梯度: {[f'{g:.4f}' for g in grad]}")
print(f"(1,2) 处的解析梯度: [2×1+3×2, 3×1+2×2] = [{2*1+3*2}, {3*1+2*2}]")
```

### Step 3：一维梯度下降，最小化 f(x) = x²

```python
x = 5.0
lr = 0.1
for step in range(20):
    grad = 2 * x           # 解析梯度
    x = x - lr * grad     # 往负梯度方向走一步
    print(f"step {step:2d}  x={x:8.4f}  f(x)={x**2:10.6f}")
```

从 x=5 出发，每步都向最小值 x=0 逼近。

### Step 4：二维梯度下降

```python
def f_2d(point):
    x, y = point
    return x**2 + y**2

point = [4.0, 3.0]
lr = 0.1
for step in range(30):
    grad = numerical_gradient(f_2d, point)
    point = [p - lr * g for p, g in zip(point, grad)]
    loss = f_2d(point)
    if step % 5 == 0 or step == 29:
        print(f"step {step:2d}  point=({point[0]:7.4f}, {point[1]:7.4f})  f={loss:.6f}")
```

### Step 5：对比数值导数与解析导数

```python
import math

test_functions = [
    ("x²",      lambda x: x**2,          lambda x: 2*x),
    ("x³",      lambda x: x**3,          lambda x: 3*x**2),
    ("sin(x)",  lambda x: math.sin(x),   lambda x: math.cos(x)),
    ("eˣ",      lambda x: math.exp(x),   lambda x: math.exp(x)),
    ("1/x",     lambda x: 1/x,           lambda x: -1/x**2),
]

x = 2.0
print(f"{'函数':<10} {'数值导数':>12} {'解析导数':>12} {'误差':>12}")
print("-" * 50)
for name, f, df in test_functions:
    num = numerical_derivative(f, x)
    ana = df(x)
    err = abs(num - ana)
    print(f"{name:<10} {num:12.6f} {ana:12.6f} {err:12.2e}")
```

### Step 6：数值计算 Hessian

```python
def hessian_2d(f, x, y, h=1e-5):
    fxx = (f(x+h, y) - 2*f(x, y) + f(x-h, y)) / (h**2)
    fyy = (f(x, y+h) - 2*f(x, y) + f(x, y-h)) / (h**2)
    fxy = (f(x+h, y+h) - f(x+h, y-h) - f(x-h, y+h) + f(x-h, y-h)) / (4*h**2)
    return [[fxx, fxy], [fxy, fyy]]

def saddle(x, y): return x**2 - y**2   # 鞍点函数
def bowl(x, y):   return x**2 + y**2   # 碗形函数

print(f"鞍点 Hessian: {hessian_2d(saddle, 0.0, 0.0)}")  # [[2,0],[0,-2]] — 混合符号
print(f"碗形 Hessian: {hessian_2d(bowl, 0.0, 0.0)}")    # [[2,0],[0, 2]] — 全正
```

### Step 7：泰勒近似

```python
import math

def taylor_approx(f, f_prime, f_double_prime, x0, h, order=2):
    result = f(x0)
    if order >= 1:
        result += f_prime(x0) * h
    if order >= 2:
        result += 0.5 * f_double_prime(x0) * h**2
    return result

x0 = 0.0
print(f"{'h':<6} {'sin(h)真值':>12} {'一阶近似':>10} {'二阶近似':>10}")
for h in [0.1, 0.5, 1.0, 2.0]:
    true_val = math.sin(h)
    t1 = taylor_approx(math.sin, math.cos, lambda x: -math.sin(x), x0, h, order=1)
    t2 = taylor_approx(math.sin, math.cos, lambda x: -math.sin(x), x0, h, order=2)
    print(f"h={h:.1f}  {true_val:.4f}  {t1:.4f}  {t2:.4f}")
```

### Step 8：训练一个线性回归模型

```python
import random

random.seed(42)
w = random.gauss(0, 1)
b = random.gauss(0, 1)
lr = 0.01

xs = [1.0, 2.0, 3.0, 4.0, 5.0]
ys = [3.0, 5.0, 7.0, 9.0, 11.0]   # y = 2x + 1

for epoch in range(200):
    total_loss = 0
    dw = 0
    db = 0
    for x, y in zip(xs, ys):
        pred = w * x + b
        error = pred - y
        total_loss += error**2
        dw += 2 * error * x   # ∂L/∂w
        db += 2 * error        # ∂L/∂b
    dw /= len(xs)
    db /= len(xs)
    total_loss /= len(xs)
    w -= lr * dw
    b -= lr * db
    if epoch % 40 == 0 or epoch == 199:
        print(f"epoch {epoch:3d}  w={w:.4f}  b={b:.4f}  loss={total_loss:.6f}")

print(f"\n学到的：y = {w:.2f}x + {b:.2f}")
print(f"真实的：y = 2x + 1")
```

## 练习

1. 实现 `numerical_second_derivative(f, x)`，调用两次 `numerical_derivative`。验证 x³ 在 x=2 处的二阶导数为 12。
2. 用梯度下降找 f(x, y) = (x-3)² + (y+1)² 的最小值，从 (0, 0) 出发，答案应收敛到 (3, -1)。
3. 给梯度下降加动量：维护一个累积过去梯度的速度向量，在 f(x) = x⁴ - 3x² 上比较有无动量的收敛速度。

## 关键术语

| 术语 | 常见说法 | 实际含义 |
|------|---------|---------|
| 导数 | "斜率" | 函数在某点的变化率，告诉你输入变化一单位时输出变化多少 |
| 偏导数 | "对某个变量求导" | 保持其他变量不变，对单一变量求导 |
| 梯度 | "最陡上坡方向" | 所有偏导数组成的向量，指向函数增长最快的方向 |
| 梯度下降 | "走下坡" | 从参数中减去梯度（乘以学习率）来降低损失，神经网络训练的核心 |
| 学习率 | "步长" | 控制每次梯度下降步子大小的标量。太大：发散；太小：收敛慢 |
| 链式法则 | "导数相乘" | 对复合函数求导的规则：df/dx = df/dg × dg/dx，反向传播的数学基础 |
| 雅可比矩阵 | "导数矩阵" | 向量值函数的导数矩阵，包含所有输出对所有输入的偏导数 |
| 数值导数 | "有限差分" | 在两个相近点求函数值并计算斜率来近似导数 |
| 反向传播 | "反向模式自动微分" | 用链式法则从输出到输入逐层计算梯度，神经网络的学习方式 |
| Hessian | "二阶导数矩阵" | 所有二阶偏导数组成的矩阵，描述函数的曲率 |
| 泰勒级数 | "多项式近似" | 用导数在某点附近近似函数：f(x+h) ≈ f(x) + f'(x)h + (1/2)f''(x)h² + ... |
