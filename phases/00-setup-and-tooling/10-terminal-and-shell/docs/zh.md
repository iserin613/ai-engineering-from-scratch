# 终端与 Shell

> 终端是 AI 工程师的主战场。在这里要如鱼得水。

**类型：** Learn（学习）
**语言：** --
**前置课程：** Phase 0，Lesson 01
**预计时间：** ~35 分钟

## 学习目标

- 使用管道、重定向和 `grep` 从命令行过滤和处理训练日志
- 用 tmux 创建带多个窗格的持久化会话，同时监控训练和 GPU
- 用 `htop`、`nvtop` 和 `nvidia-smi` 监控系统和 GPU 资源
- 用 SSH、`scp` 和 `rsync` 在本地与远程机器之间传输文件

## 问题背景

你在终端里花的时间会比在任何编辑器里都多。训练任务、GPU 监控、日志追踪、远程 SSH 会话、环境管理——每一个 AI 工作流都离不开 Shell。这里慢一步，处处慢一步。

本课只讲 AI 工作中真正用得到的终端技能，不讲 Unix 历史，也不深入 Bash 脚本，直接上干货。

## 概念图

```mermaid
graph TD
    subgraph tmux["tmux 会话: training"]
        subgraph top["上排"]
            P1["窗格 1: 训练任务\npython train.py\nEpoch 12/100 ..."]
            P2["窗格 2: GPU 监控\nwatch -n1 nvidia-smi\nGPU: 78% | Mem: 14/24G"]
        end
        P3["窗格 3: 日志 + 实验\ntail -f logs/train.log | grep loss"]
    end
```

三件事同时跑，一个终端搞定。你可以挂起 session，回家，SSH 回来再恢复。训练一直在跑。

## 动手实践

### Step 1：了解你的 Shell

检查当前使用的是哪个 Shell：

```bash
echo $SHELL
```

大多数系统用 `bash` 或 `zsh`，两者都没问题。本课所有命令在这两种 Shell 下均可用。

常用基础命令：

```bash
# 目录导航
cd ~/projects/ai-engineering-from-scratch
pwd
ls -la

# 历史命令搜索（最实用的快捷键）
# Ctrl+R 然后输入之前命令的部分内容
# 再按 Ctrl+R 循环匹配

# 清屏
clear   # 或 Ctrl+L

# 取消正在运行的命令
# Ctrl+C

# 挂起命令（用 fg 恢复）
# Ctrl+Z
```

### Step 2：管道与重定向

管道把多个命令串联起来，这是处理日志、过滤输出、链接工具的核心方法，你会频繁用到。

```bash
# 统计日志中 "loss" 出现了多少次
cat train.log | grep "loss" | wc -l

# 从训练输出中提取 loss 值
grep "loss:" train.log | awk '{print $NF}' > losses.txt

# 实时追踪日志，只显示错误行
tail -f train.log | grep --line-buffered "ERROR"

# 按最终精度对实验结果排序
grep "final_accuracy" results/*.log | sort -t= -k2 -n -r

# 将 stdout 和 stderr 分别重定向到不同文件
python train.py > output.log 2> errors.log

# 将两者重定向到同一个文件
python train.py > train_full.log 2>&1
```

三个必须掌握的重定向符号：

| 符号 | 含义 |
|------|------|
| `>` | 将 stdout 写入文件（覆盖） |
| `>>` | 将 stdout 追加到文件 |
| `2>` | 将 stderr 写入文件 |
| `2>&1` | 将 stderr 合并到 stdout |
| `\|` | 将前一个命令的 stdout 作为下一个命令的 stdin |

### Step 3：后台进程

训练任务动辄数小时，不可能一直开着终端盯着。

```bash
# 后台运行（输出仍打印到终端）
python train.py &

# 后台运行，且对终端关闭免疫（关掉终端不会杀死进程）
nohup python train.py > train.log 2>&1 &

# 查看后台任务
jobs
ps aux | grep train.py

# 将后台任务调回前台
fg %1

# 杀掉后台进程
kill %1
# 或者找到 PID 再杀
kill $(pgrep -f "train.py")
```

三种后台方式对比：

| 方法 | 关终端后存活？ | 可以重新接管？ |
|------|-------------|-------------|
| `command &` | 否 | 否 |
| `nohup command &` | 是 | 否（只能查日志） |
| `screen` / `tmux` | 是 | 是 |

任何跑超过几分钟的任务，请用 tmux。

### Step 4：tmux

tmux 可以创建带多个窗格的持久化终端会话，是管理训练任务最有用的工具没有之一。

```bash
# 安装
# Ubuntu
sudo apt install tmux

# macOS
brew install tmux

# 创建一个命名会话
tmux new -s training

# 横向分屏
# Ctrl+B 然后按 "

# 纵向分屏
# Ctrl+B 然后按 %

# 在窗格间切换
# Ctrl+B 然后按方向键

# 挂起（会话继续运行）
# Ctrl+B 然后按 d

# 重新接管
tmux attach -t training

# 列出所有会话
tmux ls

# 销毁会话
tmux kill-session -t training
```

AI 训练的典型 tmux 工作流：

```bash
tmux new -s train

# 窗格 1：启动训练
python train.py --epochs 100 --lr 1e-4

# Ctrl+B, " 分屏，运行 GPU 监控
watch -n1 nvidia-smi

# Ctrl+B, % 纵向分屏，追踪日志
tail -f logs/experiment.log

# Ctrl+B, d 挂起，去喝咖啡
# ssh 回来后：
# tmux attach -t train
```

### Step 5：用 htop 和 nvtop 监控资源

```bash
# 系统进程（比 top 好用）
htop

# GPU 进程（需要 NVIDIA 显卡）
# 安装：sudo apt install nvtop（Ubuntu）
nvtop

# 快速查看 GPU 状态
nvidia-smi

# 每秒刷新 GPU 状态
watch -n1 nvidia-smi

# 查看哪些进程在用 GPU
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
```

`htop` 常用快捷键：
- `F6` 或 `>` 按列排序（按内存排序可以找内存泄漏）
- `F5` 切换树状视图（查看子进程）
- `F9` 杀掉进程
- `/` 按进程名搜索

### Step 6：SSH 连接远程 GPU 服务器

租用云端 GPU（Lambda、RunPod、Vast.ai）时，通过 SSH 连接。

```bash
# 基本连接
ssh user@gpu-box-ip

# 使用密钥登录
ssh -i ~/.ssh/my_gpu_key user@gpu-box-ip

# 上传文件到远端
scp model.pt user@gpu-box-ip:~/models/

# 从远端下载文件
scp user@gpu-box-ip:~/results/metrics.json ./

# 同步整个目录（多文件时更快）
rsync -avz ./data/ user@gpu-box-ip:~/data/

# 端口转发（本地访问远端 Jupyter/TensorBoard）
ssh -L 8888:localhost:8888 user@gpu-box-ip
# 然后在浏览器打开 localhost:8888

# SSH 配置（省去重复输入）
# 在 ~/.ssh/config 中添加：
# Host gpu
#     HostName 192.168.1.100
#     User ubuntu
#     IdentityFile ~/.ssh/gpu_key
#
# 之后直接用：
# ssh gpu
```

### Step 7：AI 工作专用 alias

将以下内容添加到 `~/.bashrc` 或 `~/.zshrc`：

```bash
source phases/00-setup-and-tooling/10-terminal-and-shell/code/shell_aliases.sh
```

或者挑选你需要的 alias 单独添加：

```bash
# 一行看清 GPU 状态
alias gpu='nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader'

# 杀掉所有训练进程
alias killtraining='pkill -f "python.*train"'

# 快速激活虚拟环境
alias ae='source .venv/bin/activate'

# 追踪训练 loss
alias watchloss='tail -f logs/*.log | grep --line-buffered "loss"'
```

完整 alias 列表见 `code/shell_aliases.sh`。

### Step 8：AI 终端常用模式

这些场景在实践中会反复出现：

```bash
# 训练完成后发邮件通知
python train.py 2>&1 | tee train.log; echo "DONE" | mail -s "Training complete" you@email.com

# 并排比较两个实验的日志
diff <(grep "accuracy" exp1.log) <(grep "accuracy" exp2.log)

# 找出最大的模型文件（清理磁盘）
find . -name "*.pt" -o -name "*.safetensors" | xargs du -h | sort -rh | head -20

# 从 Hugging Face 下载模型
wget https://huggingface.co/model/resolve/main/model.safetensors

# 解压数据集
tar xzf dataset.tar.gz -C ./data/

# 统计所有 Python 文件的行数
find . -name "*.py" | xargs wc -l | tail -1

# 检查磁盘空间（训练数据容易把磁盘塞满）
df -h
du -sh ./data/*

# 训练前检查环境变量
env | grep -i cuda
env | grep -i torch
```

## 实际应用场景

以下是课程中各工具发挥作用的时机：

| 工具 | 使用时机 |
|------|---------|
| tmux | 每次训练任务（Phase 3 起） |
| `tail -f` + `grep` | 监控训练日志 |
| `nohup` / `&` | 快速后台任务 |
| `htop` / `nvtop` | 排查训练卡慢、OOM 问题 |
| SSH + `rsync` | 使用云端 GPU |
| 管道 + 重定向 | 处理实验结果 |
| Alias | 减少重复输入 |

## 练习

1. 安装 tmux，创建一个带三个窗格的会话：一个跑 `htop`，一个跑 `watch -n1 date`，一个跑 Python 脚本。挂起后重新接管。
2. 将 `code/shell_aliases.sh` 中的 alias 添加到你的 Shell 配置，用 `source ~/.bashrc` 重新加载。
3. 用以下命令生成一个假训练日志，然后用 `grep`、`tail`、`awk` 提取 loss 值：
   ```bash
   for i in $(seq 1 100); do echo "epoch $i loss: $(echo "scale=4; 1/$i" | bc)"; sleep 0.1; done > fake_train.log
   ```
4. 为你有访问权限的服务器（或用 `localhost` 练习语法）配置一个 SSH config entry。

## 关键术语

| 术语 | 常见说法 | 实际含义 |
|------|---------|---------|
| Shell | "终端" | 解释你命令的程序（bash、zsh、fish） |
| tmux | "终端复用器" | 允许在一个窗口内运行多个终端会话，并支持挂起/恢复的程序 |
| 管道（Pipe） | "那个竖线" | `\|` 操作符，将一个命令的输出作为下一个命令的输入 |
| PID | "进程 ID" | 分配给每个运行进程的唯一编号，用于监控或终止进程 |
| nohup | "不挂断" | 让命令对挂断信号免疫，关闭终端不会杀死它 |
| SSH | "连服务器" | Secure Shell，一种在远程机器上加密运行命令的协议 |
