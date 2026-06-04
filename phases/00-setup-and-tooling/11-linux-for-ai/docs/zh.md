# Linux 基础：AI 工程师生存指南

> 大多数 AI 跑在 Linux 上。你需要掌握足够多的知识，不至于卡住。

**类型：** Learn（学习）
**语言：** --
**前置课程：** Phase 0，Lesson 01
**预计时间：** ~30 分钟

## 学习目标

- 在命令行中导航 Linux 文件系统并执行基本文件操作
- 用 `chmod` 和 `chown` 管理文件权限，解决"Permission denied"报错
- 用 `apt` 安装系统包，初始化一台新的 GPU 服务器
- 了解 macOS 迁移到 Linux 时常见的坑

## 问题背景

你在 macOS 或 Windows 上开发。但一旦 SSH 进入云端 GPU 服务器、租用 Lambda 实例或启动 EC2 机器，你就进入了 Ubuntu 环境。终端是你唯一的界面，没有 Finder，没有文件管理器，没有 GUI。如果你不会在命令行中导航文件系统、安装包、管理进程，你就只能花着 GPU 的钱，同时 Google"Linux 怎么解压文件"。

这是一份生存指南，只讲 AI 工作中真正需要的 Linux 操作，不多不少。

## 文件系统结构

Linux 把所有东西组织在单一的根目录 `/` 下，没有 `C:\` 或 `/Volumes`。你实际会接触到的目录：

```mermaid
graph TD
    root["/"] --> home["home/你的用户名/<br/>你的文件 — 克隆仓库、跑训练"]
    root --> tmp["tmp/<br/>临时文件，重启后清空"]
    root --> usr["usr/<br/>系统程序和库"]
    root --> etc["etc/<br/>配置文件"]
    root --> varlog["var/log/<br/>日志 — 出问题时来查"]
    root --> mnt["mnt/ 或 /media/<br/>外接硬盘和挂载卷"]
    root --> proc["proc/ 和 /sys/<br/>虚拟文件 — 内核和硬件信息"]
```



你的主目录是 `~` 或 `/home/你的用户名`。几乎所有操作都在这里进行。

## 核心命令

以下 15 个命令覆盖了远程 GPU 服务器上 95% 的日常操作。

### 导航

```bash
pwd                         # 我在哪里？
ls                          # 这里有什么？
ls -la                      # 包含隐藏文件的详细列表
cd /path/to/dir             # 去那里
cd ~                        # 回主目录
cd ..                       # 上一级
```

### 文件与目录操作

```bash
mkdir my-project            # 创建目录
mkdir -p a/b/c              # 一次性创建多级目录

cp file.txt backup.txt      # 复制文件
cp -r src/ src-backup/      # 复制目录（递归）

mv old.txt new.txt          # 重命名文件
mv file.txt /tmp/           # 移动文件

rm file.txt                 # 删除文件（没有回收站，删了就没了）
rm -rf my-dir/              # 删除目录及其所有内容
```

`rm -rf` 是永久操作，没有撤销。按回车前请仔细确认路径。

### 查看文件

```bash
cat file.txt                # 打印整个文件
head -20 file.txt           # 前 20 行
tail -20 file.txt           # 后 20 行
tail -f log.txt             # 实时追踪日志（Ctrl+C 停止）
less file.txt               # 翻页浏览（q 退出）
```

### 搜索

```bash
grep "error" training.log           # 查找包含 "error" 的行
grep -r "learning_rate" .           # 在当前目录所有文件中搜索
grep -i "cuda" config.yaml          # 不区分大小写搜索

find . -name "*.py"                 # 找所有 Python 文件
find . -name "*.ckpt" -size +1G     # 找大于 1GB 的 checkpoint 文件
```

## 文件权限

Linux 中每个文件都有所有者和权限位。当脚本无法执行或无法写入目录时，你就会遇到这个问题。

```bash
ls -l train.py
# -rwxr-xr-- 1 user group 2048 Mar 19 10:00 train.py
#  ^^^             所有者权限：读、写、执行
#     ^^^          组权限：读、执行
#        ^^        其他人：只读
```

常用修复命令：

```bash
chmod +x train.sh           # 给脚本加执行权限
chmod 755 deploy.sh         # 所有者：完全权限，其他人：读+执行
chmod 644 config.yaml       # 所有者：读写，其他人：只读

chown user:group file.txt   # 修改文件所有者（需要 sudo）
```

遇到"Permission denied"，几乎都是权限问题。`chmod +x` 或 `sudo` 能解决大多数情况。

## 包管理（apt）

Ubuntu 使用 `apt` 安装系统级软件。

```bash
sudo apt update             # 刷新包列表（永远先执行这步）
sudo apt install -y htop    # 安装包（-y 跳过确认）
sudo apt install -y build-essential  # C 编译器、make 等，很多 Python 包需要它

apt list --installed        # 已安装了什么？
sudo apt remove htop        # 卸载
```

初始化新 GPU 服务器时一次性安装的常用包：

```bash
sudo apt update && sudo apt install -y \
    build-essential \
    git \
    curl \
    wget \
    tmux \
    htop \
    unzip \
    python3-venv
```

## 用户与 sudo

通常以普通用户身份登录，某些操作需要 root（管理员）权限。

```bash
whoami                      # 我是哪个用户？
sudo command                # 以 root 权限执行单条命令
sudo su                     # 切换为 root（用完记得 exit，谨慎使用）
```

云端 GPU 实例上，通常你是唯一用户且已有 sudo 权限。不要所有操作都用 root，只在必要时使用 sudo。

## 进程管理与 systemd

训练卡住了，或者需要查看正在运行的进程：

```bash
htop                        # 交互式进程查看器（q 退出）
ps aux | grep python        # 查找运行中的 Python 进程
kill 12345                  # 优雅地停止 PID 为 12345 的进程
kill -9 12345               # 强制杀死（优雅方式不管用时用这个）
nvidia-smi                  # GPU 进程和显存使用情况
```

systemd 管理服务（后台守护进程）。如果你跑推理服务器会用到：

```bash
sudo systemctl start nginx          # 启动服务
sudo systemctl stop nginx           # 停止服务
sudo systemctl restart nginx        # 重启服务
sudo systemctl status nginx         # 检查是否运行中
sudo systemctl enable nginx         # 设置开机自启
```

## 磁盘空间

GPU 服务器磁盘空间往往有限，模型和数据集很容易塞满。

```bash
df -h                       # 所有挂载盘的使用情况
df -h /home                 # /home 的使用情况

du -sh *                    # 当前目录各项目的大小
du -sh ~/.cache             # 缓存大小（pip、HF 模型缓存在这里）
du -sh /data/checkpoints/   # 检查 checkpoint 占用了多少空间

# 找出最大的空间占用者
du -h --max-depth=1 / 2>/dev/null | sort -hr | head -20
```

常用清理方法：

```bash
# 清理 pip 缓存
pip cache purge

# 清理 apt 缓存
sudo apt clean

# 删除不需要的旧 checkpoint
rm -rf checkpoints/epoch_01/ checkpoints/epoch_02/
```

## 网络操作

从命令行下载模型、传输文件、调用 API：

```bash
# 下载文件
wget https://example.com/model.bin
curl -O https://example.com/data.tar.gz
curl -s https://api.example.com/health | python3 -m json.tool  # 调 API，格式化输出 JSON

# 在机器间传输文件
scp model.bin user@remote:/data/                     # 上传文件到远端
scp user@remote:/data/results.csv .                  # 从远端下载文件
scp -r user@remote:/data/checkpoints/ ./local-dir/   # 传输整个目录

# 同步目录（大文件首选，支持断点续传）
rsync -avz --progress ./data/ user@remote:/data/
rsync -avz --progress user@remote:/results/ ./results/
```

大文件传输用 `rsync` 而不是 `scp`，它只传输变化的字节，断线后也能继续。

## tmux：保持会话存活

SSH 进入远程服务器后，关掉笔记本就会杀死训练任务。tmux 可以防止这种情况。

```bash
tmux new -s train           # 新建名为 "train" 的会话
# ... 启动训练，然后：
# Ctrl+B，再按 D            # 挂起（训练继续跑）

tmux ls                     # 列出所有会话
tmux attach -t train        # 重新接管会话

# tmux 内部：
# Ctrl+B，再按 %            # 纵向分屏
# Ctrl+B，再按 "            # 横向分屏
# Ctrl+B，再按方向键         # 切换窗格
```

长时间训练任务永远在 tmux 里跑。永远。

## WSL2（Windows 用户）

如果你用 Windows，WSL2 提供了真正的 Linux 环境，无需双系统。

```bash
# 在 PowerShell（管理员）中
wsl --install -d Ubuntu-24.04

# 重启后从开始菜单打开 Ubuntu
sudo apt update && sudo apt upgrade -y
```

WSL2 运行真正的 Linux 内核，本课所有内容在其中均可使用。Windows 文件在 WSL2 中位于 `/mnt/c/Users/你的用户名/`。

GPU 直通需要在 Windows 侧安装 NVIDIA 驱动（不是 Linux 驱动），之后 CUDA 就能在 WSL2 里使用。

## 常见陷阱：从 macOS 迁移到 Linux


| macOS                     | Linux                         | 注意事项                                                                   |
| ------------------------- | ----------------------------- | ---------------------------------------------------------------------- |
| `brew install`            | `sudo apt install`            | 包名有时不同，如 `brew install readline` vs `sudo apt install libreadline-dev` |
| `open file.txt`           | `xdg-open file.txt`           | 远程服务器上没有 GUI，用 `cat` 或 `less` 代替                                       |
| `pbcopy` / `pbpaste`      | 不可用                           | SSH 环境下没有剪贴板操作                                                         |
| `~/.zshrc`                | `~/.bashrc`                   | macOS 默认 zsh，大多数 Linux 服务器用 bash                                       |
| `/opt/homebrew/`          | `/usr/bin/`、`/usr/local/bin/` | 可执行文件位置不同                                                              |
| `sed -i '' 's/a/b/' file` | `sed -i 's/a/b/' file`        | macOS 的 sed 在 `-i` 后需要空字符串，Linux 不需要                                   |
| 文件系统不区分大小写                | 文件系统区分大小写                     | `Model.py` 和 `model.py` 在 Linux 上是两个不同文件                               |
| 换行符 `\n`                  | 换行符 `\n`                      | 相同。但 Windows 用 `\r\n`，会导致 bash 脚本报错，用 `dos2unix` 修复                    |


## 快速参考卡

```
导航：        pwd, ls, cd, find
文件：        cp, mv, rm, mkdir, cat, head, tail, less
搜索：        grep, find
权限：        chmod, chown, sudo
包管理：      apt update, apt install
进程：        htop, ps, kill, nvidia-smi
服务：        systemctl start/stop/restart/status
磁盘：        df -h, du -sh
网络：        curl, wget, scp, rsync
会话：        tmux new/attach/detach
```

## 练习

1. 打开 WSL2，导航到主目录，创建一个项目文件夹，在里面用 `touch` 创建三个空文件，然后用 `ls -la` 列出它们。
2. 用 apt 安装 `htop`，运行它，找出占用内存最多的进程。
3. 开启一个 tmux 会话，在里面运行 `sleep 300`，挂起，列出所有会话，再重新接管。
4. 用 `df -h` 检查可用磁盘空间，然后用 `du -sh ~/.cache/*` 找出缓存中占用空间最大的内容。
5. 用 `scp` 把一个文件从本地传到远端，再用 `rsync` 做同样的传输，比较两者体验。

